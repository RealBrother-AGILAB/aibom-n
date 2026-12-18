"""Hugging Face models without a local copy (dev21 ARCH1 headers, dev22 STR1 streaming).

`HFHeaders("owner/repo", "revision")` reads config.json, the shard index and each safetensors header with HTTP range
requests (a few hundred kilobytes per model). It answers names(), shape(), dtype() and config like a Checkpoint, so
`arch.plan` can lay out the slots of a model before (or instead of) downloading it: `aibom-n plan hf:owner/repo@rev`.
Reading values (f32, raw) is refused.

dev22 (STR1): `HFStream` also reads values, one tensor at a time with range requests, so a ledger can be issued or
checked without storing the model (`aibom-n mint hf:owner/repo@rev`, `aibom-n verify hf:...`). It makes three passes
over the network: every repository file streamed once for its SHA-256 (weight files for manifest model.files, the
other files for the non-weight parts), every tensor in name order for the origin hash, and the tensors again in the
order the fingerprinting asks for them (an LRU cache plus read-ahead in file order). The ledger is the one a local
copy of the same revision gives.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")


def _req(url: str, rng: tuple[int, int] | None = None, token: str | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": "aibom-n"})
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def _get(url: str, rng: tuple[int, int] | None = None, token: str | None = None, tries: int = 5) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(_req(url, rng, token), timeout=120) as r:
                b = r.read()
            if rng and len(b) != rng[1] - rng[0] + 1:
                raise IOError(f"{url}: short read {len(b)} of {rng[1] - rng[0] + 1}")
            return b
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or k == tries - 1:
                raise
        except Exception:  # noqa: BLE001 - network: retry
            if k == tries - 1:
                raise
        time.sleep(2 * (k + 1))
    raise RuntimeError("unreachable")


class HFHeaders:
    def __init__(self, repo: str, revision: str = "main", token: str | None = None, endpoint: str = ENDPOINT):
        self.repo, self.revision = repo, revision
        base = f"{endpoint.rstrip('/')}/{repo}/resolve/{revision}"
        tok = token or os.environ.get("HF_TOKEN")
        self.root = None
        try:
            self.config = json.loads(_get(f"{base}/config.json", token=tok))
        except Exception:  # noqa: BLE001 - some repos have no config
            self.config = {}
        try:
            files = sorted(set(json.loads(_get(f"{base}/model.safetensors.index.json", token=tok))["weight_map"].values()))
        except Exception:  # noqa: BLE001
            files = ["model.safetensors"]
        self.files = files
        self.extra_json = {}                    # small side files the quantized readers look at
        for side in ("quantize_config.json", "quantization_config.json", "hf_quant_config.json"):
            try:
                self.extra_json[side] = json.loads(_get(f"{base}/{side}", token=tok))
            except Exception:  # noqa: BLE001 - absent in most repos
                pass
        self.base, self.token = base, tok
        self._index: dict[str, tuple[str, str, tuple[int, ...]]] = {}
        self._span: dict[str, tuple[int, int]] = {}     # absolute byte range of each tensor in its file
        for f in files:
            url = f"{base}/{f}"
            (n,) = struct.unpack("<Q", _get(url, (0, 7), tok))
            header = json.loads(_get(url, (8, 8 + n - 1), tok))
            for name, meta in header.items():
                if name != "__metadata__":
                    self._index[name] = (f, meta["dtype"], tuple(meta["shape"]))
                    a, b = meta["data_offsets"]
                    self._span[name] = (8 + n + a, 8 + n + b)

    def names(self) -> list[str]:
        return sorted(self._index)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def shape(self, name: str) -> tuple[int, ...]:
        return self._index[name][2]

    def dtype(self, name: str) -> str:
        return self._index[name][1]

    def f32(self, name: str):
        raise RuntimeError("HFHeaders holds tensor headers only; download the model to read values")

    raw = f32

    def derived(self) -> list[str]:
        return []


class HFStream(HFHeaders):
    """HFHeaders that also reads tensor values over the network (no local copy). See the module notes."""

    def __init__(self, repo: str, revision: str, token: str | None = None, endpoint: str = ENDPOINT,
                 cache_bytes: int = 1_500_000_000, ahead_bytes: int = 400_000_000, workers: int = 6):
        super().__init__(repo, revision, token, endpoint)
        api = json.loads(_get(f"{endpoint.rstrip('/')}/api/models/{repo}/revision/{revision}", token=self.token))
        self.revision_sha = api.get("sha")
        self.repo_files = sorted(x["rfilename"] for x in api.get("siblings", [])
                                 if not any(part.startswith(".") for part in x["rfilename"].split("/")))
        self._cache: OrderedDict[str, object] = OrderedDict()
        self._cache_n = 0
        self._cache_max, self._ahead = cache_bytes, ahead_bytes
        self._lock = threading.Lock()
        self._pending: dict[str, object] = {}
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._order = sorted(self._span, key=lambda n: (self._index[n][0], self._span[n][0]))   # file order
        self._pos = {n: i for i, n in enumerate(self._order)}
        self._file_runs = self._runs(self._order)          # byte-adjacent tensors, <= 64 MB per request
        self._run_of = {n: i for i, r in enumerate(self._file_runs) for n in r[3]}
        self._ahead_runs = 2                               # dev22-dev1: read-ahead bounded to this many runs
        self.bytes_read = 0
        self._file_sha: dict[str, str] | None = None
        self.repo_bytes = 0
        self._small: dict[str, bytes] = {}

    # ---- values
    def _nbytes(self, name):
        a, b = self._span[name]
        return b - a

    def _load(self, name) -> bytes:
        a, b = self._span[name]
        url = f"{self.base}/{self._index[name][0]}"
        out, step = bytearray(), 1 << 26
        for x in range(a, b, step):
            out += _get(url, (x, min(b, x + step) - 1), self.token)
        with self._lock:
            self.bytes_read += b - a
        return bytes(out)

    def _runs(self, names, max_bytes: int = 64 << 20):
        """Group consecutive names whose bytes follow each other in the same file into one request each."""
        runs, cur = [], None
        for n in names:
            f = self._index[n][0]
            a, b = self._span[n]
            if cur and cur[0] == f and cur[2] == a and (b - cur[1]) <= max_bytes:
                cur[2] = b
                cur[3].append(n)
            else:
                cur = [f, a, b, [n]]
                runs.append(cur)
        return runs

    def _load_run(self, run) -> dict:
        f, a, b, names = run
        url = f"{self.base}/{f}"
        buf, step = bytearray(), 1 << 26
        for x in range(a, b, step):
            buf += _get(url, (x, min(b, x + step) - 1), self.token)
        with self._lock:
            self.bytes_read += b - a
        out = {}
        for n in names:
            s_, e_ = self._span[n]
            out[n] = bytes(buf[s_ - a:e_ - a])
        return out

    def _array(self, name, buf: bytes):
        import numpy as np
        from .tensors import _DTYPES
        _, dt, shape = self._index[name]
        a = np.frombuffer(buf, dtype=_DTYPES[dt])
        return a.reshape(shape) if shape else a.reshape(())

    def _put(self, name, arr):
        with self._lock:
            if name in self._cache:
                return
            self._cache[name] = arr
            self._cache_n += arr.nbytes
            while self._cache_n > self._cache_max and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_n -= old.nbytes

    def _read_ahead(self, name):
        """Prefetch the next few byte-adjacent runs after `name` in file order (at most self._ahead_runs pending,
        so memory stays within the cache budget plus a few runs; STR1-dev1)."""
        i = self._run_of[name] + 1
        with self._lock:
            pending = {id(f) for f in self._pending.values()}
        k = len(pending)
        while k < self._ahead_runs and i < len(self._file_runs):
            run = self._file_runs[i]
            with self._lock:
                busy = any(n in self._cache or n in self._pending for n in run[3])
            if not busy:
                fut = self._pool.submit(self._load_run, run)
                with self._lock:
                    for n in run[3]:
                        self._pending[n] = fut
                k += 1
            i += 1

    def raw(self, name):
        with self._lock:
            hit = self._cache.get(name)
            if hit is not None:
                self._cache.move_to_end(name)
                return hit
            fut = self._pending.get(name)
        got = fut.result() if fut is not None else self._load_run(self._file_runs[self._run_of[name]])
        with self._lock:
            for n in got:
                if self._pending.get(n) is fut:
                    self._pending.pop(n, None)
        for n, b_ in got.items():               # the whole run goes to the (bounded) cache
            self._put(n, self._array(n, b_))
        arr = self._cache.get(name)
        if arr is None:                         # evicted at once by a run bigger than the cache
            arr = self._array(name, got[name])
        self._read_ahead(name)
        return arr

    def f32(self, name):
        import numpy as np
        return np.asarray(self.raw(name), dtype=np.float32)

    def tensor_bytes(self, name) -> bytes:
        return self.raw(name).tobytes()

    def weight_bytes(self) -> int:
        return sum(b - a for a, b in self._span.values())

    # ---- whole-model hashes
    def origin_hash(self) -> str:
        """Same definition as tensors.Checkpoint.origin_hash: SHA-256 over (name, dtype, shape, bytes) in name
        order. Streams every tensor once (read ahead by the pool), nothing is kept."""
        h = hashlib.sha256()
        names = self.names()
        runs = self._runs(names)
        futs: OrderedDict[int, object] = OrderedDict()
        nxt, inflight = 0, 0

        def fill():
            nonlocal nxt, inflight
            while nxt < len(runs) and inflight <= self._ahead:
                futs[nxt] = self._pool.submit(self._load_run, runs[nxt])
                inflight += runs[nxt][2] - runs[nxt][1]
                nxt += 1
        fill()
        for i, run in enumerate(runs):
            got = futs.pop(i).result()
            for name in run[3]:
                _, dt, shape = self._index[name]
                h.update(name.encode())
                h.update(b"\0" + dt.encode() + b"\0" + json.dumps(list(shape)).encode() + b"\0")
                h.update(got[name])
            inflight -= run[2] - run[1]
            del got
            fill()
        return h.hexdigest()

    def file_hashes(self, small_max: int = 16 << 20) -> dict[str, str]:
        """SHA-256 of every repository file (dot files left out), each streamed once; files up to small_max bytes
        are also kept for the non-weight parts."""
        if self._file_sha is not None:
            return self._file_sha

        def one(f):
            url = f"{self.base}/{f}"
            h, size, keep = hashlib.sha256(), 0, bytearray()
            for k in range(5):
                try:
                    h, size, keep = hashlib.sha256(), 0, bytearray()
                    with urllib.request.urlopen(_req(url, token=self.token), timeout=300) as r:
                        while chunk := r.read(1 << 24):
                            h.update(chunk)
                            size += len(chunk)
                            if size <= small_max:
                                keep += chunk
                    break
                except Exception:  # noqa: BLE001
                    if k == 4:
                        raise
                    time.sleep(3 * (k + 1))
            with self._lock:
                self.bytes_read += size
            return f, h.hexdigest(), (bytes(keep) if size <= small_max else None), size
        out, self.repo_bytes = {}, 0
        for f, hx, data, size in self._pool.map(one, self.repo_files):
            self.repo_bytes += size
            out[f] = hx
            if data is not None:
                self._small[f] = data
        self._file_sha = out
        return out

    def weight_files(self) -> dict[str, str]:
        fh = self.file_hashes()
        return {f: fh[f] for f in self.files if f in fh}

    def components(self) -> dict:
        from .components import MapSource, collect
        fh = self.file_hashes()
        return collect(MapSource(dict(self._small), fh))

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def open_stream(spec: str, **kw):
    """`hf:owner/repo@revision` -> HFStream under the same views as open_model. The revision is resolved to the
    full commit so every request reads the same snapshot."""
    s = spec[3:] if spec.startswith("hf:") else spec
    repo, _, rev = s.partition("@")
    api = json.loads(_get(f"{ENDPOINT.rstrip('/')}/api/models/{repo}/revision/{rev or 'main'}"))
    base = HFStream(repo, api["sha"], endpoint=ENDPOINT, **kw)
    from .formats import apply_views
    from .readers.merged import MergedView, is_merged
    ck = apply_views(base)
    ck = MergedView(ck) if is_merged(ck.names()) else ck
    ck._stream = base
    return ck


def open_headers(spec: str):
    """`hf:owner/repo[@revision]` -> HFHeaders under the same views open_model applies (quantized formats, gpt-oss
    fused experts, merged projections)."""
    s = spec[3:] if spec.startswith("hf:") else spec
    repo, _, rev = s.partition("@")
    from .formats import apply_views
    from .readers.merged import MergedView, is_merged
    ck = apply_views(HFHeaders(repo, rev or "main", endpoint=ENDPOINT))
    return MergedView(ck) if is_merged(ck.names()) else ck
