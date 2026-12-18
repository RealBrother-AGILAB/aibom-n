"""dev22 (STR1): issuing and checking a ledger straight from a model hub (HTTP range reads), no local copy.
A local HTTP server stands in for the hub: /api/models/<repo>/revision/<rev> and /<repo>/resolve/<rev>/<file>."""
import hashlib
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from aibom_n import ops, remote

from conftest import tiny_llama

REV = "0123456789abcdef0123456789abcdef01234567"


class _Hub(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        root = Path(self.server.root)
        path = self.path.split("?")[0]
        if path.startswith("/api/models/"):
            body = json.dumps({"sha": REV, "siblings": [{"rfilename": f.relative_to(root / "m").as_posix()}
                                                        for f in sorted((root / "m").rglob("*")) if f.is_file()]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        f = root / "m" / path.split(f"/resolve/{REV}/", 1)[-1]
        if not f.is_file():
            self.send_error(404)
            return
        data = f.read_bytes()
        rng = self.headers.get("Range")
        if rng:
            a, b = (int(x) for x in rng.split("=")[1].split("-"))
            data = data[a:b + 1]
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    tiny_llama(bias=True).save(tmp_path / "m")
    (tmp_path / "m" / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    srv.root = str(tmp_path)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    monkeypatch.setattr(remote, "ENDPOINT", f"http://127.0.0.1:{srv.server_address[1]}")
    yield tmp_path
    srv.shutdown()


def test_stream_matches_local_copy(hub, key):
    k, pub = key
    ops.mint(hub / "m", hub / "local", name="acme/tiny@0123456789", key_path=k)
    ops.mint("hf:acme/tiny@main", hub / "stream", name="acme/tiny@0123456789", key_path=k)
    for f in ("ledger.parquet", "components.json"):
        assert (hub / "local" / f).read_bytes() == (hub / "stream" / f).read_bytes(), f
    a = json.loads((hub / "local" / "manifest.json").read_text(encoding="utf-8"))["model"]
    b = json.loads((hub / "stream" / "manifest.json").read_text(encoding="utf-8"))["model"]
    assert a == b and a["files"]["model.safetensors"] == hashlib.sha256((hub / "m" / "model.safetensors").read_bytes()).hexdigest()


def test_stream_verify(hub, key):
    k, pub = key
    ops.mint(hub / "m", hub / "local", key_path=k)
    v = ops.verify("hf:acme/tiny@main", hub / "local", pub)
    assert v["verdict"] == "exact" and v["exact_slots"] == v["compared_slots"]


def test_stream_reads_each_tensor_by_ranges(hub):
    ck = remote.open_stream("hf:acme/tiny@main")
    st = ck._stream
    assert st.revision_sha == REV and len(st._runs(st.names())) < len(st.names())   # adjacent tensors share a request
    from aibom_n.tensors import Checkpoint
    loc = Checkpoint(hub / "m")
    assert ck.origin_hash() == loc.origin_hash()
    for n in loc.names()[:5]:
        assert (ck.f32(n) == loc.f32(n)).all()


def test_stream_needs_out(hub):
    with pytest.raises(ValueError):
        ops.mint("hf:acme/tiny@main")
