"""Minimal, dependency-light safetensors reader/writer.

Reads BF16 / F16 / F32 / F64 / F8 checkpoints (single file or sharded with
model.safetensors.index.json) as numpy memory maps, so a 7B model can be scanned
layer by layer without loading everything into RAM.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import ml_dtypes
import numpy as np

_DTYPES = {
    "F64": np.dtype(np.float64),
    "F32": np.dtype(np.float32),
    "F16": np.dtype(np.float16),
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F8_E4M3": np.dtype(ml_dtypes.float8_e4m3fn),
    "F8_E5M2": np.dtype(ml_dtypes.float8_e5m2),
    "I64": np.dtype(np.int64),
    "I32": np.dtype(np.int32),
    "I16": np.dtype(np.int16),
    "I8": np.dtype(np.int8),
    "U8": np.dtype(np.uint8),
    "BOOL": np.dtype(np.bool_),
}
_NAMES = {v: k for k, v in _DTYPES.items()}


class Checkpoint:
    """Lazy view over the tensors of a model directory or a .safetensors file."""

    def __init__(self, path: str | Path):
        path = Path(path)
        self.root = path if path.is_dir() else path.parent
        files = self._find_files(path)
        if not files:
            raise FileNotFoundError(f"no .safetensors files under {path}")
        self._index: dict[str, tuple[Path, str, tuple[int, ...], int, int]] = {}
        for f in files:
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n))
            base = 8 + n
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                s, e = meta["data_offsets"]
                self._index[name] = (f, meta["dtype"], tuple(meta["shape"]), base + s, base + e)
        self.config = self._load_config()

    @staticmethod
    def _find_files(path: Path) -> list[Path]:
        if path.is_file():
            return [path]
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            weight_map = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
            return sorted({path / v for v in weight_map.values()})
        return sorted(path.glob("*.safetensors"))

    def _load_config(self) -> dict:
        cfg = self.root / "config.json"
        return json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}

    def names(self) -> list[str]:
        return sorted(self._index)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def shape(self, name: str) -> tuple[int, ...]:
        return self._index[name][2]

    def dtype(self, name: str) -> str:
        return self._index[name][1]

    def raw(self, name: str) -> np.ndarray:
        f, dt, shape, s, e = self._index[name]
        dtype = _DTYPES[dt]
        count = (e - s) // dtype.itemsize
        arr = np.memmap(f, dtype=dtype, mode="r", offset=s, shape=(count,))
        return arr.reshape(shape) if shape else arr.reshape(())

    def f32(self, name: str) -> np.ndarray:
        return np.asarray(self.raw(name), dtype=np.float32)

    def tensor_bytes(self, name: str) -> bytes:
        f, _, _, s, e = self._index[name]
        with open(f, "rb") as fh:
            fh.seek(s)
            return fh.read(e - s)

    def weight_bytes(self) -> int:
        return sum(f.stat().st_size for f in self._find_files(self.root))

    def origin_hash(self) -> str:
        """SHA-256 over (name, dtype, shape, raw bytes) of every tensor in sorted order.

        Full 32-byte hex is returned; URIs use the first 16 bytes (32 hex chars).
        Tied / aliased tensors are hashed once per name, as stored.
        """
        h = hashlib.sha256()
        for name in self.names():
            _, dt, shape, _, _ = self._index[name]
            h.update(name.encode())
            h.update(b"\0" + dt.encode() + b"\0" + json.dumps(list(shape)).encode() + b"\0")
            f, _, _, s, e = self._index[name]
            with open(f, "rb") as fh:
                fh.seek(s)
                remaining = e - s
                while remaining:
                    chunk = fh.read(min(remaining, 1 << 24))
                    h.update(chunk)
                    remaining -= len(chunk)
        return h.hexdigest()


def save_safetensors(tensors: dict[str, np.ndarray], path: str | Path,
                     metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    blobs = []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dt = _NAMES[arr.dtype]
        b = arr.tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + len(b)]}
        offset += len(b)
        blobs.append(b)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for b in blobs:
            fh.write(b)


class DictCheckpoint:
    """In-memory stand-in for Checkpoint (same read interface)."""

    def __init__(self, tensors: dict[str, np.ndarray], config: dict | None = None):
        self.tensors = tensors
        self.config = config or {}

    def names(self) -> list[str]:
        return sorted(self.tensors)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.tensors[name].shape)

    def dtype(self, name: str) -> str:
        return _NAMES[self.tensors[name].dtype]

    def raw(self, name: str) -> np.ndarray:
        return self.tensors[name]

    def f32(self, name: str) -> np.ndarray:
        return np.asarray(self.tensors[name], dtype=np.float32)

    @classmethod
    def load(cls, ckpt: "Checkpoint", dtype=np.float32) -> "DictCheckpoint":
        return cls({n: np.array(ckpt.raw(n), dtype=dtype) for n in ckpt.names()}, dict(ckpt.config))

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        save_safetensors(self.tensors, d / "model.safetensors")
        if self.config:
            (d / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf-8", newline="\n")
