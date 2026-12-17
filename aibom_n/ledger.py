"""ledger.parquet -- one row per slot, sorted by slot_uid.

Required in every profile: slot_uid, status_flag, origin_ref.
Generic profile adds weight_fp_b3 (+ optional sketch/norm for Tier 2).
Merged or assembled models add origin_slot_uid.
Readers ignore columns they do not know, so ledgers stay readable across builds.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LEDGER_FILE = "ledger.parquet"

# name -> (arrow type, numpy dtype or None for special handling)
COLUMNS: dict[str, tuple] = {
    "slot_uid": (pa.uint64(), np.uint64),
    "status_flag": (pa.uint8(), np.uint8),
    "origin_ref": (pa.uint16(), np.uint16),        # first source (0 = this model's own training)
    "origin_slot_uid": (pa.uint64(), np.uint64),   # slot address in the first source
    "weight_fp_b3": (pa.binary(8), None),          # exact 64-bit BLAKE3 of master fp32 vector
    "sketch": (pa.binary(32), None),               # quantization-robust sketch, int8 x 32
    "norm_f16": (pa.uint16(), None),               # float16 bits of the slot vector norm
    "sketch_c": (pa.binary(32), None),             # canonical (scale-folding invariant) sketch, int8 x 32
    "norm_c": (pa.uint16(), None),                 # float16 bits of the canonical vector norm
}
REQUIRED = ("slot_uid", "status_flag", "origin_ref")
DICTIONARY = {"status_flag", "origin_ref"}         # low-cardinality columns, dictionary-encoded


@dataclass
class Ledger:
    slot_uid: np.ndarray                      # uint64
    status_flag: np.ndarray                   # uint8
    origin_ref: np.ndarray                    # uint16
    origin_slot_uid: np.ndarray | None = None
    weight_fp_b3: list[bytes] | None = None
    sketch: np.ndarray | None = None          # (n, 32) int8
    norm_f16: np.ndarray | None = None        # (n,) float16
    sketch_c: np.ndarray | None = None        # (n, 32) int8, canonical v1
    norm_c: np.ndarray | None = None          # (n,) float16, canonical v1
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.slot_uid)

    def _cols(self) -> list[str]:
        return [f.name for f in fields(self) if f.name in COLUMNS]

    def sorted(self) -> "Ledger":
        order = np.argsort(self.slot_uid, kind="stable")
        def take(a):
            if a is None:
                return None
            return a[order] if isinstance(a, np.ndarray) else [a[i] for i in order]
        return Ledger(**{c: take(getattr(self, c)) for c in self._cols()})

    def index(self) -> dict[int, int]:
        return {int(u): i for i, u in enumerate(self.slot_uid)}

    def write(self, path: str | Path) -> None:
        n = len(self)
        arrays, schema = {}, []
        for c in self._cols():
            typ, _ = COLUMNS[c]
            v = getattr(self, c)
            if v is None:
                arr = pa.nulls(n).cast(typ)
            elif c in ("sketch", "sketch_c"):
                arr = pa.array([r.tobytes() for r in v], typ)
            elif c in ("norm_f16", "norm_c"):
                arr = pa.array(np.asarray(v).astype(np.float16).view(np.uint16), typ)
            else:
                arr = pa.array(v, typ)
            arrays[c] = arr
            schema.append(pa.field(c, typ, nullable=c not in REQUIRED))
        table = pa.table(arrays, schema=pa.schema(schema))
        pq.write_table(table, path, compression="zstd",
                       use_dictionary=[c for c in arrays if c in DICTIONARY],
                       write_statistics=True)

    @classmethod
    def read(cls, path: str | Path) -> "Ledger":
        t = pq.read_table(path)
        known = {f.name for f in fields(cls)}
        out = {}
        for c in t.column_names:
            if c not in known or c not in COLUMNS:
                continue                               # column from another build or a newer spec
            col = t.column(c)
            if col.null_count == len(col) and c not in REQUIRED:
                continue
            if c == "weight_fp_b3":
                out[c] = col.to_pylist()
            elif c in ("sketch", "sketch_c"):
                out[c] = np.frombuffer(b"".join(col.to_pylist()), dtype=np.int8).reshape(-1, 32).copy()
            elif c in ("norm_f16", "norm_c"):
                out[c] = col.to_numpy().astype(np.uint16).view(np.float16).copy()
            else:
                out[c] = col.to_numpy(zero_copy_only=False).astype(COLUMNS[c][1])
        return cls(**out)


def bytes_per_slot(path: str | Path, n_slots: int) -> dict[str, float]:
    """On-disk bytes per slot, total and per column (compressed)."""
    md = pq.ParquetFile(path).metadata
    per: dict[str, int] = {}
    for rg in range(md.num_row_groups):
        r = md.row_group(rg)
        for c in range(r.num_columns):
            cc = r.column(c)
            per[cc.path_in_schema] = per.get(cc.path_in_schema, 0) + cc.total_compressed_size
    total = Path(path).stat().st_size
    return {"total": total / n_slots, **{k: v / n_slots for k, v in per.items()}}
