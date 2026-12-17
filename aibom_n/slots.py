"""Slot addressing for AIBOM-N v0.2.

A *slot* is the smallest functional sub-unit the standard tracks: one FFN neuron,
one attention query head, one KV head group, one MoE router row, or (fallback)
one whole tensor / layer.

slot_uid (uint64) bit layout -- unchanged from v0.1 except the added unit types:

    63..60  unit_type  4 bit
    59..48  layer_id  12 bit   (0xFFF = not in a layer, e.g. embeddings)
    47..32  block_id  16 bit   (MoE expert id; 0xFFFF = dense / non-expert)
    31..0   unit_idx  32 bit
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag

GLOBAL_LAYER = 0xFFF
DENSE_BLOCK = 0xFFFF


class UnitType(IntEnum):
    FFN_NEURON = 0x1     # row i of gate/up (+ bias) and column i of down
    ROUTER_ROW = 0x2     # MoE router row e (block_id = e)
    ATTN_HEAD = 0x3      # query head h: q rows (+ bias) and o_proj columns
    SSM_CHANNEL = 0x4    # reserved: SSM / recurrent state channel
    PROJ_ROW = 0x5       # KV head group g: k rows + v rows (+ biases)
    TENSOR = 0x6         # v0.2: one whole tensor (norms, embeddings, unknown archs)
    LAYER = 0x7          # v0.2: one whole layer block (merge lineage, no weights read)
    COMPONENT = 0x8      # v0.2: a non-weight part (tokenizer, chat template, config, code, pickle); block = kind

    @property
    def short(self) -> str:
        return _SHORT[self]


_SHORT = {
    UnitType.FFN_NEURON: "ffn",
    UnitType.ROUTER_ROW: "router",
    UnitType.ATTN_HEAD: "head",
    UnitType.SSM_CHANNEL: "ssm",
    UnitType.PROJ_ROW: "kv",
    UnitType.TENSOR: "tensor",
    UnitType.LAYER: "layer",
    UnitType.COMPONENT: "comp",
}
_FROM_SHORT = {v: k for k, v in _SHORT.items()}


class Status(IntFlag):
    """status_flag is a bitmask in v0.2 (v0.1 left this ambiguous)."""
    ACTIVE = 0x01
    TRANSPLANTED = 0x02
    REVOKED = 0x04       # a revoked slot must not also carry ACTIVE


def pack(unit_type: int, layer_id: int, block_id: int, unit_idx: int) -> int:
    if not 0 <= unit_type < 16:
        raise ValueError(f"unit_type out of range: {unit_type}")
    if not 0 <= layer_id <= 0xFFF:
        raise ValueError(f"layer_id out of range: {layer_id}")
    if not 0 <= block_id <= 0xFFFF:
        raise ValueError(f"block_id out of range: {block_id}")
    if not 0 <= unit_idx <= 0xFFFFFFFF:
        raise ValueError(f"unit_idx out of range: {unit_idx}")
    return (unit_type << 60) | (layer_id << 48) | (block_id << 32) | unit_idx


@dataclass(frozen=True)
class SlotId:
    unit_type: UnitType
    layer_id: int
    block_id: int
    unit_idx: int

    @property
    def uid(self) -> int:
        return pack(self.unit_type, self.layer_id, self.block_id, self.unit_idx)

    @classmethod
    def from_uid(cls, uid: int) -> "SlotId":
        uid = int(uid)
        return cls(
            UnitType((uid >> 60) & 0xF),
            (uid >> 48) & 0xFFF,
            (uid >> 32) & 0xFFFF,
            uid & 0xFFFFFFFF,
        )

    def uri(self, origin_hash: str) -> str:
        return make_uri(origin_hash, self)

    def __str__(self) -> str:
        layer = "G" if self.layer_id == GLOBAL_LAYER else str(self.layer_id)
        block = "-" if self.block_id == DENSE_BLOCK else str(self.block_id)
        return f"{self.unit_type.short}/L{layer}/B{block}/U{self.unit_idx}"


def make_uri(origin_hash: str, slot: SlotId) -> str:
    """aibom://<origin_hash 16 bytes = 32 hex>/<type>/L<layer>/B<block>/U<idx>"""
    h = origin_hash.lower()
    if len(h) < 32:
        raise ValueError("origin_hash must be at least 16 bytes (32 hex chars)")
    return (f"aibom://{h[:32]}/{slot.unit_type.short}/L{slot.layer_id}"
            f"/B{slot.block_id}/U{slot.unit_idx}")


def parse_uri(uri: str) -> tuple[str, SlotId]:
    if not uri.startswith("aibom://"):
        raise ValueError("not an aibom:// URI")
    parts = uri[len("aibom://"):].split("/")
    if len(parts) != 5:
        raise ValueError(f"malformed URI: {uri}")
    origin, kind, lay, blk, idx = parts
    if len(origin) != 32:
        raise ValueError("origin_hash in URI must be 32 hex chars")
    return origin, SlotId(_FROM_SHORT[kind], int(lay[1:]), int(blk[1:]), int(idx[1:]))
