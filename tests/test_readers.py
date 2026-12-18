"""Readers for FP8 / NVFP4 / MXFP4 releases on tiny hand-built safetensors files (no torch needed).
Expected values are computed here from the format definitions, independently of aibom_n.readers."""
import json
import struct

import numpy as np
import pytest

from aibom_n.formats import open_model
from aibom_n.readers import (Fp8CompressedTensors, Fp8Native, Mxfp4GptOss, Nvfp4CompressedTensors, Nvfp4ModelOpt,
                             open_quantized)

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def e4m3(code: int) -> float:
    s = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 0xF, code & 7
    return s * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


def bf16_bytes(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def bf16_round(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16).view(np.float32)


def write_st(path, tensors):
    """tensors: name -> (dtype string, shape, raw bytes)."""
    header, off, blobs = {}, 0, []
    for n, (dt, shape, b) in tensors.items():
        header[n] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def model_dir(tmp_path, tensors, qc=None, extra=None):
    write_st(tmp_path / "model.safetensors", tensors)
    cfg = {"model_type": "llama", "num_hidden_layers": 1}
    if qc is not None:
        cfg["quantization_config"] = qc
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for k, v in (extra or {}).items():
        (tmp_path / k).write_text(json.dumps(v), encoding="utf-8")
    return tmp_path


rng = np.random.default_rng(7)
FP8_CODES = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], np.uint8)     # no NaN codes


def fp8(shape):
    c = rng.choice(FP8_CODES, size=shape).astype(np.uint8)
    return c, np.vectorize(e4m3)(c).astype(np.float32)


def test_fp8_native_block_with_edge_blocks(tmp_path):
    c, v = fp8((200, 136))                                       # 2 x 2 blocks of 128, last ones partial
    s = rng.uniform(0.001, 0.01, size=(2, 2)).astype(np.float32)
    d = model_dir(tmp_path, {"l.weight": ("F8_E4M3", c.shape, c.tobytes()),
                             "l.weight_scale_inv": ("F32", s.shape, s.tobytes()),
                             "l.input_scale": ("F32", (), np.float32(1).tobytes())},
                  {"quant_method": "fp8", "weight_block_size": [128, 128]})
    ck = open_model(d)
    assert isinstance(ck, Fp8Native)
    exp = v * np.repeat(np.repeat(s, 128, 0), 128, 1)[:200, :136]
    np.testing.assert_array_equal(ck.f32("l.weight"), exp)
    assert ck.names() == ["l.weight"] and set(ck.derived()) == {"l.weight_scale_inv", "l.input_scale"}
    assert ck.dtype("l.weight").startswith("FP8_E4M3_BLOCK")


def test_fp8_compressed_tensors_channel_bf16(tmp_path):
    c, v = fp8((8, 32))
    s = bf16_round(rng.uniform(0.001, 0.01, size=(8, 1)))
    qc = {"quant_method": "compressed-tensors", "format": "float-quantized",
          "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float", "strategy": "channel"}}}}
    d = model_dir(tmp_path, {"l.weight": ("F8_E4M3", c.shape, c.tobytes()),
                             "l.weight_scale": ("BF16", s.shape, bf16_bytes(s))}, qc)
    ck = open_model(d)
    assert isinstance(ck, Fp8CompressedTensors)
    np.testing.assert_array_equal(ck.f32("l.weight"), bf16_round(v * s))    # CT decompression returns BF16
    assert ck.dtype("l.weight") == "FP8_E4M3_CHANNEL"


def nibbles(shape):
    codes = rng.integers(0, 16, size=shape).astype(np.uint8)          # one e2m1 code per value
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    return packed, np.array(FP4, np.float32)[codes]


def test_nvfp4_modelopt(tmp_path):
    packed, v = nibbles((4, 64))
    sc = rng.choice(np.arange(0x30, 0x60, dtype=np.uint8), size=(4, 4))
    s2 = np.float32(0.0123)
    d = model_dir(tmp_path, {"l.weight": ("U8", packed.shape, packed.tobytes()),
                             "l.weight_scale": ("F8_E4M3", sc.shape, sc.tobytes()),
                             "l.weight_scale_2": ("F32", (), s2.tobytes()),
                             "l.input_scale": ("F32", (), np.float32(1).tobytes())},
                  extra={"hf_quant_config.json": {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}}})
    ck = open_model(d)
    assert isinstance(ck, Nvfp4ModelOpt)
    blk = np.vectorize(e4m3)(sc).astype(np.float32) * s2
    exp = (v.reshape(4, 4, 16) * blk[:, :, None]).reshape(4, 64)
    np.testing.assert_array_equal(ck.f32("l.weight"), exp)
    assert ck.shape("l.weight") == (4, 64) and ck.dtype("l.weight") == "NVFP4"


def test_nvfp4_compressed_tensors(tmp_path):
    packed, v = nibbles((4, 32))
    sc = rng.choice(np.arange(0x30, 0x60, dtype=np.uint8), size=(4, 2))
    gs = np.array([448 * 6 / 0.37], np.float32)
    d = model_dir(tmp_path, {"l.weight_packed": ("U8", packed.shape, packed.tobytes()),
                             "l.weight_scale": ("F8_E4M3", sc.shape, sc.tobytes()),
                             "l.weight_global_scale": ("F32", (1,), gs.tobytes()),
                             "l.input_global_scale": ("F32", (1,), gs.tobytes())},
                  {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"})
    ck = open_model(d)
    assert isinstance(ck, Nvfp4CompressedTensors)
    blk = np.vectorize(e4m3)(sc).astype(np.float32) / gs[0]
    exp = bf16_round((v.reshape(4, 2, 16) * blk[:, :, None]).reshape(4, 32))
    np.testing.assert_array_equal(ck.f32("l.weight"), exp)
    assert ck.names() == ["l.weight"]


def test_mxfp4_gpt_oss_layout(tmp_path):
    e, o, g = 2, 3, 2
    codes = rng.integers(0, 16, size=(e, o, g, 32)).astype(np.uint8)
    blocks = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)          # [E, out, G, 16]
    scales = rng.integers(120, 134, size=(e, o, g)).astype(np.uint8)
    d = model_dir(tmp_path, {"m.experts.down_proj_blocks": ("U8", blocks.shape, blocks.tobytes()),
                             "m.experts.down_proj_scales": ("U8", scales.shape, scales.tobytes())},
                  {"quant_method": "mxfp4"})
    ck = open_model(d)
    assert isinstance(ck, Mxfp4GptOss)
    vals = np.array(FP4, np.float32)[codes] * np.exp2(scales.astype(np.float32) - 127)[..., None]
    exp = vals.reshape(e, o, g * 32).transpose(0, 2, 1)                              # [E, in, out]
    np.testing.assert_array_equal(ck.f32("m.experts.down_proj"), exp)
    assert ck.shape("m.experts.down_proj") == (e, g * 32, o)


def test_plain_checkpoint_untouched(tmp_path):
    w = rng.standard_normal((4, 4)).astype(np.float32)
    d = model_dir(tmp_path, {"l.weight": ("F32", w.shape, w.tobytes())})
    ck = open_quantized(d)
    assert not hasattr(ck, "derived")
    np.testing.assert_array_equal(ck.f32("l.weight"), w)


@pytest.mark.parametrize("x", [1.0, 1.00390625, 1.005859375, -3.14159, 65504.0, 1e-30])
def test_bf16_rounding_matches_definition(x):
    from aibom_n.readers.base import round_bf16
    assert round_bf16(np.array([x], np.float32))[0] == bf16_round(np.array([x], np.float32))[0]
