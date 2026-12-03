"""
Write a dense Llama or Qwen model and the Sparky heads to the `.spky` file the engine loads.

Format version 2, little-endian. `sparky_engine.c` reads this layout.

Header (64 bytes):
  magic "SPKY", version u32 = 2, then u32 fields
  d_model, d_ff, n_layers, early_layer, n_heads, n_kv_heads, vocab_size,
  lora_rank, max_seq_len, quant_mode, flags, router_hidden,
  rope_theta f32, rms_norm_eps f32.

Payload, in order:
  token embedding
  each layer: attn RMSNorm, Wq, bq, Wk, bk, Wv, bv, Wo, ffn RMSNorm, Wgate, Wup, Wdown
  final RMSNorm, lm_head
  early router, final router (LayerNorm weight/bias, W1, b1, W2, b2)
  early-token residual: LayerNorm weight/bias and a DxD projection (fp32)
  output-head LoRA A [R, D], B [V, R] when lora_rank > 0
  calibrator: five 13-feature heads, then one threshold record per bucket

`quant_mode` 0 stores matrices as fp32, 1 as Q8_0 blocks of 32, and 2 as Q4_0 blocks of 32.
Norms, biases, routers, the early residual, and the LoRA stay fp32 either way.
"""

from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

SPKY_MAGIC = b"SPKY"
SPKY_VERSION = 2
HEADER_FMT = "<4s13Iff"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

SPARKY_PLATT_DIM = 13
SPARKY_MAX_BUCKETS = 128


def fnv1a_bucket_hash(model: str, provider: str, thinking_mode: str) -> int:
    """Match `sparky_bucket_hash` in the engine."""
    m = (model or "").strip() or "unknown"
    p = (provider or "").strip().lower() or "unknown"
    t = (thinking_mode or "").strip().lower() or "auto"
    key = f"{m}|{p}|{t}"
    h = 14695981039346656037
    for b in key.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def quantize_q8_0_matrix(arr: np.ndarray) -> bytes:
    """Block-32 int8 quantization, matching `sparky_q8_0_quantize`."""
    mat = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(mat)):
        raise ValueError("Cannot export non-finite (NaN/Inf) weights to .spky")
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    rows, cols = mat.shape
    pad = (-cols) % 32
    if pad:
        mat = np.pad(mat, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
    bpr = mat.shape[1] // 32
    blocks = mat.reshape(rows * bpr, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.where(amax > 1e-12, amax / 127.0, 1.0).astype("<f4")
    inv = np.where(amax > 1e-12, 127.0 / np.where(amax > 1e-12, amax, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    dt = np.dtype([("scale", "<f4"), ("qs", "i1", (32,))])
    packed = np.empty(len(scales), dtype=dt)
    packed["scale"] = scales
    packed["qs"] = q
    return packed.tobytes()


def quantize_q4_0_matrix(arr: np.ndarray) -> bytes:
    """Block-32 int4 quantization, matching `sparky_q4_0_quantize`."""
    mat = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(mat)):
        raise ValueError("Cannot export non-finite (NaN/Inf) weights to .spky")
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    rows, cols = mat.shape
    pad = (-cols) % 32
    if pad:
        mat = np.pad(mat, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
    bpr = mat.shape[1] // 32
    blocks = mat.reshape(rows * bpr, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.where(amax > 1e-12, amax / 7.0, 1.0).astype("<f4")
    inv = np.where(amax > 1e-12, 7.0 / np.where(amax > 1e-12, amax, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[:, None]), -7, 7).astype(np.int16) + 8
    lo = q[:, :16].astype(np.uint8) & 0x0F
    hi = (q[:, 16:].astype(np.uint8) & 0x0F) << 4
    dt = np.dtype([("scale", "<f4"), ("qs", "u1", (16,))])
    packed = np.empty(len(scales), dtype=dt)
    packed["scale"] = scales
    packed["qs"] = lo | hi
    return packed.tobytes()


def _encode_platt_head(head_dict: Optional[Dict[str, Any]]) -> bytes:
    if not head_dict or "coef" not in head_dict:
        return struct.pack(f"<{SPARKY_PLATT_DIM}ffI", *([0.0] * SPARKY_PLATT_DIM), 0.0, 0)
    coef = [float(x) for x in head_dict["coef"]]
    if len(coef) != SPARKY_PLATT_DIM:
        raise ValueError(f"Expected {SPARKY_PLATT_DIM} Platt coefficients, got {len(coef)}")
    intercept = float(head_dict.get("intercept", 0.0))
    if not all(np.isfinite(coef)) or not np.isfinite(intercept):
        raise ValueError("Non-finite Platt calibrator weights")
    return struct.pack(f"<{SPARKY_PLATT_DIM}ffI", *coef, intercept, 1)


def _normalize_calibrator_input(calibrator: Any) -> Dict[str, Any]:
    """Accept a `ProviderPlattCalibrator`, its `.state` dict, or a 13-feature edge dict."""
    if not calibrator:
        return {}
    if hasattr(calibrator, "to_edge_calibrator_dict"):
        return calibrator.to_edge_calibrator_dict()
    if isinstance(calibrator, dict):
        heads = calibrator.get("heads")
        if isinstance(calibrator.get("edge_platt"), dict) or (
            isinstance(heads, dict) and "content_early" in heads
        ):
            from .calibrator import ProviderPlattCalibrator
            return ProviderPlattCalibrator(calibrator).to_edge_calibrator_dict()
        if "content_early" in calibrator or "content_l10" in calibrator:
            return calibrator
        raise ValueError("Calibrator has no 13-feature heads")
    raise TypeError(f"Unsupported calibrator object: {type(calibrator).__name__}")


def encode_binary_calibrator(calibrator_state: Any) -> bytes:
    """Encode a calibrator into the engine's wire layout."""
    st = _normalize_calibrator_input(calibrator_state)
    out = bytearray()
    out.extend(_encode_platt_head(st.get("content_early") or st.get("content_l10")))
    out.extend(_encode_platt_head(st.get("reason_early") or st.get("reasoning_l10")))
    out.extend(_encode_platt_head(st.get("content_final") or st.get("content_l28")))
    out.extend(_encode_platt_head(st.get("reason_final") or st.get("reason_l28") or st.get("reasoning_l28")))
    out.extend(_encode_platt_head(st.get("tool_abstain_early") or st.get("tool_abstain_l10")))
    out.extend(struct.pack("<f", float(st.get("tau_tool_abstain_early", st.get("tau_tool_abstain_l10", 1.01)))))

    buckets_map = st.get("buckets", {}) or {}
    items = list(buckets_map.items())[:SPARKY_MAX_BUCKETS]
    out.extend(struct.pack("<I", len(items)))
    for bkey, bval in items:
        parts = str(bkey).split("|")
        m = parts[0] if len(parts) > 0 else "unknown"
        p = parts[1] if len(parts) > 1 else "unknown"
        tm = parts[2] if len(parts) > 2 else "auto"
        kh = fnv1a_bucket_hash(m, p, tm)
        out.extend(
            struct.pack(
                "<QffffIII",
                kh,
                float(bval.get("tau_content_early", bval.get("tau_content_l10", 1.01))),
                float(bval.get("tau_reason_early", bval.get("tau_reason_l10", 1.01))),
                float(bval.get("tau_content_final", bval.get("tau_content_l28", 1.01))),
                float(bval.get("tau_reason_final", bval.get("tau_reason_l28", 1.01))),
                int(bval.get("cal_emits", 0)),
                int(bval.get("cal_ok", 0)),
                1,
            )
        )
    return bytes(out)


def _check_shape(name: str, arr: np.ndarray, expected: Tuple[int, ...]) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype="<f4")
    if a.shape != expected:
        raise ValueError(f"Weight '{name}' has shape {a.shape}, expected {expected}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Weight '{name}' contains NaN or Inf")
    return a


def write_spky_bundle(
    out_path: Path,
    *,
    d_model: int,
    d_ff: int,
    n_layers: int,
    early_layer: int,
    n_heads: int,
    n_kv_heads: int,
    vocab_size: int,
    lora_rank: int,
    max_seq_len: int,
    weights: Dict[str, np.ndarray],
    vocab_out: Optional[int] = None,
    router_hidden: Optional[int] = None,
    calibrator_state: Any = None,
    quant_mode: int = 0,
    rope_theta: float = 10000.0,
    rms_norm_eps: float = 1e-6,
    fold_norms: bool = False,
) -> None:
    """Write a `.spky` file that `sparky_load_file` can read."""
    if quant_mode not in (0, 1, 2):
        raise ValueError("quant_mode must be 0 (FP32), 1 (Q8_0), or 2 (Q4_0)")
    if d_model % n_heads != 0 or n_heads % n_kv_heads != 0 or (d_model // n_heads) % 2 != 0:
        raise ValueError("Invalid head dimensions for GQA + RoPE")
    if early_layer < 0 or early_layer >= n_layers:
        raise ValueError("early_layer must be in [0, n_layers)")
    if not np.isfinite(rope_theta) or rope_theta < 10.0:
        raise ValueError("rope_theta must be finite and >= 10.0")
    if not np.isfinite(rms_norm_eps) or not (1e-12 <= rms_norm_eps <= 1e-2):
        raise ValueError("rms_norm_eps must be finite and in [1e-12, 1e-2]")

    if router_hidden is None:
        router_hidden = int(weights["early_rt_w1"].shape[0])
    if vocab_out is None:
        vocab_out = int(weights["lm_head"].shape[0])
    if vocab_out <= 0 or (vocab_out != vocab_size and vocab_out > 65535):
        raise ValueError("Decoupled vocab_out must be in [1, 65535]")
    hd = d_model // n_heads
    kv_dim = n_kv_heads * hd
    flags = 2 | ((int(vocab_out) << 16) if vocab_out != vocab_size else 0)

    header = struct.pack(
        HEADER_FMT,
        SPKY_MAGIC,
        SPKY_VERSION,
        d_model,
        d_ff,
        n_layers,
        early_layer,
        n_heads,
        n_kv_heads,
        vocab_size,
        lora_rank,
        max_seq_len,
        quant_mode,
        flags,
        router_hidden,
        float(rope_theta),
        float(rms_norm_eps),
    )

    w_eff = dict(weights)
    if fold_norms:
        ones_d = np.ones((d_model,), dtype=np.float32)
        for l in range(n_layers):
            an = np.asarray(w_eff[f"l{l}.attn_norm"], dtype=np.float32)
            w_eff[f"l{l}.wq"] = np.asarray(w_eff[f"l{l}.wq"], dtype=np.float32) * an[None, :]
            w_eff[f"l{l}.wk"] = np.asarray(w_eff[f"l{l}.wk"], dtype=np.float32) * an[None, :]
            w_eff[f"l{l}.wv"] = np.asarray(w_eff[f"l{l}.wv"], dtype=np.float32) * an[None, :]
            w_eff[f"l{l}.attn_norm"] = ones_d
            fn = np.asarray(w_eff[f"l{l}.ffn_norm"], dtype=np.float32)
            w_eff[f"l{l}.w_gate"] = np.asarray(w_eff[f"l{l}.w_gate"], dtype=np.float32) * fn[None, :]
            w_eff[f"l{l}.w_up"]   = np.asarray(w_eff[f"l{l}.w_up"], dtype=np.float32) * fn[None, :]
            w_eff[f"l{l}.ffn_norm"] = ones_d

    def _enc(name: str, expected: Tuple[int, ...], allow_quant: bool = True) -> bytes:
        arr = _check_shape(name, w_eff[name], expected)
        if quant_mode == 1 and allow_quant:
            return quantize_q8_0_matrix(arr)
        if quant_mode == 2 and allow_quant:
            return quantize_q4_0_matrix(arr)
        return arr.tobytes()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            f.write(_enc("tok_embed", (vocab_size, d_model), allow_quant=True))
            def _vec(name: str, n: int, fill: float) -> bytes:
                if name in weights:
                    return _enc(name, (n,), allow_quant=False)
                return np.full((n,), fill, dtype="<f4").tobytes()

            for l in range(n_layers):
                f.write(_enc(f"l{l}.attn_norm", (d_model,), allow_quant=False))
                f.write(_enc(f"l{l}.wq", (d_model, d_model), allow_quant=True))
                f.write(_vec(f"l{l}.bq", d_model, 0.0))
                f.write(_enc(f"l{l}.wk", (kv_dim, d_model), allow_quant=True))
                f.write(_vec(f"l{l}.bk", kv_dim, 0.0))
                f.write(_enc(f"l{l}.wv", (kv_dim, d_model), allow_quant=True))
                f.write(_vec(f"l{l}.bv", kv_dim, 0.0))
                f.write(_enc(f"l{l}.wo", (d_model, d_model), allow_quant=True))
                f.write(_enc(f"l{l}.ffn_norm", (d_model,), allow_quant=False))
                f.write(_enc(f"l{l}.w_gate", (d_ff, d_model), allow_quant=True))
                f.write(_enc(f"l{l}.w_up", (d_ff, d_model), allow_quant=True))
                f.write(_enc(f"l{l}.w_down", (d_model, d_ff), allow_quant=True))
            f.write(_enc("final_norm", (d_model,), allow_quant=False))
            f.write(_enc("lm_head", (vocab_out, d_model), allow_quant=True))
            for prefix in ("early_rt", "deep_rt"):
                f.write(_enc(f"{prefix}_ln_w", (d_model,), allow_quant=False))
                f.write(_enc(f"{prefix}_ln_b", (d_model,), allow_quant=False))
                f.write(_enc(f"{prefix}_w1", (router_hidden, d_model), allow_quant=False))
                f.write(_enc(f"{prefix}_b1", (router_hidden,), allow_quant=False))
                f.write(_enc(f"{prefix}_w2", (3, router_hidden), allow_quant=False))
                f.write(_enc(f"{prefix}_b2", (3,), allow_quant=False))
            if "early_lm_ln_w" in weights:
                f.write(_enc("early_lm_ln_w", (d_model,), allow_quant=False))
                f.write(_enc("early_lm_ln_b", (d_model,), allow_quant=False))
                f.write(_enc("early_lm_proj", (d_model, d_model), allow_quant=False))
            else:
                f.write(np.ones(d_model, dtype="<f4").tobytes())
                f.write(np.zeros(d_model, dtype="<f4").tobytes())
                f.write(np.zeros((d_model, d_model), dtype="<f4").tobytes())
            if lora_rank > 0:
                if "lora_A" in weights:
                    lora_a = _check_shape("lora_A", weights["lora_A"], (lora_rank, d_model))
                else:
                    rng = np.random.default_rng(42)
                    lora_a = (rng.standard_normal((lora_rank, d_model)) / np.sqrt(float(d_model))).astype("<f4")
                if "lora_B" in weights:
                    lora_b = _check_shape("lora_B", weights["lora_B"], (vocab_out, lora_rank))
                else:
                    lora_b = np.zeros((vocab_out, lora_rank), dtype="<f4")
                f.write(lora_a.tobytes())
                f.write(lora_b.tobytes())
            f.write(encode_binary_calibrator(calibrator_state))
            f.flush()
            os.fsync(f.fileno())
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def read_spky_header(path: Path) -> Dict[str, Union[int, float]]:
    """Read only the 64-byte `.spky` header without loading the full checkpoint into RAM."""
    with path.open("rb") as f:
        data = f.read(HEADER_SIZE)
    if len(data) < HEADER_SIZE:
        raise ValueError("Truncated .spky file")
    vals = struct.unpack(HEADER_FMT, data)
    if vals[0] != SPKY_MAGIC:
        raise ValueError(f"Invalid magic: {vals[0]!r}")
    int_keys = (
        "version", "d_model", "d_ff", "n_layers", "early_layer",
        "n_heads", "n_kv_heads", "vocab_size", "lora_rank",
        "max_seq_len", "quant_mode", "flags", "router_hidden",
    )
    out: Dict[str, Union[int, float]] = {k: int(vals[i + 1]) for i, k in enumerate(int_keys)}
    vout_hdr = int(out["flags"]) >> 16
    out["vocab_out"] = vout_hdr if vout_hdr > 0 else int(out["vocab_size"])
    out["rope_theta"] = float(vals[14]) if float(vals[14]) > 0.0 else 10000.0
    out["rms_norm_eps"] = float(vals[15]) if float(vals[15]) > 0.0 else 1e-6
    return out


def _weight(tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


def _bias_or_zeros(module, n: int) -> np.ndarray:
    bias = getattr(module, "bias", None)
    if bias is None:
        return np.zeros(n, dtype=np.float32)
    arr = _weight(bias)
    if arr.shape != (n,):
        raise ValueError(f"Bias shape {arr.shape} does not match {(n,)}")
    return arr


def export_pytorch_to_spky(
    model: Any,
    heads: Any,
    out_path: Path,
    *,
    early_layer: int,
    max_seq_len: int = 128,
    lora_rank: int = 8,
    calibrator_state: Any = None,
    quant_mode: int = 0,
    fold_norms: bool = False,
) -> None:
    """Export a Llama-style model, the routers, and the calibrator to `.spky`."""
    cfg = model.config
    body = model.model
    if not hasattr(body, "layers") or not hasattr(body.layers[0].self_attn, "q_proj"):
        raise TypeError(
            "export_pytorch_to_spky supports dense Llama and Qwen models "
            "(q_proj, k_proj, v_proj, gate_proj, up_proj, down_proj). "
            "DeepSeek-V3 and R1 are not supported."
        )
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    d_model = int(cfg.hidden_size)
    kv_dim = n_kv * (d_model // n_heads)
    weights: Dict[str, np.ndarray] = {
        "tok_embed": _weight(body.embed_tokens.weight),
        "final_norm": _weight(body.norm.weight),
        "lm_head": _weight(model.lm_head.weight),
    }
    for l, layer in enumerate(body.layers):
        attn = layer.self_attn
        weights[f"l{l}.attn_norm"] = _weight(layer.input_layernorm.weight)
        weights[f"l{l}.wq"] = _weight(attn.q_proj.weight)
        weights[f"l{l}.bq"] = _bias_or_zeros(attn.q_proj, d_model)
        weights[f"l{l}.wk"] = _weight(attn.k_proj.weight)
        weights[f"l{l}.bk"] = _bias_or_zeros(attn.k_proj, kv_dim)
        weights[f"l{l}.wv"] = _weight(attn.v_proj.weight)
        weights[f"l{l}.bv"] = _bias_or_zeros(attn.v_proj, kv_dim)
        weights[f"l{l}.wo"] = _weight(attn.o_proj.weight)
        weights[f"l{l}.ffn_norm"] = _weight(layer.post_attention_layernorm.weight)
        weights[f"l{l}.w_gate"] = _weight(layer.mlp.gate_proj.weight)
        weights[f"l{l}.w_up"] = _weight(layer.mlp.up_proj.weight)
        weights[f"l{l}.w_down"] = _weight(layer.mlp.down_proj.weight)

    for prefix, seq in (("early_rt", heads.early_router), ("deep_rt", heads.deep_router)):
        weights[f"{prefix}_ln_w"] = _weight(seq[0].weight)
        weights[f"{prefix}_ln_b"] = _weight(seq[0].bias)
        weights[f"{prefix}_w1"] = _weight(seq[1].weight)
        weights[f"{prefix}_b1"] = _weight(seq[1].bias)
        weights[f"{prefix}_w2"] = _weight(seq[3].weight)
        weights[f"{prefix}_b2"] = _weight(seq[3].bias)
    weights["early_lm_ln_w"] = _weight(heads.early_lm_norm.weight)
    weights["early_lm_ln_b"] = _weight(heads.early_lm_norm.bias)
    weights["early_lm_proj"] = _weight(heads.early_lm_proj.weight)

    rope_theta = float(getattr(cfg, "rope_theta", 10000.0) or 10000.0)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6) or 1e-6)
    write_spky_bundle(
        out_path,
        d_model=d_model,
        d_ff=int(cfg.intermediate_size),
        n_layers=int(cfg.num_hidden_layers),
        early_layer=int(early_layer),
        n_heads=n_heads,
        n_kv_heads=n_kv,
        vocab_size=int(weights["tok_embed"].shape[0]),
        vocab_out=int(weights["lm_head"].shape[0]),
        lora_rank=int(lora_rank),
        max_seq_len=int(max_seq_len),
        weights=weights,
        router_hidden=int(heads.early_router[1].out_features),
        calibrator_state=calibrator_state,
        quant_mode=quant_mode,
        rope_theta=rope_theta,
        rms_norm_eps=rms_eps,
        fold_norms=fold_norms,
    )
