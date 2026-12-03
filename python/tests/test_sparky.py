from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from sparky.calibrator import ProviderPlattCalibrator, _select_abstain_threshold_oof
from sparky.export_spky import HEADER_SIZE, read_spky_header, write_spky_bundle
from sparky.prompt import (
    build_deepseek_prompt,
    classify_deepseek_outcome,
    effective_sub_provider,
    extract_request_meta,
    infer_has_tools,
    infer_thinking_mode,
    is_ambiguous_provider,
    is_deepseek_model,
)
from sparky.trainer import _validate_version_dir, split_per_model_temporal, trim_ring_buffer_balanced


def test_sub_provider_resolution_and_ambiguity_guard():
    assert is_deepseek_model("deepseek-chat")
    assert is_deepseek_model("DeepSeek-R1")
    assert not is_deepseek_model("gpt-4o")

    assert effective_sub_provider({"provider": "openrouter:host_a/fp8"}) == "openrouter:host_a/fp8"
    assert not is_ambiguous_provider("openrouter:host_a/fp8")

    # Non-creator hosting prefix resolves bare openrouter
    assert effective_sub_provider({"provider": "OpenRouter", "upstream_model": "host_b/deepseek-v3"}) == "openrouter:host_b"
    assert not is_ambiguous_provider("openrouter:host_b")

    # Creator org (`deepseek/deepseek-chat`) must NOT bypass ambiguity guard!
    assert effective_sub_provider({"provider": "openrouter", "upstream_model": "deepseek/deepseek-chat"}) == "openrouter"
    assert is_ambiguous_provider("openrouter")
    assert is_ambiguous_provider("openrouter:")
    assert is_ambiguous_provider("")
    assert is_ambiguous_provider("  unknown ")


def test_build_deepseek_prompt_and_clipping():
    msg = {
        "model_resolved": "deepseek-reasoner",
        "provider": "openrouter",
        "upstream_model": "host_a/deepseek-r1",
        "request_json": {
            "model": "deepseek-reasoner",
            "temperature": 0.2,
            "thinking": {"type": "enabled"},
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "A" * 1500},
            ],
        },
    }
    p = build_deepseek_prompt(msg)
    assert "TARGET_MODEL: deepseek-reasoner" in p
    assert "PROVIDER: openrouter:host_a" in p
    assert "HAS_TOOLS: 1" in p
    assert "TOOL_CHOICE: auto" in p
    assert "THINK: enabled" in p
    assert "TOOLS: get_weather" in p
    assert "..[snip].." in p
    assert p.endswith("<ASSISTANT>\n")

    # `tool_choice: "none"` disables has_tools even when tools array is present
    assert infer_has_tools({"request_json": {"tools": [{"name": "x"}], "tool_choice": "none"}}) == 0
    assert infer_has_tools({"request_json": {"tools": [{"name": "x"}]}}) == 1
    assert infer_thinking_mode({"model": "deepseek-r1"}, {}) == "enabled"
    assert infer_thinking_mode({"model": "deepseek-chat"}, {"reasoning_effort": "high"}) == "enabled"
    assert infer_thinking_mode({"model": "deepseek-chat", "thinking_mode": "disabled"}, {"reasoning_effort": "high"}) == "disabled"

    meta = extract_request_meta({"request_json": {"temperature": 0.05, "tool_choice": "required", "messages": [{"role": "user", "content": "hi"}]}})
    assert meta["temp_le_01"] == 1 and meta["force_tool"] == 1 and meta["last_role"] == 1 and meta["n_msgs"] == 1


def test_classify_deepseek_outcome():
    assert classify_deepseek_outcome({"had_reasoning": True, "first_reasoning_prefix": "Let me think"}) == (
        "reasoning",
        "Let me think",
    )
    assert classify_deepseek_outcome({"had_reasoning": False, "first_event": "text", "first_text_prefix": "<think>\nFirst"}) == (
        "reasoning",
        "<think>\nFirst",
    )
    assert classify_deepseek_outcome({"had_reasoning": False, "first_event": "tool_call"}) == ("tool", "")
    assert classify_deepseek_outcome({"had_reasoning": False, "first_event": "text", "first_text_prefix": '{"ok":'}) == (
        "struct",
        '{"ok":',
    )
    assert classify_deepseek_outcome({"had_reasoning": False, "first_event": "text", "first_text_prefix": "Sure!"}) == (
        "prose",
        "Sure!",
    )


def test_per_bucket_platt_calibrator_isolates_noisy_provider():
    rng = np.random.default_rng(123)
    items = []
    e_rt, d_rt = [], []
    e_p1, d_p1, e_mg, d_mg = [], [], [], []
    e_m, d_m = [], []

    # Clean sub-provider bucket: high precision
    for i in range(60):
        is_content = i < 40
        items.append(
            {
                "model": "deepseek-chat",
                "provider": "openrouter:host_a",
                "thinking_mode": "disabled",
                "has_tools": 0 if is_content else 1,
                "route_y": 0 if is_content else 2,
                "cat": "struct" if is_content else "tool",
            }
        )
        rt = np.array([5.0, -3.0, -4.0] if is_content else [-4.0, -3.0, 5.0], dtype=np.float32) + rng.normal(0, 0.2, 3)
        e_rt.append(rt); d_rt.append(rt)
        p1 = 0.99 if is_content else 0.25
        e_p1.append(p1); d_p1.append(p1)
        e_mg.append(8.0 if is_content else 0.5); d_mg.append(8.0 if is_content else 0.5)
        e_m.append(is_content); d_m.append(is_content)

    # Noisy bare aggregator bucket: MUST be rejected regardless of scores
    for i in range(30):
        items.append(
            {
                "model": "deepseek-chat",
                "provider": "openrouter",
                "thinking_mode": "disabled",
                "has_tools": 0,
                "route_y": 0 if i % 2 == 0 else 1,
                "cat": "struct" if i % 2 == 0 else "reasoning",
            }
        )
        rt = np.array([5.0, -3.0, -4.0], dtype=np.float32)
        e_rt.append(rt); d_rt.append(rt)
        e_p1.append(0.99); d_p1.append(0.99)
        e_mg.append(8.0); d_mg.append(8.0)
        e_m.append(i % 2 == 0); d_m.append(i % 2 == 0)

    feat = {
        "e_rt": np.asarray(e_rt, dtype=np.float32),
        "d_rt": np.asarray(d_rt, dtype=np.float32),
        "e_p1": np.asarray(e_p1, dtype=np.float32),
        "d_p1": np.asarray(d_p1, dtype=np.float32),
        "e_mg": np.asarray(e_mg, dtype=np.float32),
        "d_mg": np.asarray(d_mg, dtype=np.float32),
        "e_m": np.asarray(e_m, dtype=np.bool_),
        "d_m": np.asarray(d_m, dtype=np.bool_),
    }
    cal = ProviderPlattCalibrator.fit(items, feat, target_acc=0.99, min_model_rows=10)
    assert cal.serving_threshold("content_final", "deepseek-chat", "openrouter:host_a", "disabled") <= 1.0
    assert cal.serving_threshold("content_final", "deepseek-chat", "openrouter", "disabled") == 1.01
    edge_d = cal.to_edge_calibrator_dict()
    assert edge_d["content_final"] is not None and len(edge_d["content_final"]["coef"]) == 13
    assert "tau_reason_early" in next(iter(edge_d["buckets"].values()))
    assert "deepseek-chat|openrouter:host_a|disabled" in edge_d["buckets"]

    # Abstain threshold fallback must fail safe (1.01), never 0.995
    tau_fail, _ = _select_abstain_threshold_oof(
        np.zeros(20, dtype=np.float32),
        np.ones(20, dtype=np.bool_),
        np.ones(20, dtype=np.bool_),
    )
    assert tau_fail == 1.01


def test_per_model_strict_temporal_split_and_ring_balance(tmp_path: Path):
    rows = []
    # Older timestamps for deepseek-reasoner, recent burst on deepseek-chat:
    # water-filling balance must keep BOTH models!
    for i in range(40):
        rows.append({"model": "deepseek-reasoner", "ts_unix_ms": 1000 + i})
    for i in range(200):
        rows.append({"model": "deepseek-chat", "ts_unix_ms": 5000 + i})
    trimmed = trim_ring_buffer_balanced(rows, max_rows=80, max_per_model=200)
    assert len(trimmed) == 80
    assert sum(1 for r in trimmed if r["model"] == "deepseek-reasoner") == 40
    assert sum(1 for r in trimmed if r["model"] == "deepseek-chat") == 40

    tr, cal, val = split_per_model_temporal(trimmed)
    for m in ("deepseek-chat", "deepseek-reasoner"):
        tr_ts = [x["ts_unix_ms"] for x in tr if x["model"] == m]
        cal_ts = [x["ts_unix_ms"] for x in cal if x["model"] == m]
        val_ts = [x["ts_unix_ms"] for x in val if x["model"] == m]
        assert max(tr_ts) < min(cal_ts) and max(cal_ts) < min(val_ts)

    # Path traversal blocked on active_version.txt
    with pytest.raises(ValueError):
        _validate_version_dir(tmp_path, "../../etc")
    with pytest.raises(ValueError):
        _validate_version_dir(tmp_path, "/tmp/evil")


def test_spky_export_roundtrip_with_real_calibrator(tmp_path: Path):
    D, F, L, H, KV, V, R, S = 32, 64, 2, 4, 2, 128, 4, 64
    rng = np.random.default_rng(0)
    w = {
        "tok_embed": rng.standard_normal((V, D)).astype(np.float32) * 0.02,
        "final_norm": np.ones(D, dtype=np.float32),
        "lm_head": rng.standard_normal((V, D)).astype(np.float32) * 0.02,
        "early_rt_ln_w": np.ones(D, dtype=np.float32),
        "early_rt_ln_b": np.zeros(D, dtype=np.float32),
        "early_rt_w1": rng.standard_normal((32, D)).astype(np.float32) * 0.02,
        "early_rt_b1": np.zeros(32, dtype=np.float32),
        "early_rt_w2": rng.standard_normal((3, 32)).astype(np.float32) * 0.02,
        "early_rt_b2": np.zeros(3, dtype=np.float32),
        "deep_rt_ln_w": np.ones(D, dtype=np.float32),
        "deep_rt_ln_b": np.zeros(D, dtype=np.float32),
        "deep_rt_w1": rng.standard_normal((32, D)).astype(np.float32) * 0.02,
        "deep_rt_b1": np.zeros(32, dtype=np.float32),
        "deep_rt_w2": rng.standard_normal((3, 32)).astype(np.float32) * 0.02,
        "deep_rt_b2": np.zeros(3, dtype=np.float32),
    }
    hd = D // H
    for l in range(L):
        w[f"l{l}.attn_norm"] = np.ones(D, dtype=np.float32)
        w[f"l{l}.wq"] = rng.standard_normal((D, D)).astype(np.float32) * 0.02
        w[f"l{l}.wk"] = rng.standard_normal((KV * hd, D)).astype(np.float32) * 0.02
        w[f"l{l}.wv"] = rng.standard_normal((KV * hd, D)).astype(np.float32) * 0.02
        w[f"l{l}.wo"] = rng.standard_normal((D, D)).astype(np.float32) * 0.02
        w[f"l{l}.ffn_norm"] = np.ones(D, dtype=np.float32)
        w[f"l{l}.w_gate"] = rng.standard_normal((F, D)).astype(np.float32) * 0.02
        w[f"l{l}.w_up"] = rng.standard_normal((F, D)).astype(np.float32) * 0.02
        w[f"l{l}.w_down"] = rng.standard_normal((D, F)).astype(np.float32) * 0.02

    # Fit a real ProviderPlattCalibrator and pass it directly to write_spky_bundle
    items = [
        {"model": "deepseek-chat", "provider": "deepseek", "thinking_mode": "disabled",
         "has_tools": 0 if i < 25 else 1, "route_y": 0 if i < 25 else 2}
        for i in range(40)
    ]
    rt_arr = np.array([[5.0, -2.0, -3.0] if i < 25 else [-3.0, -2.0, 5.0] for i in range(40)], dtype=np.float32)
    feat = {
        "e_rt": rt_arr, "d_rt": rt_arr,
        "e_p1": np.array([0.99 if i < 25 else 0.2 for i in range(40)], dtype=np.float32),
        "d_p1": np.array([0.99 if i < 25 else 0.2 for i in range(40)], dtype=np.float32),
        "e_mg": np.array([7.0 if i < 25 else 0.4 for i in range(40)], dtype=np.float32),
        "d_mg": np.array([7.0 if i < 25 else 0.4 for i in range(40)], dtype=np.float32),
        "e_m": np.array([i < 25 for i in range(40)], dtype=np.bool_),
        "d_m": np.array([i < 25 for i in range(40)], dtype=np.bool_),
    }
    cal = ProviderPlattCalibrator.fit(items, feat, target_acc=0.99, min_model_rows=10)

    out = tmp_path / "tiny.spky"
    write_spky_bundle(
        out,
        d_model=D, d_ff=F, n_layers=L, early_layer=0, n_heads=H, n_kv_heads=KV,
        vocab_size=V, lora_rank=R, max_seq_len=S, weights=w,
        calibrator_state=cal, quant_mode=1, rope_theta=1000000.0,
    )
    assert out.stat().st_size > HEADER_SIZE
    hdr = read_spky_header(out)
    assert hdr["version"] == 2
    assert hdr["d_model"] == D and hdr["quant_mode"] == 1 and hdr["flags"] == 2
    assert hdr["router_hidden"] == 32 and hdr["rope_theta"] == pytest.approx(1000000.0)
    assert hdr["rms_norm_eps"] == pytest.approx(1e-6)

    # NaN weights must be rejected on export
    w_bad = dict(w)
    w_bad["final_norm"] = np.array([np.nan] + [1.0] * (D - 1), dtype=np.float32)
    with pytest.raises(ValueError):
        write_spky_bundle(
            tmp_path / "bad.spky",
            d_model=D, d_ff=F, n_layers=L, early_layer=0, n_heads=H, n_kv_heads=KV,
            vocab_size=V, lora_rank=R, max_seq_len=S, weights=w_bad, quant_mode=0,
        )
