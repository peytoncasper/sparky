"""
Trainer for a dense Llama or Qwen model.

Hard-negative weights are 5x for a channel flip, 3x for a confident wrong token, and 1x otherwise.
Each model is split in time into train, calibration, and a blind validation set.
A passing update is written as a new version and as `model.spky`.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import gc
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .calibrator import ProviderPlattCalibrator
from .prompt import (
    build_deepseek_prompt,
    classify_deepseek_outcome,
    effective_sub_provider,
    extract_request_meta,
    infer_has_tools,
    infer_thinking_mode,
    is_deepseek_model,
    resolve_model_name,
)

VERSION_RE = re.compile(r"^v[0-9]+$")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_version_dir(prod_dir: Path, ver: str) -> Path:
    if not VERSION_RE.fullmatch(ver):
        raise ValueError(f"Unsafe version identifier in active_version.txt: {ver!r}")
    versions_root = (prod_dir / "versions").resolve()
    target = (versions_root / ver).resolve()
    if not target.is_relative_to(versions_root):
        raise ValueError(f"Path traversal blocked for version: {ver!r}")
    return target


def trim_ring_buffer_balanced(
    rows: List[Dict[str, Any]],
    max_rows: int = 16000,
    max_per_model: int = 3000,
) -> List[Dict[str, Any]]:
    """Keep up to `max_per_model` newest rows per model, and when total exceeds `max_rows`,
    allocate `max_rows` round-robin across models so a burst on one model never evicts others."""
    by_m: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_m[str(r.get("model") or "deepseek-chat")].append(r)

    per_model: Dict[str, List[Dict[str, Any]]] = {}
    for m, mrows in by_m.items():
        mrows.sort(key=lambda x: int(x.get("ts_unix_ms") or 0))
        if len(mrows) > max_per_model:
            mrows = mrows[-max_per_model:]
        per_model[m] = mrows

    total = sum(len(v) for v in per_model.values())
    if total <= max_rows:
        kept = [r for v in per_model.values() for r in v]
    else:
        # Equal water-filling quota across models (keeping newest rows of each model)
        quotas = {m: 0 for m in per_model}
        rem = max_rows
        active = list(per_model.keys())
        while rem > 0 and active:
            share = max(1, rem // len(active))
            next_active = []
            for m in active:
                if rem <= 0:
                    break
                cap_left = len(per_model[m]) - quotas[m]
                take = min(share, cap_left, rem)
                quotas[m] += take
                rem -= take
                if quotas[m] < len(per_model[m]):
                    next_active.append(m)
            active = next_active
        kept = [r for m, v in per_model.items() if quotas[m] > 0 for r in v[-quotas[m]:]]

    kept.sort(key=lambda x: int(x.get("ts_unix_ms") or 0))
    return kept


def split_per_model_temporal(
    items: List[Dict[str, Any]],
    train_frac: float = 0.72,
    cal_frac: float = 0.18,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Strict per-model temporal split: Train_m < Cal_m < Val_m for every model m."""
    by_m: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_m[str(it.get("model") or "deepseek-chat")].append(it)

    train_pool, cal_items, val_items = [], [], []
    for _m, mits in by_m.items():
        mits.sort(key=lambda x: int(x.get("ts_unix_ms") or 0))
        nm = len(mits)
        if nm < 10:
            train_pool.extend(mits)
            continue
        i_tr = max(1, int(nm * train_frac))
        i_cal = max(i_tr + 1, int(nm * (train_frac + cal_frac)))
        if i_cal >= nm:
            i_cal = nm - 1
        train_pool.extend(mits[:i_tr])
        cal_items.extend(mits[i_tr:i_cal])
        val_items.extend(mits[i_cal:])

    train_pool.sort(key=lambda x: int(x.get("ts_unix_ms") or 0))
    cal_items.sort(key=lambda x: int(x.get("ts_unix_ms") or 0))
    val_items.sort(key=lambda x: int(x.get("ts_unix_ms") or 0))
    return train_pool, cal_items, val_items


def ingest_ndjson_observations(
    path: Path,
    *,
    deepseek_only: bool = True,
    max_rows: int = 16000,
    max_per_model: int = 3000,
) -> List[Dict[str, Any]]:
    """Convert raw OpenAI/DeepSeek observation NDJSON into canonical training rows."""
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            model = resolve_model_name(msg)
            if deepseek_only and not is_deepseek_model(model):
                continue
            rid = str(msg.get("request_id") or "")
            if rid and rid in seen_ids:
                continue
            cat, target_prefix = classify_deepseek_outcome(msg)
            if cat in ("other", "reasoning_nopref"):
                continue
            prompt = build_deepseek_prompt(msg)
            if not prompt:
                continue
            if rid:
                seen_ids.add(rid)
            meta = extract_request_meta(msg)
            rows.append(
                {
                    "ts_unix_ms": int(msg.get("ts_unix_ms") or 0),
                    "request_id": rid,
                    "model": model,
                    "provider": effective_sub_provider(msg),
                    "upstream_model": str(msg.get("upstream_model") or ""),
                    "thinking_mode": infer_thinking_mode(msg),
                    "has_tools": infer_has_tools(msg),
                    "n_msgs": meta["n_msgs"],
                    "last_role": meta["last_role"],
                    "has_json_schema": meta["has_json_schema"],
                    "temp_le_01": meta["temp_le_01"],
                    "force_tool": meta["force_tool"],
                    "reasoning_effort": meta["reasoning_effort"],
                    "cat": cat,
                    "target_prefix": target_prefix,
                    "prompt": prompt,
                }
            )
    return trim_ring_buffer_balanced(rows, max_rows=max_rows, max_per_model=max_per_model)


def run_torch_continual_update(
    prod_dir: Path,
    ring_rows: List[Dict[str, Any]],
    *,
    target_acc: float = 0.995,
    max_train: int = 4000,
    two_stage_bootstrap: bool = False,
    device: str = "cuda",
) -> Optional[str]:
    """Run one hard-negative LoRA update, check the blind validation set, and promote on success."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .export_spky import export_pytorch_to_spky
    from .model import (
        DTYPE,
        TwoTap3ChHeads,
        early_layer_index,
        encode_training_item,
        evaluate_policy_on_features,
        extract_features_batched,
        get_base_lm,
    )

    active_p = prod_dir / "active_version.txt"
    if not active_p.exists():
        raise FileNotFoundError(f"Missing active_version.txt in {prod_dir}")
    active_ver = active_p.read_text(encoding="utf-8").strip()
    active_dir = _validate_version_dir(prod_dir, active_ver)

    tokenizer = AutoTokenizer.from_pretrained(active_dir / "merged_lm", local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    encoded = [it for r in ring_rows if (it := encode_training_item(r, tokenizer)) is not None]
    train_pool, cal_items, val_items = split_per_model_temporal(encoded)
    if len(train_pool) < 100 or len(cal_items) < 40 or len(val_items) < 20:
        return None

    train_items = trim_ring_buffer_balanced(train_pool, max_rows=max_train, max_per_model=max_train)
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    dtype = DTYPE if use_amp else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        active_dir / "merged_lm",
        torch_dtype=dtype,
        device_map=device if use_amp else None,
        use_safetensors=True,
        local_files_only=True,
    )
    if not use_amp:
        base_model.to(device)
    heads = TwoTap3ChHeads(base_model.config.hidden_size).to(device)
    heads.load_state_dict(torch.load(active_dir / "twotap_3ch_heads.pt", map_location=device, weights_only=True)["heads"])
    active_cal = ProviderPlattCalibrator.load(active_dir / "calibrator.json")
    early_idx = early_layer_index(int(base_model.config.num_hidden_layers))

    def _run_epoch(peft_m, indices, weights_map, lr_start, lr_end, seed=42):
        peft_m.train()
        heads.train()
        base = get_base_lm(peft_m)
        captured: Dict[str, torch.Tensor] = {}
        h_handle = base.model.layers[early_idx].register_forward_hook(
            lambda m, i, o: captured.__setitem__("h_early", o[0] if isinstance(o, tuple) else o)
        )
        params = [p for p in peft_m.parameters() if p.requires_grad] + list(heads.parameters())
        opt = torch.optim.AdamW(params, lr=lr_start, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        ordered = [i for _, i in sorted((train_items[i]["seq_len"] + int(rng.integers(-24, 25)), i) for i in indices)]
        batches = [ordered[k:k + 12] for k in range(0, len(ordered), 12)]
        rng.shuffle(batches)
        opt.zero_grad(set_to_none=True)
        grad_accum = 3
        try:
            for step, b_idx in enumerate(batches, 1):
                B = len(b_idx)
                seqs = [train_items[i]["input_ids"] + train_items[i]["gt_toks"] for i in b_idx]
                ml = max(len(s) for s in seqs)
                inp = torch.full((B, ml), pad_id, dtype=torch.long)
                mask = torch.zeros((B, ml), dtype=torch.long)
                for b, s in enumerate(seqs):
                    inp[b, :len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[b, :len(s)] = 1
                inp, mask = inp.to(device), mask.to(device)
                p_pos = torch.tensor([len(train_items[i]["input_ids"]) - 1 for i in b_idx], dtype=torch.long, device=device)
                r_idx = torch.arange(B, device=device)
                ry = torch.tensor([train_items[i]["route_y"] for i in b_idx], dtype=torch.long, device=device)
                wv = torch.tensor([float(weights_map.get(i, 1.0)) for i in b_idx], dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                    h_final = base.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
                    h_early = captured["h_early"]
                h_early_p, h_final_p = h_early[r_idx, p_pos, :].float(), h_final[r_idx, p_pos, :].float()
                rt_e = (F.cross_entropy(heads.early_router(h_early_p), ry, reduction="none") * wv).mean()
                rt_d = (F.cross_entropy(heads.deep_router(h_final_p), ry, reduction="none") * wv).mean()
                emit_b = [b for b, oi in enumerate(b_idx) if train_items[oi]["gt_toks"]]
                if emit_b:
                    et = torch.tensor(emit_b, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                        el = base.lm_head(base.model.norm(heads.early_lm_hidden(h_early_p[et]).to(dtype)))
                    t0 = torch.tensor([train_items[b_idx[b]]["gt_toks"][0] for b in emit_b], dtype=torch.long, device=device)
                    lm_e = (F.cross_entropy(el.float(), t0, label_smoothing=0.03, reduction="none") * wv[et]).mean()
                else:
                    lm_e = torch.tensor(0.0, device=device)
                lm_h, lm_y, lm_w, lm_pos_w = [], [], [], []
                for b, oi in enumerate(b_idx):
                    pl = len(train_items[oi]["input_ids"])
                    wb = float(wv[b].item())
                    for k, tk in enumerate(train_items[oi]["gt_toks"]):
                        pos_w = 2.5 if k == 0 else 1.0
                        lm_h.append(h_final[b, pl - 1 + k, :])
                        lm_y.append(tk)
                        lm_w.append(wb * pos_w)
                        lm_pos_w.append(pos_w)
                if lm_h:
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                        dl = base.lm_head(torch.stack(lm_h, dim=0))
                    wt = torch.tensor(lm_w, dtype=torch.float32, device=device)
                    pw = torch.tensor(lm_pos_w, dtype=torch.float32, device=device)
                    yt = torch.tensor(lm_y, dtype=torch.long, device=device)
                    # Divide by the position weights. The 5x / 3x / 1x sample weights stay in the loss.
                    lm_d = (F.cross_entropy(dl.float(), yt, label_smoothing=0.03, reduction="none") * wt).sum() / pw.sum()
                else:
                    lm_d = torch.tensor(0.0, device=device)

                # Exact divisor for final partial accumulation window
                rem_in_win = len(batches) - ((step - 1) // grad_accum) * grad_accum
                denom = float(min(grad_accum, rem_in_win))
                ((0.65 * (rt_e + 0.8 * lm_e) + (1.2 * rt_d + lm_d)) / denom).backward()
                if step % grad_accum == 0 or step == len(batches):
                    cur_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * step / max(1, len(batches))))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
        finally:
            h_handle.remove()
            del opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    active_val_m = evaluate_policy_on_features(
        active_cal, val_items, extract_features_batched(base_model, heads, val_items, tokenizer, pad_id, device=device)
    )

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    peft_model = get_peft_model(
        base_model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
    )

    if two_stage_bootstrap:
        _run_epoch(peft_model, list(range(len(train_items))), {}, lr_start=1.8e-4, lr_end=3.0e-5, seed=42)

    tr_f = extract_features_batched(peft_model, heads, train_items, tokenizer, pad_id, device=device)
    e_rt_p = F.softmax(torch.tensor(tr_f["e_rt"]), dim=-1).numpy()
    d_rt_p = F.softmax(torch.tensor(tr_f["d_rt"]), dim=-1).numpy()
    wmap, hard_idx = {}, []
    for i, it in enumerate(train_items):
        y = it["route_y"]
        # Mine BOTH Tap-1 and Tap-2 false-emit / cross-channel hard negatives
        if (
            (y == 2 and (d_rt_p[i, 0] >= 0.15 or d_rt_p[i, 1] >= 0.15 or e_rt_p[i, 0] >= 0.15))
            or (y == 1 and (d_rt_p[i, 0] >= 0.15 or e_rt_p[i, 0] >= 0.15))
            or (y == 0 and (d_rt_p[i, 1] >= 0.15 or e_rt_p[i, 1] >= 0.15))
        ):
            wmap[i] = 5.0
            hard_idx.append(i)
        elif y in (0, 1) and ((not tr_f["d_m"][i] and tr_f["d_p1"][i] >= 0.35) or (not tr_f["e_m"][i] and tr_f["e_p1"][i] >= 0.45)):
            wmap[i] = 3.0
            hard_idx.append(i)
    p_idx = (
        sorted(set(hard_idx) | set(int(x) for x in np.random.default_rng(77).choice(len(train_items), size=min(1200, len(train_items)), replace=False)))
        if two_stage_bootstrap
        else list(range(len(train_items)))
    )
    _run_epoch(peft_model, p_idx, wmap, lr_start=5.0e-5, lr_end=1.0e-5, seed=99)

    merged = peft_model.merge_and_unload()
    merged.gradient_checkpointing_disable()
    cand_cal = ProviderPlattCalibrator.fit(
        cal_items,
        extract_features_batched(merged, heads, cal_items, tokenizer, pad_id, device=device),
        target_acc=target_acc,
        min_model_rows=15,
        prior_items=train_items,
    )
    cand_val_m = evaluate_policy_on_features(
        cand_cal, val_items, extract_features_batched(merged, heads, val_items, tokenizer, pad_id, device=device)
    )

    cand_fps = cand_val_m["tool_fps"] + cand_val_m["cross_fps"]
    act_fps = active_val_m["tool_fps"] + active_val_m["cross_fps"]
    min_acc_bar = max(0.990, float(active_val_m["acc"]) - 0.001) if active_val_m["emits"] >= 20 else 0.990
    gate_pass = (
        cand_val_m["emits"] >= 20
        and cand_val_m["acc"] >= min_acc_bar
        and cand_fps <= max(act_fps, int(0.005 * cand_val_m["emits"]))
        and (active_val_m["emits"] == 0 or cand_val_m["emits"] >= int(0.80 * active_val_m["emits"]))
    )
    if not gate_pass:
        return None

    vroot = prod_dir / "versions"
    max_n = max((int(p.name[1:]) for p in vroot.iterdir() if p.is_dir() and VERSION_RE.fullmatch(p.name)), default=0)
    new_ver = f"v{max_n + 1}"
    tmp_dir = vroot / f".tmp_{new_ver}_{os.getpid()}"
    final_dir = vroot / new_ver
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(tmp_dir / "merged_lm")
    tokenizer.save_pretrained(tmp_dir / "merged_lm")
    torch.save({"heads": heads.state_dict()}, tmp_dir / "twotap_3ch_heads.pt")
    cand_cal.save(tmp_dir / "calibrator.json")
    export_pytorch_to_spky(
        merged,
        heads,
        tmp_dir / "model.spky",
        early_layer=early_idx,
        max_seq_len=512,
        lora_rank=8,
        calibrator_state=cand_cal,
        quant_mode=0,
    )
    tmp_dir.replace(final_dir)

    fd, tmp_v_name = tempfile.mkstemp(dir=str(prod_dir), prefix=".active_version.", suffix=".tmp")
    tmp_v = Path(tmp_v_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{new_ver}\n")
            f.flush()
            os.fsync(f.fileno())
        tmp_v.replace(active_p)
    except Exception:
        tmp_v.unlink(missing_ok=True)
        raise
    return new_ver


def main() -> None:
    ap = argparse.ArgumentParser(description="Sparky continual trainer")
    ap.add_argument("--data", required=True, help="Path to NDJSON/JSONL DeepSeek observation log")
    ap.add_argument("--prod-dir", required=True, help="Production checkpoint dir containing active_version.txt & versions/")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--target-acc", type=float, default=0.995)
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--two-stage-bootstrap", action="store_true")
    ap.add_argument("--all-models", action="store_true", help="Include non-DeepSeek records from the NDJSON stream")
    args = ap.parse_args()

    rows = ingest_ndjson_observations(Path(args.data), deepseek_only=not args.all_models)
    ver = run_torch_continual_update(
        Path(args.prod_dir),
        rows,
        target_acc=args.target_acc,
        max_train=args.max_train,
        two_stage_bootstrap=args.two_stage_bootstrap,
        device=args.device,
    )
    print(json.dumps({"ok": ver is not None, "promoted_version": ver, "ingested_rows": len(rows)}))


if __name__ == "__main__":
    main()
