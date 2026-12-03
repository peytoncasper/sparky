"""
Early and final draft for a dense Llama or Qwen model.

The early layer is index 9 when the model has at least 10 layers, and the last layer on a shorter model. The final score uses the last layer.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None

from .calibrator import ProviderPlattCalibrator
from .prompt import (
    CAT_TO_ROUTE,
    build_deepseek_prompt,
    effective_sub_provider,
    extract_request_meta,
    infer_has_tools,
    infer_thinking_mode,
    is_ambiguous_provider,
    request_has_image,
    resolve_model_name,
)

DTYPE = torch.bfloat16
# Stop after this many layers (0-based index 9 is the 10th layer). Shorter models stop at the last layer.
EARLY_LAYER_IDX = 9
MAX_PROMPT_LEN = 512
MAX_GEN_TOKS = 4


def early_layer_index(n_layers: int) -> int:
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    if n_layers <= EARLY_LAYER_IDX + 1:
        return max(0, (n_layers // 2) - 1)
    return EARLY_LAYER_IDX


def tokenize_prompt(prompt: str, tokenizer, max_len: int = MAX_PROMPT_LEN) -> Tuple[List[int], bool]:
    """Keep the first half of the tokens and the last half. The C engine and the worker use this split."""
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    truncated = False
    if len(ids) > max_len:
        head = max_len // 2
        tail = max_len - head
        ids = ids[:head] + ids[-tail:]
        truncated = True
    return ids, truncated


def encode_training_item(r: Dict[str, Any], tokenizer, max_len: int = MAX_PROMPT_LEN) -> Optional[Dict[str, Any]]:
    prompt = r.get("prompt") or ""
    if not prompt:
        return None
    ids, _ = tokenize_prompt(prompt, tokenizer, max_len=max_len)
    if not ids:
        return None
    cat = str(r.get("cat") or "")
    if cat == "reason":
        cat = "reasoning"
    if cat not in CAT_TO_ROUTE:
        return None
    route_y = CAT_TO_ROUTE[cat]
    gt_prefix = r.get("target_prefix") if "target_prefix" in r else (r.get("first_text_prefix") or "")
    gt_toks = (
        tokenizer.encode(gt_prefix, add_special_tokens=False)[:MAX_GEN_TOKS]
        if route_y in (0, 1) and gt_prefix
        else []
    )
    return {
        "ts_unix_ms": int(r.get("ts_unix_ms") or 0),
        "request_id": str(r.get("request_id") or ""),
        "model": resolve_model_name(r),
        "provider": effective_sub_provider(r),
        "thinking_mode": infer_thinking_mode(r),
        "cat": cat,
        "has_tools": infer_has_tools(r),
        "route_y": route_y,
        "gt_prefix": gt_prefix,
        "input_ids": ids,
        "gt_toks": gt_toks,
        "seq_len": len(ids) + len(gt_toks),
    }


class TwoTap3ChHeads(nn.Module):
    """Early-tap and final-tap routers, plus the early residual projection."""

    def __init__(self, d_model: int):
        super().__init__()
        self.early_router = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Linear(256, 3),
        )
        self.early_lm_norm = nn.LayerNorm(d_model)
        self.early_lm_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.early_lm_proj.weight)

        self.deep_router = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Linear(256, 3),
        )

    def early_lm_hidden(self, h10: torch.Tensor) -> torch.Tensor:
        return h10 + self.early_lm_proj(self.early_lm_norm(h10))


def get_base_lm(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


@torch.no_grad()
def extract_features_batched(
    model,
    heads: TwoTap3ChHeads,
    items: List[Dict[str, Any]],
    tokenizer,
    pad_id: int,
    device: str = "cuda",
    batch_size: int = 16,
) -> Dict[str, Any]:
    model.eval()
    heads.eval()
    base = get_base_lm(model)
    lm_head = base.lm_head
    final_norm = base.model.norm
    early_idx = early_layer_index(len(base.model.layers))
    captured: Dict[str, torch.Tensor] = {}
    h_handle = base.model.layers[early_idx].register_forward_hook(
        lambda m, i, o: captured.__setitem__("h10", o[0] if isinstance(o, tuple) else o)
    )
    N = len(items)
    e_rt = np.zeros((N, 3), dtype=np.float32)
    d_rt = np.zeros((N, 3), dtype=np.float32)
    e_p1 = np.zeros(N, dtype=np.float32)
    d_p1 = np.zeros(N, dtype=np.float32)
    e_mg = np.zeros(N, dtype=np.float32)
    d_mg = np.zeros(N, dtype=np.float32)
    e_m = np.zeros(N, dtype=np.bool_)
    d_m = np.zeros(N, dtype=np.bool_)
    e_str = [""] * N
    d_str = [""] * N

    ordered = sorted(range(N), key=lambda i: len(items[i]["input_ids"]))
    batches = [ordered[k:k + batch_size] for k in range(0, N, batch_size)]
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    try:
        for b_idx in batches:
            B = len(b_idx)
            seqs = [items[i]["input_ids"] for i in b_idx]
            max_l = max(len(s) for s in seqs)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((B, max_l), dtype=torch.long)
            p_pos = []
            for b, s in enumerate(seqs):
                inp[b, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[b, :len(s)] = 1
                p_pos.append(len(s) - 1)
            inp = inp.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=device)
            r_idx = torch.arange(B, device=device)

            with torch.amp.autocast("cuda", dtype=DTYPE, enabled=use_amp):
                h28 = base.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
                h10 = captured["h10"]
                h10_p = h10[r_idx, p_pos_t, :]
                h28_p = h28[r_idx, p_pos_t, :]
                er = heads.early_router(h10_p.float()).float()
                dr = heads.deep_router(h28_p.float()).float()
                h10_lm = heads.early_lm_hidden(h10_p.float()).to(h10_p.dtype)
                el = lm_head(final_norm(h10_lm)).float()
                dl = lm_head(h28_p).float()

            el_p = F.softmax(el, dim=-1)
            dl_p = F.softmax(dl, dim=-1)
            e_t2v, e_t2i = torch.topk(el, k=2, dim=-1)
            d_t2v, d_t2i = torch.topk(dl, k=2, dim=-1)
            e_p1v = el_p.gather(-1, e_t2i[:, :1]).squeeze(-1)
            d_p1v = dl_p.gather(-1, d_t2i[:, :1]).squeeze(-1)
            er_np = er.float().cpu().numpy()
            dr_np = dr.float().cpu().numpy()

            for b, oi in enumerate(b_idx):
                e_rt[oi] = er_np[b]
                d_rt[oi] = dr_np[b]
                e_p1[oi] = float(e_p1v[b].item())
                d_p1[oi] = float(d_p1v[b].item())
                e_mg[oi] = float((e_t2v[b, 0] - e_t2v[b, 1]).item())
                d_mg[oi] = float((d_t2v[b, 0] - d_t2v[b, 1]).item())
                es = tokenizer.decode([int(e_t2i[b, 0].item())], skip_special_tokens=True)
                ds = tokenizer.decode([int(d_t2i[b, 0].item())], skip_special_tokens=True)
                e_str[oi] = es
                d_str[oi] = ds
                it = items[oi]
                if it["route_y"] in (0, 1):
                    # Correct when the decoded token is a non-empty prefix of the logged text.
                    e_m[oi] = (len(es) > 0) and it["gt_prefix"].startswith(es)
                    d_m[oi] = (len(ds) > 0) and it["gt_prefix"].startswith(ds)
    finally:
        h_handle.remove()

    return {
        "e_rt": e_rt, "d_rt": d_rt,
        "e_p1": e_p1, "d_p1": d_p1,
        "e_mg": e_mg, "d_mg": d_mg,
        "e_m": e_m, "d_m": d_m,
        "e_str": e_str, "d_str": d_str,
    }


@dataclass
class DraftDecision:
    emitted: bool
    emit_channel: str
    exit_layer: int
    pred_str: str
    sent_tokens: int
    spliced_bytes: int
    draft_us: int
    abstained_reason: str
    score: float
    prompt_truncated: bool
    p_tool: float = 0.0
    p_reasoning: float = 0.0
    effective_tau: float = 1.01
    token_id: int = 0


class ShortCircuitTwoTapEngine:
    """Runs the early layers, then the remaining layers only when the early tap abstains."""

    def __init__(self, version_dir: Path, checkpoint_version: str, device: str = "cuda"):
        self.version_dir = version_dir
        self.checkpoint_version = checkpoint_version
        self.device = device
        self.use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.dtype = DTYPE if self.use_cuda else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(version_dir / "merged_lm", local_files_only=True)
        self.pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            version_dir / "merged_lm",
            torch_dtype=self.dtype,
            device_map=device if self.use_cuda else None,
            use_safetensors=True,
            local_files_only=True,
        )
        if not self.use_cuda:
            self.model.to(device)
        self.model.eval()
        self.heads = TwoTap3ChHeads(self.model.config.hidden_size).to(device)
        ckpt = torch.load(version_dir / "twotap_3ch_heads.pt", map_location=device, weights_only=True)
        self.heads.load_state_dict(ckpt["heads"])
        self.heads.eval()
        self.calibrator = ProviderPlattCalibrator.load(version_dir / "calibrator.json")

        self._body = self.model.model
        self._layers = self._body.layers
        self.n_layers = len(self._layers)
        self.early_layer = early_layer_index(self.n_layers)
        self._final_norm = self._body.norm
        self._lm_head = self.model.lm_head

    def _sync(self) -> None:
        if self.use_cuda:
            torch.cuda.synchronize()

    @torch.no_grad()
    def draft_one(
        self,
        msg: Dict[str, Any],
        tau_override: Optional[float] = None,
        block_prose_with_tools: bool = False,
    ) -> DraftDecision:
        if msg.get("has_image") or request_has_image(msg.get("request_json")):
            return DraftDecision(False, "none", 0, "", 0, 0, 0, "has_image", 0.0, False)

        req_dict = msg.get("request_json") if isinstance(msg.get("request_json"), dict) else None
        req_meta = extract_request_meta(msg, req_dict)
        if req_meta["force_tool"]:
            return DraftDecision(False, "none", 0, "", 0, 0, 0, "forced_tool_choice", 0.0, False, 1.0, 0.0, 1.01)

        model_name = resolve_model_name(msg, req_dict)
        if model_name not in self.calibrator.known_models:
            return DraftDecision(False, "none", 0, "", 0, 0, 0, "untrained_model", 0.0, False)

        provider = effective_sub_provider(msg)
        if is_ambiguous_provider(provider):
            return DraftDecision(False, "none", 0, "", 0, 0, 0, "ambiguous_provider", 0.0, False)

        prompt = build_deepseek_prompt(msg)
        if not prompt:
            return DraftDecision(False, "none", 0, "", 0, 0, 0, "empty_prompt", 0.0, False)

        ids_list, truncated = tokenize_prompt(prompt, self.tokenizer)
        has_tools = infer_has_tools(msg, req_dict)
        thinking_mode = infer_thinking_mode(msg, req_dict)

        ids = torch.tensor([ids_list], dtype=torch.long, device=self.device)
        seq_len = ids.shape[1]
        cache_pos = torch.arange(seq_len, device=self.device)
        position_ids = cache_pos.unsqueeze(0)

        self._sync()
        t0 = time.perf_counter()

        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=self.use_cuda):
            hidden = self._body.embed_tokens(ids)
            pos_emb = self._body.rotary_emb(hidden, position_ids)
            cm = (
                create_causal_mask(
                    config=self.model.config,
                    input_embeds=hidden,
                    attention_mask=None,
                    cache_position=cache_pos,
                    past_key_values=None,
                )
                if create_causal_mask is not None
                else None
            )
            early_exit = self.early_layer + 1
            final_exit = self.n_layers
            for l_idx in range(self.early_layer + 1):
                out = self._layers[l_idx](
                    hidden, attention_mask=cm, position_embeddings=pos_emb, position_ids=position_ids, cache_position=cache_pos
                )
                hidden = out[0] if isinstance(out, tuple) else out

            h10_last = hidden[:, -1, :]
            e_rt_t = self.heads.early_router(h10_last.float())[0]
            h10_lm = self.heads.early_lm_hidden(h10_last.float()).to(self.dtype)
            e_logits = self._lm_head(self._final_norm(h10_lm)).float()[0]
            e_probs = F.softmax(e_logits, dim=-1)
            e_t2v, e_t2i = torch.topk(e_logits, k=2)
            e_tok = int(e_t2i[0].item())
            e_p1 = float(e_probs[e_tok].item())
            e_mg = float((e_t2v[0] - e_t2v[1]).item())
            e_rt_np = e_rt_t.float().detach().cpu().numpy()

        x_e = self.calibrator.features_for_serving(
            e_rt_np, e_p1, e_mg, has_tools, provider, thinking_mode, model_name, req_meta
        )
        e_rt_probs = F.softmax(torch.tensor(e_rt_np, dtype=torch.float32), dim=-1).numpy()
        p_reas_e, p_tool_raw_e = float(e_rt_probs[1]), float(e_rt_probs[2])

        if has_tools == 1:
            tau_tool_e = self.calibrator.serving_threshold("tool_abstain_early", model_name, provider, thinking_mode)
            p_tool_e = self.calibrator.score_serving("tool_abstain_early", x_e)
            if p_tool_e >= tau_tool_e:
                self._sync()
                return DraftDecision(
                    False, "none", early_exit, "", 0, 0, int((time.perf_counter() - t0) * 1e6),
                    "early_tool_wait", p_tool_e, truncated, p_tool_e, p_reas_e, tau_tool_e,
                )
        else:
            p_c_e = self.calibrator.score_serving("content_early", x_e)
            p_r_e = self.calibrator.score_serving("reason_early", x_e)
            tau_c_e = self.calibrator.serving_threshold("content_early", model_name, provider, thinking_mode)
            tau_r_e = self.calibrator.serving_threshold("reason_early", model_name, provider, thinking_mode)
            if tau_override is not None:
                tau_c_e = max(tau_c_e, tau_override)
                tau_r_e = max(tau_r_e, tau_override)
            if p_c_e >= tau_c_e and p_c_e >= p_r_e:
                e_str = self.tokenizer.decode([e_tok], skip_special_tokens=True)
                self._sync()
                return DraftDecision(
                    True, "content", early_exit, e_str, 1, len(e_str.encode("utf-8")),
                    int((time.perf_counter() - t0) * 1e6), "none", p_c_e, truncated,
                    p_tool_raw_e, p_reas_e, tau_c_e, e_tok,
                )
            if p_r_e >= tau_r_e and p_r_e >= p_c_e:
                e_str = self.tokenizer.decode([e_tok], skip_special_tokens=True)
                self._sync()
                return DraftDecision(
                    True, "reasoning", early_exit, e_str, 1, len(e_str.encode("utf-8")),
                    int((time.perf_counter() - t0) * 1e6), "none", p_r_e, truncated,
                    p_tool_raw_e, p_reas_e, tau_r_e, e_tok,
                )

        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=self.use_cuda):
            for l_idx in range(self.early_layer + 1, len(self._layers)):
                out = self._layers[l_idx](
                    hidden, attention_mask=cm, position_embeddings=pos_emb, position_ids=position_ids, cache_position=cache_pos
                )
                hidden = out[0] if isinstance(out, tuple) else out
            h28_last = self._final_norm(hidden[:, -1, :])
            d_rt_t = self.heads.deep_router(h28_last.float())[0]
            d_logits = self._lm_head(h28_last).float()[0]
            d_probs = F.softmax(d_logits, dim=-1)
            d_t2v, d_t2i = torch.topk(d_logits, k=2)
            d_tok = int(d_t2i[0].item())
            d_p1 = float(d_probs[d_tok].item())
            d_mg = float((d_t2v[0] - d_t2v[1]).item())
            d_rt_np = d_rt_t.float().detach().cpu().numpy()

        self._sync()
        draft_us = int((time.perf_counter() - t0) * 1e6)

        x_d = self.calibrator.features_for_serving(
            d_rt_np, d_p1, d_mg, has_tools, provider, thinking_mode, model_name, req_meta
        )
        d_rt_probs = F.softmax(torch.tensor(d_rt_np, dtype=torch.float32), dim=-1).numpy()
        p_reas_d, p_tool_d = float(d_rt_probs[1]), float(d_rt_probs[2])
        p_c_d = self.calibrator.score_serving("content_final", x_d)
        p_r_d = self.calibrator.score_serving("reason_final", x_d)
        tau_c_d = self.calibrator.serving_threshold("content_final", model_name, provider, thinking_mode)
        tau_r_d = self.calibrator.serving_threshold("reason_final", model_name, provider, thinking_mode)
        if tau_override is not None:
            tau_c_d = max(tau_c_d, tau_override)
            tau_r_d = max(tau_r_d, tau_override)

        if p_c_d >= tau_c_d and p_c_d >= p_r_d:
            d_str = self.tokenizer.decode([d_tok], skip_special_tokens=True)
            if block_prose_with_tools and has_tools == 1 and d_str and not d_str.lstrip().startswith(("{", "[", "`")):
                return DraftDecision(
                    False, "none", final_exit, "", 0, 0, draft_us, "block_prose_tools", p_c_d,
                    truncated, p_tool_d, p_reas_d, tau_c_d,
                )
            return DraftDecision(
                True, "content", final_exit, d_str, 1, len(d_str.encode("utf-8")),
                draft_us, "none", p_c_d, truncated, p_tool_d, p_reas_d, tau_c_d, d_tok,
            )
        if p_r_d >= tau_r_d and p_r_d >= p_c_d:
            d_str = self.tokenizer.decode([d_tok], skip_special_tokens=True)
            return DraftDecision(
                True, "reasoning", final_exit, d_str, 1, len(d_str.encode("utf-8")),
                draft_us, "none", p_r_d, truncated, p_tool_d, p_reas_d, tau_r_d, d_tok,
            )

        rt_arg = int(np.argmax(d_rt_np))
        abstain = "tool_wait" if rt_arg == 2 else ("reasoning_low_conf" if rt_arg == 1 else "low_conf")
        return DraftDecision(
            False, "none", final_exit, "", 0, 0, draft_us, abstain, max(p_c_d, p_r_d),
            truncated, p_tool_d, p_reas_d, min(tau_c_d, tau_r_d),
        )

    def close(self) -> None:
        del self.model
        del self.heads
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_policy_on_features(
    calibrator: ProviderPlattCalibrator,
    items: List[Dict[str, Any]],
    feat: Dict[str, Any],
) -> Dict[str, Any]:
    N = len(items)
    if N == 0:
        return {"n": 0, "emits": 0, "ok": 0, "acc": 0.0, "tool_fps": 0, "cross_fps": 0, "tok_errs": 0}
    Xe = calibrator.features_for_serving_batch(feat, items, "e")
    Xd = calibrator.features_for_serving_batch(feat, items, "d")

    p_ce = calibrator.score_serving_batch("content_early", Xe)
    p_re = calibrator.score_serving_batch("reason_early", Xe)
    p_te = calibrator.score_serving_batch("tool_abstain_early", Xe)
    p_cd = calibrator.score_serving_batch("content_final", Xd)
    p_rd = calibrator.score_serving_batch("reason_final", Xd)

    emits = ok = c_emits = c_ok = r_emits = r_ok = early_emits = early_abstain = 0
    tool_fps = cross_fps = tok_errs = 0
    by_cat: Dict[str, List[int]] = {}

    for i, it in enumerate(items):
        cat = str(it.get("cat") or "unknown")
        by_cat.setdefault(cat, [0, 0, 0])[0] += 1
        if it.get("force_tool"):
            continue
        if it["model"] not in calibrator.known_models:
            continue
        ht, ry = int(it["has_tools"]), int(it["route_y"])
        m, p, tm = str(it.get("model") or "unknown"), str(it.get("provider") or "unknown"), str(it.get("thinking_mode") or "auto")
        if is_ambiguous_provider(p):
            continue
        tau_te = calibrator.serving_threshold("tool_abstain_early", m, p, tm)
        tau_ce = calibrator.serving_threshold("content_early", m, p, tm)
        tau_re = calibrator.serving_threshold("reason_early", m, p, tm)
        tau_cd = calibrator.serving_threshold("content_final", m, p, tm)
        tau_rd = calibrator.serving_threshold("reason_final", m, p, tm)
        if tau_ce > 1.0 and tau_re > 1.0 and tau_cd > 1.0 and tau_rd > 1.0:
            continue

        if ht == 1 and p_te[i] >= tau_te:
            early_abstain += 1
            continue
        if ht == 0 and p_ce[i] >= tau_ce and p_ce[i] >= p_re[i] and feat["e_str"][i]:
            emits += 1; c_emits += 1; early_emits += 1; by_cat[cat][1] += 1
            if ry == 0 and feat["e_m"][i]:
                ok += 1; c_ok += 1; by_cat[cat][2] += 1
            elif ry == 2: tool_fps += 1
            elif ry == 1: cross_fps += 1
            else: tok_errs += 1
            continue
        if ht == 0 and p_re[i] >= tau_re and p_re[i] >= p_ce[i] and feat["e_str"][i]:
            emits += 1; r_emits += 1; early_emits += 1; by_cat[cat][1] += 1
            if ry == 1 and feat["e_m"][i]:
                ok += 1; r_ok += 1; by_cat[cat][2] += 1
            elif ry == 2: tool_fps += 1
            elif ry == 0: cross_fps += 1
            else: tok_errs += 1
            continue
        if p_cd[i] >= tau_cd and p_cd[i] >= p_rd[i] and feat["d_str"][i]:
            emits += 1; c_emits += 1; by_cat[cat][1] += 1
            if ry == 0 and feat["d_m"][i]:
                ok += 1; c_ok += 1; by_cat[cat][2] += 1
            elif ry == 2: tool_fps += 1
            elif ry == 1: cross_fps += 1
            else: tok_errs += 1
        elif p_rd[i] >= tau_rd and p_rd[i] >= p_cd[i] and feat["d_str"][i]:
            emits += 1; r_emits += 1; by_cat[cat][1] += 1
            if ry == 1 and feat["d_m"][i]:
                ok += 1; r_ok += 1; by_cat[cat][2] += 1
            elif ry == 2: tool_fps += 1
            elif ry == 0: cross_fps += 1
            else: tok_errs += 1

    return {
        "n": N, "emits": emits, "ok": ok, "acc": round((ok / emits) if emits else 0.0, 5),
        "content_emits": c_emits, "content_ok": c_ok,
        "reasoning_emits": r_emits, "reasoning_ok": r_ok,
        "early_emits": early_emits, "early_abstain": early_abstain,
        "tool_fps": tool_fps, "cross_fps": cross_fps, "tok_errs": tok_errs,
        "by_cat": {k: {"total": v[0], "emits": v[1], "ok": v[2]} for k, v in sorted(by_cat.items())},
    }
