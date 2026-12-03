"""
Prompt text, provider resolution, and channel labels.

Channels: 0 content (prose or struct), 1 reasoning, 2 tool.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

CAT_TO_ROUTE: Dict[str, int] = {
    "struct": 0,
    "prose": 0,
    "reasoning": 1,
    "reason": 1,
    "tool": 2,
}

# Bare aggregators abstain until the host is known, as `openrouter:host_a`.
DEFAULT_AMBIGUOUS_AGGREGATORS = frozenset({"openrouter", "hf_router", "aggregator"})

# `org/model` creator slugs. They do not name a host.
MODEL_CREATOR_ORGS = frozenset(
    {"deepseek", "qwen", "meta-llama", "openai", "anthropic", "google", "mistralai"}
)


def is_deepseek_model(model: str) -> bool:
    """Return True if the model slug refers to a DeepSeek family model."""
    return "deepseek" in (model or "").lower()


def resolve_model_name(msg: Dict[str, Any], req: Optional[Dict[str, Any]] = None) -> str:
    """Canonical model name resolution (`model_resolved` > `model` > `request_json.model`)."""
    for candidate in (
        msg.get("model_resolved"),
        msg.get("model"),
        (req.get("model") if isinstance(req, dict) else None),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return "deepseek-chat"


def infer_thinking_mode(msg: Dict[str, Any], req: Optional[Dict[str, Any]] = None) -> str:
    """Resolve DeepSeek thinking mode from explicit metadata, OpenAI/DeepSeek request flags, or model ID."""
    explicit = msg.get("thinking_mode")
    if isinstance(explicit, str):
        v = explicit.strip().lower()
        if v in ("enabled", "disabled"):
            return v
    if isinstance(req, dict):
        thinking = req.get("thinking")
        if isinstance(thinking, dict):
            tt = str(thinking.get("type") or "").strip().lower()
            if tt in ("enabled", "disabled"):
                return tt
        elif isinstance(thinking, bool):
            return "enabled" if thinking else "disabled"
        et = req.get("enable_thinking")
        if isinstance(et, bool):
            return "enabled" if et else "disabled"
        rs = req.get("reasoning")
        if isinstance(rs, dict) and isinstance(rs.get("enabled"), bool):
            return "enabled" if rs["enabled"] else "disabled"
        re_eff = req.get("reasoning_effort")
        if isinstance(re_eff, str) and re_eff.strip().lower() in ("low", "medium", "high"):
            return "enabled"
    re_top = msg.get("reasoning_effort")
    if isinstance(re_top, str) and re_top.strip().lower() in ("low", "medium", "high"):
        return "enabled"
    model = resolve_model_name(msg, req).lower()
    if "reasoner" in model or "deepseek-r1" in model:
        return "enabled"
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    return "auto"


def infer_has_tools(msg: Dict[str, Any], req: Optional[Dict[str, Any]] = None) -> int:
    """Unify `has_tools` detection across prompt building, training, and serving (respecting `tool_choice == 'none'`)."""
    r = req
    if r is None:
        raw = msg.get("request_json")
        if isinstance(raw, dict):
            r = raw
        elif isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    r = parsed
            except Exception:
                r = None
    if isinstance(r, dict):
        tc = r.get("tool_choice")
        if isinstance(tc, str) and tc.strip().lower() == "none":
            return 0
        tools = r.get("tools")
        if isinstance(tools, list) and len(tools) > 0:
            return 1
    return 1 if msg.get("has_tools") else 0


def request_has_image(req: Any) -> bool:
    """Detect multimodal image content parts in an OpenAI Chat Completions request."""
    if not isinstance(req, dict):
        return False
    messages = req.get("messages")
    if not isinstance(messages, list):
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            for p in content:
                if isinstance(p, dict) and p.get("type") in ("image", "input_image", "image_url"):
                    return True
    return False


def effective_sub_provider(
    msg: Dict[str, Any],
    aggregators: Iterable[str] = DEFAULT_AMBIGUOUS_AGGREGATORS,
) -> str:
    """Resolve the provider to a host, lowercase, matching the engine."""
    agg_set = {a.strip().lower() for a in aggregators}
    prov = str(msg.get("provider") or "").strip().lower()
    if not prov:
        return "unknown"
    if ":" in prov:
        head, sub = prov.split(":", 1)
        sub = sub.strip()
        return f"{head.strip()}:{sub}" if sub else head.strip()
    up = str(msg.get("upstream_model") or "").strip().lower()
    if up and "/" in up and prov in agg_set:
        sub = up.split("/", 1)[0].strip()
        if sub and sub not in MODEL_CREATOR_ORGS:
            return f"{prov}:{sub}"
    return prov


def is_ambiguous_provider(
    provider: str,
    aggregators: Iterable[str] = DEFAULT_AMBIGUOUS_AGGREGATORS,
) -> bool:
    """Return True if `provider` is empty, unknown, has an empty `:sub`, or is a bare multi-upstream aggregator."""
    agg_set = {a.strip().lower() for a in aggregators}
    p = (provider or "").strip().lower()
    if not p or p == "unknown":
        return True
    if ":" in p:
        return not p.split(":", 1)[1].strip()
    return p in agg_set


def extract_text(content: Any) -> str:
    """Extract plain text from OpenAI-style string or multimodal content parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                t = p.get("type", "text")
                if t in ("text", "input_text", "output_text"):
                    parts.append(str(p.get("text") or ""))
                elif t in ("image", "input_image", "image_url"):
                    parts.append("[image]")
        return "\n".join(x for x in parts if x)
    return str(content)


def clip_head_tail(text: str, cap: int) -> str:
    """Keep the first 45% (head) and last ~55% (tail) of `text` within `cap` chars."""
    if len(text) <= cap:
        return text
    head = int(cap * 0.45)
    tail = cap - head - 12
    return text[:head] + "\n..[snip]..\n" + text[-tail:] if tail > 30 else text[:cap]


def build_deepseek_prompt(
    msg: Dict[str, Any],
    *,
    sys_cap: int = 650,
    last_cap: int = 950,
    prev_cap: int = 420,
    conv_cap: int = 1750,
    total_cap: int = 2500,
) -> str:
    """
    Build the canonical provider-conditioned prompt for DeepSeek first-token drafting.

    Expected fields in `msg`:
      - `request_json`: dict or JSON string of an OpenAI Chat Completions request
      - `model` / `model_resolved`: DeepSeek model ID (e.g. `deepseek-chat`, `deepseek-reasoner`)
      - `provider` / `upstream_model`: serving provider and optional upstream sub-provider path
      - `thinking_mode`: `enabled` | `disabled` | `auto`
      - `has_tools` / `has_json_schema`: optional booleans (inferred from `request_json` if omitted)
    """
    req_raw = msg.get("request_json")
    if isinstance(req_raw, str):
        try:
            req = json.loads(req_raw)
        except Exception:
            return ""
    elif isinstance(req_raw, dict):
        req = req_raw
    else:
        return ""

    if not isinstance(req, dict):
        return ""

    temp = req.get("temperature")
    try:
        temp_f = float(temp) if temp is not None else -1.0
    except Exception:
        temp_f = -1.0

    tools = req.get("tools") or []
    tool_names: List[str] = []
    if isinstance(tools, list):
        for t in tools:
            if isinstance(t, dict):
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                if fn.get("name"):
                    tool_names.append(str(fn["name"]))

    messages = req.get("messages") or []
    if not isinstance(messages, list):
        return ""

    sys_texts: List[str] = []
    conv: List[Tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        if role in ("system", "developer") and not conv:
            txt = extract_text(m.get("content"))
            if txt:
                sys_texts.append(txt)
            continue
        txt = extract_text(m.get("content"))
        tc_sum = ""
        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            calls = []
            for tc in m["tool_calls"]:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    nm = str(fn.get("name") or "")
                    ar = fn.get("arguments")
                    if isinstance(ar, dict):
                        ar = json.dumps(ar, separators=(",", ":"))
                    calls.append(f"{nm}({str(ar or '')[:140]})")
            if calls:
                tc_sum = "[TOOL_CALL: " + "; ".join(calls) + "]"
        body = (txt + ("\n" if txt and tc_sum else "") + tc_sum).strip()
        if role == "tool" and m.get("name"):
            role = f"tool:{m['name']}"
        conv.append((role, body))

    ht = infer_has_tools(msg, req)
    js = 1 if (msg.get("has_json_schema") or bool(req.get("response_format"))) else 0
    prov = effective_sub_provider(msg)
    model_res = resolve_model_name(msg, req)
    think = infer_thinking_mode(msg, req)
    tc_raw = req.get("tool_choice")
    tc_str = ""
    if isinstance(tc_raw, str) and tc_raw.strip():
        tc_str = f" | TOOL_CHOICE: {tc_raw.strip().lower()}"
    elif isinstance(tc_raw, dict):
        fn_tc = tc_raw.get("function") if isinstance(tc_raw.get("function"), dict) else {}
        fn_nm = str(fn_tc.get("name") or tc_raw.get("type") or "named")
        tc_str = f" | TOOL_CHOICE: {fn_nm}"

    parts = [
        "\n",
        f"[TARGET_MODEL: {model_res} | PROVIDER: {prov} | HAS_TOOLS: {ht}{tc_str} "
        f"| JSON_SCHEMA: {js} | TEMP: {temp_f:.1f} | THINK: {think} | MSGS: {len(messages)}]\n",
    ]
    if tool_names:
        parts.append("TOOLS: " + ", ".join(tool_names[:20]) + "\n")
    if sys_texts:
        parts.append("SYSTEM:\n" + clip_head_tail("\n".join(sys_texts), sys_cap) + "\n")

    tail: List[str] = []
    used = 0
    for idx in range(len(conv) - 1, -1, -1):
        role, body = conv[idx]
        cap = last_cap if idx == len(conv) - 1 else prev_cap
        seg = f"<{role.upper()}>\n{clip_head_tail(body, cap)}\n"
        if used + len(seg) > conv_cap and tail:
            break
        tail.append(seg)
        used += len(seg)
    tail.reverse()
    parts.extend(tail)
    parts.append("<ASSISTANT>\n")

    out = "".join(parts)
    if len(out) > total_cap:
        head = int(total_cap * 0.28)
        tail_len = total_cap - head - 7
        out = out[:head] + "\n...\n" + out[-tail_len:]
    return out


def extract_request_meta(msg: Dict[str, Any], req: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Request fields that match `sparky_req_meta_t` in the engine."""
    r = req
    if r is None:
        raw = msg.get("request_json")
        if isinstance(raw, dict):
            r = raw
        elif isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    r = parsed
            except Exception:
                r = None

    n_msgs = int(msg.get("n_msgs") or 0)
    last_role = int(msg.get("last_role") or 0)
    if isinstance(r, dict) and isinstance(r.get("messages"), list):
        msgs = r["messages"]
        n_msgs = len(msgs)
        if msgs and isinstance(msgs[-1], dict):
            rl = str(msgs[-1].get("role") or "").strip().lower()
            last_role = 1 if rl == "user" else (2 if rl.startswith("tool") else (3 if rl == "assistant" else 0))

    has_js = bool(msg.get("has_json_schema")) or (isinstance(r, dict) and bool(r.get("response_format")))

    temp_le_01 = bool(msg.get("temp_le_01"))
    if isinstance(r, dict) and "temperature" in r and r["temperature"] is not None:
        try:
            tf = float(r["temperature"])
            temp_le_01 = math.isfinite(tf) and (0.0 <= tf <= 0.1)
        except Exception:
            temp_le_01 = False

    force_tool = bool(msg.get("force_tool"))
    if isinstance(r, dict) and "tool_choice" in r and r["tool_choice"] is not None:
        tc = r["tool_choice"]
        if isinstance(tc, str) and tc.strip().lower() == "required":
            force_tool = True
        elif isinstance(tc, dict):
            force_tool = True

    re_eff = bool(msg.get("reasoning_effort"))
    if isinstance(r, dict) and isinstance(r.get("reasoning_effort"), str):
        re_eff = r["reasoning_effort"].strip().lower() in ("low", "medium", "high")

    return {
        "n_msgs": n_msgs,
        "last_role": last_role,
        "has_json_schema": 1 if has_js else 0,
        "temp_le_01": 1 if temp_le_01 else 0,
        "force_tool": 1 if force_tool else 0,
        "reasoning_effort": 1 if re_eff else 0,
    }


def classify_deepseek_outcome(msg: Dict[str, Any]) -> Tuple[str, str]:
    """Classify an observed DeepSeek completion into `(category, target_prefix)`."""
    had_r = bool(msg.get("had_reasoning"))
    r_pref = str(msg.get("first_reasoning_prefix") or "")
    t_pref = str(msg.get("first_text_prefix") or "")
    fe = str(msg.get("first_event") or "")
    if had_r:
        if len(r_pref.strip()) > 0:
            return "reasoning", r_pref
        return "reasoning_nopref", ""
    if fe == "tool_call":
        return "tool", ""
    if fe == "text":
        t_l = t_pref.lstrip()
        # Handle DeepSeek providers that stream inline `<think>...</think>` inside `content`
        if t_l.startswith("<think>"):
            return "reasoning", t_pref
        if t_l.startswith(("{", "[", "`")):
            return "struct", t_pref
        if len(re.sub(r"\s+", "", t_pref)) > 0:
            return "prose", t_pref
    return "other", ""
