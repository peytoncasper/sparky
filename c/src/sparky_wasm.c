/*
 * Sparky Inference-Only WebAssembly (wasm32) C ABI for Cloudflare Workers / Durable Objects.
 *
 * Caller-owned buffer ABI (100% aligned with `edge/cloudflare/src/index.ts`):
 *   - Draft from a loaded `.spky` (`sparky_wasm_draft`) and hot-load a new one
 *   - Compiled with `-DSPARKY_INFERENCE_ONLY` so AdamW state, observation ring buffer,
 *     and online training code are excluded from the Cloudflare 128 MB WASM isolate.
 *   - All floats sanitized with `isfinite()` so JSON output can never emit `nan`/`inf`.
 */

#include "sparky.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define SPARKY_WASM_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define SPARKY_WASM_EXPORT
#endif

static sparky_engine_t *g_eng = NULL;

static inline float finite_or_zero(float v) {
    return isfinite(v) ? v : 0.0f;
}

static int clamp_snprintf_len(int n, uint32_t cap) {
    if (n < 0 || cap == 0) return -1;
    if ((uint32_t)n >= cap) return (int)(cap - 1u);
    return n;
}

SPARKY_WASM_EXPORT void *sparky_wasm_alloc(uint32_t n) {
    if (n == 0) n = 1;
    return malloc((size_t)n);
}

SPARKY_WASM_EXPORT void sparky_wasm_free(void *p) {
    free(p);
}

SPARKY_WASM_EXPORT int sparky_wasm_init_compact(uint32_t seed, uint32_t quant_mode) {
    sparky_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_model       = 128u;
    cfg.d_ff          = 256u;
    cfg.n_layers      = 4u;
    cfg.early_layer   = 1u;
    cfg.n_heads       = 4u;
    cfg.n_kv_heads    = 2u;
    cfg.vocab_size    = 512u;
    cfg.lora_rank     = 8u;
    cfg.max_seq_len   = 128u;
    cfg.router_hidden = 64u;
    cfg.quant_mode    = (quant_mode == SPARKY_QUANT_FP32) ? SPARKY_QUANT_FP32 : SPARKY_QUANT_Q8_0;
    cfg.rope_theta    = 10000.0f;

    sparky_engine_t *next = sparky_create_random(&cfg, (uint64_t)seed);
    if (!next) return -1;
    sparky_destroy(g_eng);
    g_eng = next;
    return 0;
}

SPARKY_WASM_EXPORT int sparky_wasm_load_spky(const uint8_t *buf, uint32_t len) {
    if (!buf || len < SPARKY_HEADER_BYTES) return -1;
    sparky_engine_t *next = sparky_load_buffer(buf, (size_t)len);
    if (!next) return -1;
    sparky_destroy(g_eng);
    g_eng = next;
    return 0;
}

SPARKY_WASM_EXPORT int sparky_wasm_get_config(char *out_json, uint32_t out_cap) {
    if (!g_eng || !out_json || out_cap < 32u) return -1;
    sparky_config_t cfg = sparky_get_config(g_eng);
    int n = snprintf(
        out_json, (size_t)out_cap,
        "{\"d_model\":%u,\"d_ff\":%u,\"n_layers\":%u,\"early_layer\":%u,"
        "\"vocab_size\":%u,\"vocab_out\":%u,\"max_seq_len\":%u,\"lora_rank\":%u,\"quant_mode\":%u}",
        cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.early_layer,
        cfg.vocab_size, cfg.vocab_out ? cfg.vocab_out : cfg.vocab_size,
        cfg.max_seq_len, cfg.lora_rank, cfg.quant_mode
    );
    return clamp_snprintf_len(n, out_cap);
}

SPARKY_WASM_EXPORT int sparky_wasm_draft_ex(
    const uint32_t *tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    uint32_t has_tools,
    uint32_t n_msgs,
    uint32_t req_flags,
    float tau_override,
    char *out_json,
    uint32_t out_cap
) {
    if (!g_eng || !out_json || out_cap < 64u) return -1;
    sparky_req_meta_t meta = {
        .n_msgs = n_msgs,
        .last_role = (uint8_t)(req_flags & SPARKY_REQ_ROLE_MASK),
        .has_json_schema = (req_flags & SPARKY_REQ_HAS_JSON_SCHEMA) != 0u,
        .temp_le_01 = (req_flags & SPARKY_REQ_TEMP_LE_01) != 0u,
        .force_tool = (req_flags & SPARKY_REQ_FORCE_TOOL) != 0u,
        .reasoning_effort = (req_flags & SPARKY_REQ_REASON_EFFORT) != 0u,
    };
    const sparky_req_meta_t *meta_ptr = (n_msgs != 0u || req_flags != 0u) ? &meta : NULL;
    sparky_decision_t d;
    if (sparky_draft_ex(g_eng, tokens, n_tokens, model, provider, upstream_model,
                        thinking_mode, has_tools != 0, meta_ptr, tau_override, &d) != 0) {
        return -1;
    }
    const char *ch_name = (d.channel == SPARKY_CH_CONTENT) ? "content"
                        : (d.channel == SPARKY_CH_REASONING) ? "reasoning" : "tool";
    int n = 0;
    if (d.emitted) {
        n = snprintf(
            out_json, (size_t)out_cap,
            "{\"ok\":true,\"engine_id\":\"sparky-wasm\",\"channel\":\"%s\","
            "\"effective_tau\":%.4f,\"abstained_reason\":\"\",\"p_tool\":%.5f,"
            "\"p_reasoning\":%.5f,\"exit_layer\":%u,"
            "\"tokens\":[{\"token_id\":%u,\"p_pref\":%.5f,\"chain_p\":%.5f}]}",
            ch_name, finite_or_zero(d.effective_tau), finite_or_zero(d.p_tool),
            finite_or_zero(d.p_reasoning), d.exit_layer, d.top_token,
            finite_or_zero(d.score), finite_or_zero(d.score)
        );
    } else {
        n = snprintf(
            out_json, (size_t)out_cap,
            "{\"ok\":true,\"engine_id\":\"sparky-wasm\",\"channel\":\"%s\","
            "\"effective_tau\":%.4f,\"abstained_reason\":\"%s\",\"p_tool\":%.5f,"
            "\"p_reasoning\":%.5f,\"exit_layer\":%u,\"tokens\":[]}",
            ch_name, finite_or_zero(d.effective_tau),
            d.abstain_reason ? d.abstain_reason : "low_conf",
            finite_or_zero(d.p_tool), finite_or_zero(d.p_reasoning), d.exit_layer
        );
    }
    return clamp_snprintf_len(n, out_cap);
}

SPARKY_WASM_EXPORT int sparky_wasm_draft(
    const uint32_t *tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    uint32_t has_tools,
    float tau_override,
    char *out_json,
    uint32_t out_cap
) {
    return sparky_wasm_draft_ex(
        tokens, n_tokens, model, provider, upstream_model,
        thinking_mode, has_tools, 0u, 0u, tau_override, out_json, out_cap
    );
}

SPARKY_WASM_EXPORT int sparky_wasm_stats(char *out_json, uint32_t out_cap) {
    if (!g_eng || !out_json || out_cap < 64u) return -1;
    sparky_stats_t st = sparky_get_stats(g_eng);
    int n = snprintf(
        out_json, (size_t)out_cap,
        "{\"ok\":true,\"draft_reqs\":%llu,\"draft_emits\":%llu,"
        "\"early_exits\":%llu,\"final_exits\":%llu}",
        (unsigned long long)st.draft_reqs, (unsigned long long)st.draft_emits,
        (unsigned long long)st.early_exits, (unsigned long long)st.final_exits
    );
    return clamp_snprintf_len(n, out_cap);
}
