#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "sparky.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Declare inference-only WASM C ABI functions so we verify them end-to-end under ASan/UBSan */
void    *sparky_wasm_alloc(uint32_t n);
void     sparky_wasm_free(void *p);
int      sparky_wasm_init_compact(uint32_t seed, uint32_t quant_mode);
int      sparky_wasm_load_spky(const uint8_t *buf, uint32_t len);
int      sparky_wasm_get_config(char *out_json, uint32_t out_cap);
int      sparky_wasm_draft(const uint32_t *tokens, uint32_t n_tokens, const char *model,
                           const char *provider, const char *upstream_model, const char *thinking_mode,
                           uint32_t has_tools, float tau_override, char *out_json, uint32_t out_cap);
int      sparky_wasm_draft_ex(const uint32_t *tokens, uint32_t n_tokens, const char *model,
                              const char *provider, const char *upstream_model, const char *thinking_mode,
                              uint32_t has_tools, uint32_t n_msgs, uint32_t req_flags,
                              float tau_override, char *out_json, uint32_t out_cap);
int      sparky_wasm_stats(char *out_json, uint32_t out_cap);

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void test_sub_provider_resolution(void) {
    char out[128];
    sparky_resolve_sub_provider("openrouter:host_a/fp8", "deepseek/v3", out, sizeof(out));
    assert(strcmp(out, "openrouter:host_a/fp8") == 0);
    assert(!sparky_is_ambiguous_provider(out));

    sparky_resolve_sub_provider("OpenRouter", "host_b/deepseek-v3", out, sizeof(out));
    assert(strcmp(out, "openrouter:host_b") == 0);
    assert(!sparky_is_ambiguous_provider(out));

    /* Creator org ("deepseek/deepseek-chat") must NOT resolve openrouter ambiguity! */
    sparky_resolve_sub_provider("openrouter", "deepseek/deepseek-chat", out, sizeof(out));
    assert(strcmp(out, "openrouter") == 0);
    assert(sparky_is_ambiguous_provider(out));

    /* Trailing empty colon must remain ambiguous */
    sparky_resolve_sub_provider("openrouter:", "", out, sizeof(out));
    assert(sparky_is_ambiguous_provider(out));

    sparky_resolve_sub_provider("  ", "", out, sizeof(out));
    assert(sparky_is_ambiguous_provider(out));

    printf("[PASS] test_sub_provider_resolution\n");
}

static void test_q8_matvec_accuracy(void) {
    const uint32_t R = 64, C = 128;
    float *W = (float *)malloc((size_t)R * C * sizeof(float));
    float *x = (float *)malloc(C * sizeof(float));
    float *y_f32 = (float *)malloc(R * sizeof(float));
    float *y_q8  = (float *)malloc(R * sizeof(float));

    for (uint32_t i = 0; i < R * C; ++i) W[i] = sinf((float)i * 0.13f) * 0.5f;
    for (uint32_t j = 0; j < C; ++j) x[j] = cosf((float)j * 0.27f);

    sparky_mat_t mf = {.rows = R, .cols = C, .quant_mode = SPARKY_QUANT_FP32, .f32 = W, .q8 = NULL};
    sparky_q8_block_t *qb = (sparky_q8_block_t *)calloc((size_t)R * (C / 32u), sizeof(sparky_q8_block_t));
    for (uint32_t r = 0; r < R; ++r) {
        sparky_q8_0_quantize(W + (size_t)r * C, qb + (size_t)r * (C / 32u), C);
    }
    sparky_mat_t mq = {.rows = R, .cols = C, .quant_mode = SPARKY_QUANT_Q8_0, .f32 = NULL, .q8 = qb};

    sparky_matvec(&mf, x, y_f32);
    sparky_matvec(&mq, x, y_q8);

    float max_err = 0.0f;
    for (uint32_t r = 0; r < R; ++r) {
        float err = fabsf(y_f32[r] - y_q8[r]);
        if (err > max_err) max_err = err;
    }
    /* Also verify subnormal / NaN inputs do not trigger UB or NaN scale */
    float weird[32] = {1e-40f, NAN, INFINITY, -INFINITY, 0.0f};
    sparky_q8_block_t wblk;
    sparky_q8_0_quantize(weird, &wblk, 32);
    assert(isfinite(wblk.scale) && wblk.scale > 0.0f);

    printf("[PASS] test_q8_matvec_accuracy (max_abs_err=%.5f)\n", max_err);
    assert(max_err < 0.05f);

    /* Verify Q4_0 SIMD matvec matches FP32 within 4-bit quantization tolerance */
    float *y_q4 = (float *)malloc(R * sizeof(float));
    sparky_q4_block_t *q4b = (sparky_q4_block_t *)calloc((size_t)R * (C / 32u), sizeof(sparky_q4_block_t));
    for (uint32_t r = 0; r < R; ++r) {
        sparky_q4_0_quantize(W + (size_t)r * C, q4b + (size_t)r * (C / 32u), C);
    }
    sparky_mat_t mq4 = {.rows = R, .cols = C, .quant_mode = SPARKY_QUANT_Q4_0, .f32 = NULL, .q8 = NULL, .q4 = q4b};
    sparky_matvec(&mq4, x, y_q4);
    float max_err_q4 = 0.0f;
    for (uint32_t r = 0; r < R; ++r) {
        float err = fabsf(y_f32[r] - y_q4[r]);
        if (err > max_err_q4) max_err_q4 = err;
    }
    printf("[PASS] test_q4_matvec_accuracy (max_abs_err=%.5f)\n", max_err_q4);
    assert(max_err_q4 < 0.45f);

    free(W); free(x); free(y_f32); free(y_q8); free(y_q4); free(qb); free(q4b);
}

static void test_analytical_gradients(void) {
    sparky_config_t cfg = {
        .d_model = 32, .d_ff = 64, .n_layers = 2, .early_layer = 0,
        .n_heads = 4, .n_kv_heads = 2, .vocab_size = 64, .lora_rank = 4,
        .max_seq_len = 32, .router_hidden = 16, .quant_mode = SPARKY_QUANT_FP32,
        .rope_theta = 1000000.0f
    };
    sparky_engine_t *eng = sparky_create_random(&cfg, 99);
    assert(eng != NULL);

    float rt_err = 1.0f, lo_err = 1.0f;
    assert(sparky_test_verify_gradients(eng, &rt_err, &lo_err) == 0);
    printf("[PASS] test_analytical_gradients (router_rel_err=%.5f, lora_rel_err=%.5f)\n", rt_err, lo_err);
    assert(rt_err < 0.01f);
    assert(lo_err < 0.01f);
    sparky_destroy(eng);
}

static void test_hostile_spky_rejection(void) {
    /* 1. Crafted header claiming huge dims in a 64-byte buffer must be rejected BEFORE allocation */
    uint8_t hostile[64];
    memset(hostile, 0, sizeof(hostile));
    hostile[0] = 'S'; hostile[1] = 'P'; hostile[2] = 'K'; hostile[3] = 'Y';
    hostile[4] = 2; /* format version */
    /* d_model = 16384, d_ff = 65536, n_layers = 128, vocab = 262144 */
    hostile[8] = 0; hostile[9] = 0x40;
    hostile[12] = 0; hostile[13] = 0; hostile[14] = 1;
    hostile[16] = 128;
    hostile[24] = 16; hostile[28] = 8;
    hostile[32] = 0; hostile[33] = 0; hostile[34] = 4;
    hostile[40] = 64;
    assert(sparky_load_buffer(hostile, sizeof(hostile)) == NULL);

    /* 2. NaN injected into valid .spky weights must be rejected */
    sparky_config_t cfg = {
        .d_model = 32, .d_ff = 64, .n_layers = 1, .early_layer = 0,
        .n_heads = 4, .n_kv_heads = 2, .vocab_size = 32, .lora_rank = 4,
        .max_seq_len = 16, .router_hidden = 16, .quant_mode = SPARKY_QUANT_FP32,
        .rope_theta = 10000.0f
    };
    sparky_engine_t *eng = sparky_create_random(&cfg, 7);
    assert(eng != NULL);
    uint8_t *buf = NULL;
    size_t blen = 0;
    assert(sparky_save_buffer(eng, &buf, &blen) == 0);
    float nan_v = NAN;
    memcpy(buf + SPARKY_HEADER_BYTES, &nan_v, sizeof(nan_v));
    assert(sparky_load_buffer(buf, blen) == NULL);

    free(buf);
    sparky_destroy(eng);
    printf("[PASS] test_hostile_spky_rejection\n");
}

static void test_online_pangram_training_and_calibration(void) {
    sparky_config_t cfg = {
        .d_model = 64, .d_ff = 128, .n_layers = 2, .early_layer = 0,
        .n_heads = 4, .n_kv_heads = 2, .vocab_size = 64, .lora_rank = 8,
        .max_seq_len = 32, .router_hidden = 32, .quant_mode = SPARKY_QUANT_Q8_0,
        .rope_theta = 1000000.0f
    };
    sparky_engine_t *eng = sparky_create_random(&cfg, 1337);
    assert(eng != NULL);

    const uint32_t pat_struct[6] = {2, 4, 6, 8, 10, 12};
    const uint32_t pat_tool[6]   = {3, 5, 7, 9, 11, 13};
    const uint32_t pat_reas[6]   = {20, 21, 22, 23, 24, 25};

    /* Reject OOB target_tok */
    assert(sparky_observe(eng, pat_struct, 6, "deepseek-chat", "deepseek", "", "disabled", false, SPARKY_CH_CONTENT, 999) == -1);

    /* Interleaved observations across both train split and temporal calibration holdout */
    for (int i = 0; i < 36; ++i) {
        assert(sparky_observe(eng, pat_struct, 6, "deepseek-chat", "openrouter", "host_a/deepseek-v3", "disabled", false, SPARKY_CH_CONTENT, 11) == 0);
        assert(sparky_observe(eng, pat_tool,   6, "deepseek-chat", "openrouter", "host_a/deepseek-v3", "disabled", true,  SPARKY_CH_TOOL,    0)  == 0);
        assert(sparky_observe(eng, pat_reas,   6, "deepseek-reasoner", "deepseek", "", "enabled", false, SPARKY_CH_REASONING, 22) == 0);
    }

    float loss1 = 0.0f, loss2 = 0.0f;
    assert(sparky_train_online(eng, 160, 2e-2f, false, &loss1) == 0);
    for (int ep = 0; ep < 4; ++ep) {
        assert(sparky_train_online(eng, 160, 1.5e-2f, true, &loss2) == 0);
    }
    assert(loss2 < loss1);
    assert(sparky_refit_calibrator(eng, 0.995f) == 0);

    sparky_decision_t d_ok, d_ambig, d_tool, d_reas;
    assert(sparky_draft(eng, pat_struct, 6, "deepseek-chat", "openrouter", "host_a/deepseek-v3", "disabled", false, 0.0f, &d_ok) == 0);
    assert(d_ok.emitted && d_ok.channel == SPARKY_CH_CONTENT && d_ok.top_token == 11);

    /* Bare ambiguous aggregator OR creator-org slug -> fast pre-Layer-0 abstain! */
    assert(sparky_draft(eng, pat_struct, 6, "deepseek-chat", "openrouter", "deepseek/deepseek-chat", "disabled", false, 0.0f, &d_ambig) == 0);
    assert(!d_ambig.emitted && d_ambig.exit_layer == 0 && strcmp(d_ambig.abstain_reason, "ambiguous_provider") == 0);

    /* Forced tool_choice -> fast pre-Layer-0 abstain! */
    sparky_req_meta_t forced_meta = {.n_msgs = 2, .last_role = SPARKY_ROLE_USER, .force_tool = true};
    sparky_decision_t d_forced;
    assert(sparky_draft_ex(eng, pat_struct, 6, "deepseek-chat", "openrouter", "host_a/deepseek-v3", "disabled", true, &forced_meta, 0.0f, &d_forced) == 0);
    assert(!d_forced.emitted && d_forced.exit_layer == 0 && strcmp(d_forced.abstain_reason, "forced_tool_choice") == 0);

    /* reasoning_effort routes "auto" into the calibrated "enabled" bucket */
    sparky_req_meta_t re_meta = {.n_msgs = 2, .last_role = SPARKY_ROLE_USER, .reasoning_effort = true};
    sparky_decision_t d_re_eff;
    assert(sparky_draft_ex(eng, pat_reas, 6, "deepseek-reasoner", "deepseek", "", "auto", false, &re_meta, 0.0f, &d_re_eff) == 0);
    assert(d_re_eff.emitted && d_re_eff.channel == SPARKY_CH_REASONING && d_re_eff.top_token == 22);

    assert(sparky_draft(eng, pat_tool, 6, "deepseek-chat", "openrouter", "host_a/deepseek-v3", "disabled", true, 0.0f, &d_tool) == 0);
    assert(!d_tool.emitted);

    assert(sparky_draft(eng, pat_reas, 6, "deepseek-reasoner", "deepseek", "", "enabled", false, 0.0f, &d_reas) == 0);
    assert(d_reas.emitted && d_reas.channel == SPARKY_CH_REASONING && d_reas.top_token == 22);

    /* .spky buffer roundtrip (exact match before & after Cloudflare R2 reload!) */
    uint8_t *buf = NULL;
    size_t blen = 0;
    assert(sparky_save_buffer(eng, &buf, &blen) == 0);
    sparky_engine_t *reloaded = sparky_load_buffer(buf, blen);
    assert(reloaded != NULL);

    sparky_decision_t d_re;
    assert(sparky_draft(reloaded, pat_struct, 6, "deepseek-chat", "openrouter", "host_a/deepseek-v3", "disabled", false, 0.0f, &d_re) == 0);
    assert(d_re.emitted == d_ok.emitted && d_re.top_token == d_ok.top_token && fabsf(d_re.score - d_ok.score) < 1e-5f);

    printf("[PASS] test_online_pangram_training_and_calibration (loss %.3f -> %.3f, spky=%zu bytes, emit_tok=%u, score=%.4f, exit_L=%u)\n",
           loss1, loss2, blen, d_ok.top_token, d_ok.score, d_ok.exit_layer);

    free(buf);
    sparky_destroy(reloaded);
    sparky_destroy(eng);
}

static void test_wasm_abi_end_to_end(void) {
    assert(sparky_wasm_init_compact(42u, SPARKY_QUANT_Q8_0) == 0);
    char jbuf[1024];
    int n = sparky_wasm_get_config(jbuf, sizeof(jbuf));
    assert(n > 0 && strstr(jbuf, "\"vocab_size\":512") != NULL);

    uint32_t toks[4] = {10, 20, 30, 40};
    n = sparky_wasm_draft(toks, 4, "deepseek-chat", "deepseek", "", "disabled", 0, 0.0f, jbuf, sizeof(jbuf));
    assert(n > 0 && strstr(jbuf, "\"engine_id\":\"sparky-wasm\"") != NULL);

    /* Load a serialized .spky checkpoint through the inference-only WASM loader */
    sparky_config_t cfg = {
        .d_model = 64, .d_ff = 128, .n_layers = 2, .early_layer = 0,
        .n_heads = 4, .n_kv_heads = 2, .vocab_size = 128, .lora_rank = 4,
        .max_seq_len = 64, .router_hidden = 32, .quant_mode = SPARKY_QUANT_Q8_0,
        .rope_theta = 1000000.0f
    };
    sparky_engine_t *tmp = sparky_create_random(&cfg, 99);
    assert(tmp != NULL);
    uint8_t *spky = NULL;
    size_t slen = 0;
    assert(sparky_save_buffer(tmp, &spky, &slen) == 0);
    assert(sparky_wasm_load_spky(spky, (uint32_t)slen) == 0);
    free(spky);
    sparky_destroy(tmp);

    n = sparky_wasm_get_config(jbuf, sizeof(jbuf));
    assert(n > 0 && strstr(jbuf, "\"vocab_size\":128") != NULL);
    n = sparky_wasm_draft(toks, 4, "deepseek-chat", "deepseek", "", "disabled", 0, 0.0f, jbuf, sizeof(jbuf));
    assert(n > 0 && strstr(jbuf, "\"ok\":true") != NULL);

    /* Forced tool via WASM req_flags -> pre-Layer-0 abstain */
    n = sparky_wasm_draft_ex(toks, 4, "deepseek-chat", "deepseek", "", "disabled", 1, 2, SPARKY_REQ_FORCE_TOOL, 0.0f, jbuf, sizeof(jbuf));
    assert(n > 0 && strstr(jbuf, "\"forced_tool_choice\"") != NULL && strstr(jbuf, "\"exit_layer\":0") != NULL);

    n = sparky_wasm_stats(jbuf, sizeof(jbuf));
    assert(n > 0 && strstr(jbuf, "\"draft_reqs\":2") != NULL);
    printf("[PASS] test_wasm_abi_end_to_end (inference-only, spky=%zu bytes)\n", slen);
}

static void bench_edge_latency(void) {
    sparky_config_t cfg = {
        .d_model = 128, .d_ff = 256, .n_layers = 4, .early_layer = 1,
        .n_heads = 4, .n_kv_heads = 2, .vocab_size = 1024, .lora_rank = 8,
        .max_seq_len = 128, .router_hidden = 64, .quant_mode = SPARKY_QUANT_Q8_0,
        .rope_theta = 1000000.0f
    };
    sparky_engine_t *eng = sparky_create_random(&cfg, 7);
    assert(eng != NULL);

    uint32_t toks[32];
    for (uint32_t i = 0; i < 32; ++i) toks[i] = (i * 17u + 3u) % 1024u;
    sparky_decision_t d;

    const int iters = 100;
    double t0 = wall_ms();
    for (int i = 0; i < iters; ++i) {
        sparky_draft(eng, toks, 32, "deepseek-chat", "deepseek", "", "disabled", false, 0.0f, &d);
    }
    double dt = (wall_ms() - t0) / (double)iters;

    uint8_t *buf = NULL;
    size_t blen = 0;
    assert(sparky_save_buffer(eng, &buf, &blen) == 0);
    printf("[BENCH] compact edge Q8_0 (D=128, L=4, V=1024, seq=32): %.3f ms/req | checkpoint=%.1f KB\n",
           dt, (double)blen / 1024.0);
    free(buf);
    sparky_destroy(eng);
}

int main(void) {
    test_sub_provider_resolution();
    test_q8_matvec_accuracy();
    test_analytical_gradients();
    test_hostile_spky_rejection();
    test_online_pangram_training_and_calibration();
    test_wasm_abi_end_to_end();
    bench_edge_latency();
    printf("\nALL SPARKY C11 TESTS PASSED!\n");
    return 0;
}
