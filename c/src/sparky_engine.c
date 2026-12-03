#if !defined(__wasm__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "sparky.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__wasm__)
#include <time.h>
#include <unistd.h>
#endif

static uint64_t now_us(void) {
#if defined(__wasm__)
    return 0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
#endif
}

/* Overflow-checked size_t arithmetic (essential for 32-bit wasm32) */
static bool checked_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool checked_add_sz(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline size_t blocks_for_cols(uint32_t cols) {
    return ((size_t)cols / 32u) + (((size_t)cols % 32u) != 0u ? 1u : 0u);
}

/* Deterministic SplitMix64 PRNG */
static uint64_t rng_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rng_uniform(uint64_t *state) {
    return (float)((rng_next(state) >> 11) * (1.0 / 9007199254740992.0));
}

static float rng_normal(uint64_t *state) {
    float u1 = rng_uniform(state);
    float u2 = rng_uniform(state);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static void trim_lower_copy(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    while (*src && isspace((unsigned char)*src)) src++;
    size_t len = strlen(src);
    while (len > 0 && isspace((unsigned char)src[len - 1])) len--;
    if (len >= cap) len = cap - 1;
    for (size_t i = 0; i < len; ++i) dst[i] = (char)tolower((unsigned char)src[i]);
    dst[len] = '\0';
}

static void trim_copy(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    while (*src && isspace((unsigned char)*src)) src++;
    size_t len = strlen(src);
    while (len > 0 && isspace((unsigned char)src[len - 1])) len--;
    if (len >= cap) len = cap - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static uint64_t fnv1a_update(uint64_t h, const char *s) {
    if (!s) return h;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t sparky_bucket_hash(const char *model, const char *provider, const char *thinking_mode) {
    char m[128], p[128], t[32];
    trim_copy(model, m, sizeof(m));
    trim_lower_copy(provider, p, sizeof(p));
    trim_lower_copy(thinking_mode, t, sizeof(t));
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_update(h, m[0] ? m : "unknown");
    h = fnv1a_update(h, "|");
    h = fnv1a_update(h, p[0] ? p : "unknown");
    h = fnv1a_update(h, "|");
    h = fnv1a_update(h, t[0] ? t : "auto");
    return h;
}

static bool is_bare_aggregator(const char *p) {
    return (strcmp(p, "openrouter") == 0 ||
            strcmp(p, "hf_router") == 0 ||
            strcmp(p, "aggregator") == 0);
}

static bool is_model_creator_org(const char *org) {
    return (strcmp(org, "deepseek") == 0 ||
            strcmp(org, "qwen") == 0 ||
            strcmp(org, "meta-llama") == 0 ||
            strcmp(org, "openai") == 0 ||
            strcmp(org, "anthropic") == 0 ||
            strcmp(org, "google") == 0 ||
            strcmp(org, "mistralai") == 0);
}

bool sparky_is_ambiguous_provider(const char *provider) {
    char p[128];
    trim_lower_copy(provider, p, sizeof(p));
    if (!p[0] || strcmp(p, "unknown") == 0) return true;
    const char *colon = strchr(p, ':');
    if (colon != NULL) {
        /* Require a non-empty sub-provider after ':' */
        const char *sub = colon + 1;
        while (*sub && isspace((unsigned char)*sub)) sub++;
        return (*sub == '\0');
    }
    return is_bare_aggregator(p);
}

void sparky_resolve_sub_provider(const char *provider, const char *upstream_model, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    char p[128];
    trim_lower_copy(provider, p, sizeof(p));
    if (!p[0]) {
        snprintf(out, out_cap, "unknown");
        return;
    }
    const char *colon = strchr(p, ':');
    if (colon != NULL) {
        /* Strip trailing empty colon e.g. "openrouter:" -> "openrouter" (remains ambiguous) */
        const char *sub = colon + 1;
        if (*sub == '\0') {
            size_t plen = (size_t)(colon - p);
            if (plen >= out_cap) plen = out_cap - 1;
            memcpy(out, p, plen);
            out[plen] = '\0';
            return;
        }
        snprintf(out, out_cap, "%s", p);
        return;
    }
    if (upstream_model && upstream_model[0] && is_bare_aggregator(p)) {
        char up[128];
        trim_lower_copy(upstream_model, up, sizeof(up));
        const char *slash = strchr(up, '/');
        if (slash && slash > up) {
            size_t sub_len = (size_t)(slash - up);
            char org[128];
            if (sub_len >= sizeof(org)) sub_len = sizeof(org) - 1;
            memcpy(org, up, sub_len);
            org[sub_len] = '\0';
            /* Do not mistake model creator org (e.g. "deepseek/deepseek-chat") for a hosting sub-provider */
            if (!is_model_creator_org(org)) {
                size_t max_sub = (out_cap > strlen(p) + 2u) ? (out_cap - strlen(p) - 2u) : 0u;
                if (sub_len > max_sub) sub_len = max_sub;
                snprintf(out, out_cap, "%s:%.*s", p, (int)sub_len, org);
                return;
            }
        }
    }
    snprintf(out, out_cap, "%s", p);
}

/* First half of the tokens, then the last half. Python tokenize_prompt and the worker use this split. */
static uint32_t clip_tokens_head_tail(const uint32_t *src, uint32_t n_src, uint32_t *dst, uint32_t max_n) {
    if (!src || !dst || n_src == 0 || max_n == 0) return 0;
    if (n_src <= max_n) {
        memcpy(dst, src, n_src * sizeof(uint32_t));
        return n_src;
    }
    uint32_t head = max_n / 2u;
    uint32_t tail = max_n - head;
    memcpy(dst, src, head * sizeof(uint32_t));
    memcpy(dst + head, src + (n_src - tail), tail * sizeof(uint32_t));
    return max_n;
}

typedef struct {
    float       *attn_norm; /* [D] */
    bool         attn_norm_unit;
    sparky_mat_t wq;        /* [D, D] */
    float       *bq;        /* [D], zero when the source model has no query bias */
    sparky_mat_t wk;        /* [KV*HD, D] */
    float       *bk;        /* [KV*HD] */
    sparky_mat_t wv;        /* [KV*HD, D] */
    float       *bv;        /* [KV*HD] */
    sparky_mat_t wo;        /* [D, D] */
    float       *ffn_norm;  /* [D] */
    bool         ffn_norm_unit;
    sparky_mat_t w_gate;    /* [FF, D] */
    sparky_mat_t w_up;      /* [FF, D] */
    sparky_mat_t w_down;    /* [D, FF] */
} sparky_layer_t;

#define SPARKY_TILE 4u

struct sparky_engine {
    sparky_config_t     cfg;
    sparky_mat_t        tok_embed;  /* [V, D] */
    sparky_layer_t     *layers;     /* [n_layers] */
    float              *final_norm; /* [D] */
    sparky_mat_t        lm_head;    /* [V, D] */
    sparky_router_mlp_t early_rt;
    sparky_router_mlp_t deep_rt;
    /* Early-token residual: h + W @ LayerNorm(h). Zero W leaves h unchanged. */
    float              *early_lm_ln_w; /* [D] */
    float              *early_lm_ln_b; /* [D] */
    sparky_mat_t        early_lm_proj; /* [D, D], always fp32 */
    sparky_lora_t       lm_lora;
    sparky_calibrator_t calib;

    /* Ring buffer for online continual training (omitted in inference-only WASM builds) */
#if !defined(SPARKY_INFERENCE_ONLY)
    sparky_obs_t        ring[SPARKY_RING_CAP];
    uint32_t            ring_head;
    uint32_t            ring_count;
    uint64_t            train_rng;
#endif

    /* Precomputed RoPE tables [max_seq_len * (HD / 2)] */
    float *rope_cos;
    float *rope_sin;

    /* Reusable scratch buffers (zero heap allocations during inference) */
    uint32_t *tok_clip; /* [max_seq_len] */
    float *x_cur;
    float *x_norm;
    float *q_buf;
    float *k_buf;
    float *v_buf;
    float *attn_out;
    float *attn_scores; /* [max_seq_len] */
    float *ff_gate;
    float *ff_up;
    float *ff_down;
    float *k_cache;     /* [n_layers, max_seq_len, kv_dim] */
    float *v_cache;     /* [n_layers, max_seq_len, kv_dim] */
    float *h_mid;       /* [max_seq_len, D] — saved after early_layer for zero-recompute Tap-2 resume */
    float *h_early;     /* [D] */
    float *h_early_lm;  /* [D] early residual output, before the final RMSNorm */
    float *h_deep;      /* [D] */
    float *logits;      /* [V] */
    float *probs;       /* [V] */
    float *rt_ln;       /* [D] */
    float *rt_h;        /* [router_hidden] */
    float *lora_tmp;    /* [lora_rank] */

    /* 4-token tiled GEMM scratch buffers (~few dozen KB, reused across layers) */
    float             *x_norm_tile;  /* [SPARKY_TILE, D] */
    float             *q_tile;       /* [SPARKY_TILE, D] */
    float             *attn_tile;    /* [SPARKY_TILE, D] */
    float             *ff_gate_tile; /* [SPARKY_TILE, FF] */
    float             *ff_up_tile;   /* [SPARKY_TILE, FF] */
    float             *ff_down_tile; /* [SPARKY_TILE, D] */
    sparky_q8_block_t *act_q8_tile;  /* [SPARKY_TILE, blocks_for_cols(max(D, FF))] */
    uint32_t           act_q8_bpr;

    sparky_stats_t stats;
};

static bool mat_byte_size_checked(uint32_t rows, uint32_t cols, uint32_t qmode, size_t *out) {
    size_t elem_bytes = 0, count = 0;
    if (qmode == SPARKY_QUANT_Q8_0) {
        size_t bpr = blocks_for_cols(cols);
        if (!checked_mul_sz(rows, bpr, &count)) return false;
        elem_bytes = sizeof(sparky_q8_block_t);
    } else if (qmode == SPARKY_QUANT_Q4_0) {
        size_t bpr = blocks_for_cols(cols);
        if (!checked_mul_sz(rows, bpr, &count)) return false;
        elem_bytes = sizeof(sparky_q4_block_t);
    } else {
        if (!checked_mul_sz(rows, cols, &count)) return false;
        elem_bytes = sizeof(float);
    }
    return checked_mul_sz(count, elem_bytes, out);
}

static size_t mat_byte_size(const sparky_mat_t *m) {
    size_t sz = 0;
    if (!mat_byte_size_checked(m->rows, m->cols, m->quant_mode, &sz)) return 0;
    return sz;
}

static bool mat_alloc(sparky_mat_t *m, uint32_t rows, uint32_t cols, uint32_t qmode) {
    memset(m, 0, sizeof(*m));
    m->rows = rows;
    m->cols = cols;
    m->quant_mode = qmode;
    if (rows == 0 || cols == 0) return false;
    size_t bytes = 0;
    if (!mat_byte_size_checked(rows, cols, qmode, &bytes) || bytes == 0) return false;
    if (qmode == SPARKY_QUANT_Q8_0) {
        size_t n_blk = bytes / sizeof(sparky_q8_block_t);
        m->q8 = (sparky_q8_block_t *)calloc(n_blk, sizeof(sparky_q8_block_t));
        return m->q8 != NULL;
    }
    if (qmode == SPARKY_QUANT_Q4_0) {
        size_t n_blk = bytes / sizeof(sparky_q4_block_t);
        m->q4 = (sparky_q4_block_t *)calloc(n_blk, sizeof(sparky_q4_block_t));
        return m->q4 != NULL;
    }
    size_t n_f = bytes / sizeof(float);
    m->f32 = (float *)calloc(n_f, sizeof(float));
    return m->f32 != NULL;
}

static void mat_free(sparky_mat_t *m) {
    free(m->f32);
    free(m->q8);
    free(m->q4);
    memset(m, 0, sizeof(*m));
}

static bool mat_fill_random(sparky_mat_t *m, uint64_t *rng, float scale) {
    size_t n = (size_t)m->rows * m->cols;
    if (m->quant_mode == SPARKY_QUANT_FP32) {
        for (size_t i = 0; i < n; ++i) m->f32[i] = rng_normal(rng) * scale;
        return true;
    }
    float *tmp = (float *)malloc((size_t)m->cols * sizeof(float));
    if (!tmp) return false;
    size_t bpr = blocks_for_cols(m->cols);
    for (uint32_t r = 0; r < m->rows; ++r) {
        for (uint32_t c = 0; c < m->cols; ++c) tmp[c] = rng_normal(rng) * scale;
        if (m->quant_mode == SPARKY_QUANT_Q8_0) {
            sparky_q8_0_quantize(tmp, m->q8 + (size_t)r * bpr, m->cols);
        } else {
            sparky_q4_0_quantize(tmp, m->q4 + (size_t)r * bpr, m->cols);
        }
    }
    free(tmp);
    return true;
}

static bool is_unit_vec(const float *v, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (v[i] != 1.0f) return false;
    }
    return true;
}

static bool router_alloc(sparky_router_mlp_t *rt, uint32_t d, uint32_t h) {
    memset(rt, 0, sizeof(*rt));
    size_t hd = 0, h3 = 0, dummy = 0;
    if (!checked_mul_sz(h, d, &hd) || !checked_mul_sz(hd, sizeof(float), &dummy)) return false;
    if (!checked_mul_sz(3u, h, &h3) || !checked_mul_sz(h3, sizeof(float), &dummy)) return false;

    rt->d_model = d;
    rt->hidden = h;
    rt->ln_w = (float *)calloc(d, sizeof(float));
    rt->ln_b = (float *)calloc(d, sizeof(float));
    rt->w1   = (float *)calloc(hd, sizeof(float));
    rt->b1   = (float *)calloc(h, sizeof(float));
    rt->w2   = (float *)calloc(h3, sizeof(float));
    rt->b2   = (float *)calloc(3, sizeof(float));
#if !defined(SPARKY_INFERENCE_ONLY)
    rt->m_w1 = (float *)calloc(hd, sizeof(float));
    rt->v_w1 = (float *)calloc(hd, sizeof(float));
    rt->m_b1 = (float *)calloc(h, sizeof(float));
    rt->v_b1 = (float *)calloc(h, sizeof(float));
    rt->m_w2 = (float *)calloc(h3, sizeof(float));
    rt->v_w2 = (float *)calloc(h3, sizeof(float));
    rt->m_b2 = (float *)calloc(3, sizeof(float));
    rt->v_b2 = (float *)calloc(3, sizeof(float));
    if (!rt->m_w1 || !rt->v_w1 || !rt->m_b1 || !rt->v_b1 ||
        !rt->m_w2 || !rt->v_w2 || !rt->m_b2 || !rt->v_b2) {
        return false;
    }
#endif
    if (!rt->ln_w || !rt->ln_b || !rt->w1 || !rt->b1 || !rt->w2 || !rt->b2) {
        return false;
    }
    for (uint32_t i = 0; i < d; ++i) rt->ln_w[i] = 1.0f;
    return true;
}

static void router_free(sparky_router_mlp_t *rt) {
    free(rt->ln_w); free(rt->ln_b);
    free(rt->w1);   free(rt->b1);
    free(rt->w2);   free(rt->b2);
    free(rt->m_w1); free(rt->v_w1); free(rt->m_b1); free(rt->v_b1);
    free(rt->m_w2); free(rt->v_w2); free(rt->m_b2); free(rt->v_b2);
    memset(rt, 0, sizeof(*rt));
}

static bool lora_alloc(sparky_lora_t *lo, uint32_t d_in, uint32_t d_out, uint32_t rank, uint64_t *rng) {
    memset(lo, 0, sizeof(*lo));
    lo->d_in = d_in;
    lo->d_out = d_out;
    lo->rank = rank;
    lo->alpha = (float)rank * 2.0f;
    if (rank == 0) return true;
    size_t nA = 0, nB = 0, dummy = 0;
    if (!checked_mul_sz(rank, d_in, &nA) || !checked_mul_sz(nA, sizeof(float), &dummy)) return false;
    if (!checked_mul_sz(d_out, rank, &nB) || !checked_mul_sz(nB, sizeof(float), &dummy)) return false;

    lo->A   = (float *)calloc(nA, sizeof(float));
    lo->B   = (float *)calloc(nB, sizeof(float));
#if !defined(SPARKY_INFERENCE_ONLY)
    lo->m_A = (float *)calloc(nA, sizeof(float));
    lo->v_A = (float *)calloc(nA, sizeof(float));
    lo->m_B = (float *)calloc(nB, sizeof(float));
    lo->v_B = (float *)calloc(nB, sizeof(float));
    if (!lo->m_A || !lo->v_A || !lo->m_B || !lo->v_B) return false;
#endif
    if (!lo->A || !lo->B) return false;
    if (rng) {
        float sc = 1.0f / sqrtf((float)d_in);
        for (size_t i = 0; i < nA; ++i) lo->A[i] = rng_normal(rng) * sc;
        /* B starts at 0 so initial LoRA delta is exact 0 while gradient flows on step 1 */
    }
    return true;
}

static void lora_free(sparky_lora_t *lo) {
    free(lo->A); free(lo->B);
    free(lo->m_A); free(lo->v_A);
    free(lo->m_B); free(lo->v_B);
    memset(lo, 0, sizeof(*lo));
}

static bool validate_config(const sparky_config_t *c) {
    if (!c) return false;
    if (c->d_model == 0 || c->d_model > SPARKY_MAX_D_MODEL) return false;
    if (c->d_ff == 0 || c->d_ff > SPARKY_MAX_D_FF) return false;
    if (c->n_layers == 0 || c->n_layers > SPARKY_MAX_LAYERS) return false;
    if (c->vocab_size == 0 || c->vocab_size > SPARKY_MAX_VOCAB) return false;
    if (c->vocab_out > SPARKY_MAX_VOCAB) return false;
    if (c->lora_rank > SPARKY_MAX_LORA_RANK) return false;
    if (c->n_heads == 0 || c->n_kv_heads == 0 || c->n_heads < c->n_kv_heads) return false;
    if ((c->d_model % c->n_heads) != 0 || (c->n_heads % c->n_kv_heads) != 0) return false;
    if ((c->d_model / c->n_heads) % 2u != 0) return false; /* RoPE requires even head_dim */
    if (c->early_layer >= c->n_layers) return false;
    if (c->max_seq_len == 0 || c->max_seq_len > SPARKY_MAX_SEQ_LEN) return false;
    if (c->router_hidden == 0 || c->router_hidden > SPARKY_MAX_ROUTER_HIDDEN) return false;
    if (c->quant_mode != SPARKY_QUANT_FP32 && c->quant_mode != SPARKY_QUANT_Q8_0 && c->quant_mode != SPARKY_QUANT_Q4_0) return false;
    if (c->rope_theta != 0.0f && (!isfinite(c->rope_theta) || c->rope_theta < 10.0f || c->rope_theta > 1e9f)) {
        return false;
    }
    if (c->rms_norm_eps != 0.0f && (!isfinite(c->rms_norm_eps) || c->rms_norm_eps < 1e-12f || c->rms_norm_eps > 1e-2f)) {
        return false;
    }
    return true;
}

static sparky_engine_t *engine_alloc_skeleton(const sparky_config_t *cfg, uint64_t *rng) {
    if (!validate_config(cfg)) return NULL;
    sparky_engine_t *e = (sparky_engine_t *)calloc(1, sizeof(sparky_engine_t));
    if (!e) return NULL;
    e->cfg = *cfg;
    if (e->cfg.vocab_out == 0) e->cfg.vocab_out = e->cfg.vocab_size;
    if (e->cfg.rope_theta <= 0.0f) e->cfg.rope_theta = 10000.0f;
    if (e->cfg.rms_norm_eps <= 0.0f) e->cfg.rms_norm_eps = 1e-6f;
#if !defined(SPARKY_INFERENCE_ONLY)
    e->train_rng = 0x9e3779b97f4a7c15ull;
#endif

    uint32_t D = e->cfg.d_model, FF = e->cfg.d_ff, L = e->cfg.n_layers;
    uint32_t H = e->cfg.n_heads, KV = e->cfg.n_kv_heads;
    uint32_t V_in = e->cfg.vocab_size, V_out = e->cfg.vocab_out;
    uint32_t HD = D / H, kv_dim = KV * HD, half_hd = HD / 2u;

    /* Overflow-checked cache/table sizes */
    size_t kv_elems = 0, kv_tmp = 0, kv_bytes = 0, hmid_elems = 0, hmid_bytes = 0, rope_elems = 0;
    if (!checked_mul_sz(L, e->cfg.max_seq_len, &kv_tmp) ||
        !checked_mul_sz(kv_tmp, kv_dim, &kv_elems) ||
        !checked_mul_sz(kv_elems, sizeof(float), &kv_bytes) ||
        !checked_mul_sz(e->cfg.max_seq_len, D, &hmid_elems) ||
        !checked_mul_sz(hmid_elems, sizeof(float), &hmid_bytes) ||
        !checked_mul_sz(e->cfg.max_seq_len, half_hd, &rope_elems)) {
        goto fail;
    }

    if (!mat_alloc(&e->tok_embed, V_in, D, e->cfg.quant_mode)) goto fail;
    e->layers = (sparky_layer_t *)calloc(L, sizeof(sparky_layer_t));
    if (!e->layers) goto fail;
    for (uint32_t l = 0; l < L; ++l) {
        sparky_layer_t *ly = &e->layers[l];
        ly->attn_norm = (float *)calloc(D, sizeof(float));
        ly->ffn_norm  = (float *)calloc(D, sizeof(float));
        ly->bq = (float *)calloc(D, sizeof(float));
        ly->bk = (float *)calloc(kv_dim, sizeof(float));
        ly->bv = (float *)calloc(kv_dim, sizeof(float));
        if (!ly->attn_norm || !ly->ffn_norm || !ly->bq || !ly->bk || !ly->bv) goto fail;
        for (uint32_t i = 0; i < D; ++i) { ly->attn_norm[i] = 1.0f; ly->ffn_norm[i] = 1.0f; }
        ly->attn_norm_unit = true;
        ly->ffn_norm_unit  = true;
        if (!mat_alloc(&ly->wq, D, D, e->cfg.quant_mode) ||
            !mat_alloc(&ly->wk, kv_dim, D, e->cfg.quant_mode) ||
            !mat_alloc(&ly->wv, kv_dim, D, e->cfg.quant_mode) ||
            !mat_alloc(&ly->wo, D, D, e->cfg.quant_mode) ||
            !mat_alloc(&ly->w_gate, FF, D, e->cfg.quant_mode) ||
            !mat_alloc(&ly->w_up, FF, D, e->cfg.quant_mode) ||
            !mat_alloc(&ly->w_down, D, FF, e->cfg.quant_mode)) {
            goto fail;
        }
    }
    e->final_norm = (float *)calloc(D, sizeof(float));
    if (!e->final_norm) goto fail;
    for (uint32_t i = 0; i < D; ++i) e->final_norm[i] = 1.0f;
    if (!mat_alloc(&e->lm_head, V_out, D, e->cfg.quant_mode)) goto fail;
    if (!router_alloc(&e->early_rt, D, e->cfg.router_hidden)) goto fail;
    if (!router_alloc(&e->deep_rt, D, e->cfg.router_hidden)) goto fail;
    e->early_lm_ln_w = (float *)calloc(D, sizeof(float));
    e->early_lm_ln_b = (float *)calloc(D, sizeof(float));
    if (!e->early_lm_ln_w || !e->early_lm_ln_b) goto fail;
    for (uint32_t i = 0; i < D; ++i) e->early_lm_ln_w[i] = 1.0f;
    if (!mat_alloc(&e->early_lm_proj, D, D, SPARKY_QUANT_FP32)) goto fail;
    if (!lora_alloc(&e->lm_lora, D, V_out, e->cfg.lora_rank, rng)) goto fail;

    /* Precompute NeoX RoPE cos/sin tables once */
    e->rope_cos = (float *)malloc(rope_elems * sizeof(float));
    e->rope_sin = (float *)malloc(rope_elems * sizeof(float));
    if (!e->rope_cos || !e->rope_sin) goto fail;
    for (uint32_t i = 0; i < half_hd; ++i) {
        double freq = 1.0 / pow((double)e->cfg.rope_theta, (double)(2u * i) / (double)HD);
        for (uint32_t pos = 0; pos < e->cfg.max_seq_len; ++pos) {
            double ang = (double)pos * freq;
            e->rope_cos[(size_t)pos * half_hd + i] = (float)cos(ang);
            e->rope_sin[(size_t)pos * half_hd + i] = (float)sin(ang);
        }
    }

    e->tok_clip    = (uint32_t *)calloc(e->cfg.max_seq_len, sizeof(uint32_t));
    e->x_cur       = (float *)calloc(D, sizeof(float));
    e->x_norm      = (float *)calloc(D, sizeof(float));
    e->q_buf       = (float *)calloc(D, sizeof(float));
    e->k_buf       = (float *)calloc(kv_dim, sizeof(float));
    e->v_buf       = (float *)calloc(kv_dim, sizeof(float));
    e->attn_out    = (float *)calloc(D, sizeof(float));
    e->attn_scores = (float *)calloc(e->cfg.max_seq_len, sizeof(float));
    e->ff_gate     = (float *)calloc(FF, sizeof(float));
    e->ff_up       = (float *)calloc(FF, sizeof(float));
    e->ff_down     = (float *)calloc(D, sizeof(float));
    e->k_cache     = (float *)calloc(kv_elems, sizeof(float));
    e->v_cache     = (float *)calloc(kv_elems, sizeof(float));
    e->h_mid       = (float *)calloc(hmid_elems, sizeof(float));
    e->h_early     = (float *)calloc(D, sizeof(float));
    e->h_early_lm  = (float *)calloc(D, sizeof(float));
    e->h_deep      = (float *)calloc(D, sizeof(float));
    e->logits      = (float *)calloc(V_out, sizeof(float));
    e->probs       = (float *)calloc(V_out, sizeof(float));
    e->rt_ln       = (float *)calloc(D, sizeof(float));
    e->rt_h        = (float *)calloc(e->cfg.router_hidden, sizeof(float));
    e->lora_tmp    = (float *)calloc(e->cfg.lora_rank > 0 ? e->cfg.lora_rank : 1u, sizeof(float));

    uint32_t max_dim = (D > FF) ? D : FF;
    e->act_q8_bpr   = (uint32_t)blocks_for_cols(max_dim);
    e->x_norm_tile  = (float *)calloc((size_t)SPARKY_TILE * D, sizeof(float));
    e->q_tile       = (float *)calloc((size_t)SPARKY_TILE * D, sizeof(float));
    e->attn_tile    = (float *)calloc((size_t)SPARKY_TILE * D, sizeof(float));
    e->ff_gate_tile = (float *)calloc((size_t)SPARKY_TILE * FF, sizeof(float));
    e->ff_up_tile   = (float *)calloc((size_t)SPARKY_TILE * FF, sizeof(float));
    e->ff_down_tile = (float *)calloc((size_t)SPARKY_TILE * D, sizeof(float));
    e->act_q8_tile  = (sparky_q8_block_t *)calloc((size_t)SPARKY_TILE * e->act_q8_bpr, sizeof(sparky_q8_block_t));

    if (!e->tok_clip || !e->x_cur || !e->x_norm || !e->q_buf || !e->k_buf || !e->v_buf || !e->attn_out ||
        !e->attn_scores || !e->ff_gate || !e->ff_up || !e->ff_down || !e->k_cache || !e->v_cache ||
        !e->h_mid || !e->h_early || !e->h_early_lm || !e->h_deep || !e->logits || !e->probs || !e->rt_ln || !e->rt_h || !e->lora_tmp ||
        !e->x_norm_tile || !e->q_tile || !e->attn_tile || !e->ff_gate_tile || !e->ff_up_tile || !e->ff_down_tile || !e->act_q8_tile) {
        goto fail;
    }

    e->calib.tau_tool_abstain_early = 1.01f;
    return e;

fail:
    sparky_destroy(e);
    return NULL;
}

sparky_engine_t *sparky_create_random(const sparky_config_t *cfg, uint64_t seed) {
    uint64_t rng = seed ? seed : 0x51a4e7ULL;
    sparky_engine_t *e = engine_alloc_skeleton(cfg, &rng);
    if (!e) return NULL;
    float sc = 1.0f / sqrtf((float)cfg->d_model);
    if (!mat_fill_random(&e->tok_embed, &rng, sc * 0.5f)) goto fail;
    for (uint32_t l = 0; l < cfg->n_layers; ++l) {
        sparky_layer_t *ly = &e->layers[l];
        if (!mat_fill_random(&ly->wq, &rng, sc * 0.25f) ||
            !mat_fill_random(&ly->wk, &rng, sc * 0.25f) ||
            !mat_fill_random(&ly->wv, &rng, sc * 0.25f) ||
            !mat_fill_random(&ly->wo, &rng, sc * 0.25f) ||
            !mat_fill_random(&ly->w_gate, &rng, sc * 0.25f) ||
            !mat_fill_random(&ly->w_up, &rng, sc * 0.25f) ||
            !mat_fill_random(&ly->w_down, &rng, 1.0f / sqrtf((float)cfg->d_ff) * 0.25f)) {
            goto fail;
        }
    }
    if (!mat_fill_random(&e->lm_head, &rng, sc * 0.5f)) goto fail;

    float rsc1 = 1.0f / sqrtf((float)cfg->d_model);
    float rsc2 = 1.0f / sqrtf((float)cfg->router_hidden);
    for (size_t i = 0; i < (size_t)cfg->router_hidden * cfg->d_model; ++i) {
        e->early_rt.w1[i] = rng_normal(&rng) * rsc1 * 0.3f;
        e->deep_rt.w1[i]  = rng_normal(&rng) * rsc1 * 0.3f;
    }
    for (size_t i = 0; i < (size_t)3u * cfg->router_hidden; ++i) {
        e->early_rt.w2[i] = rng_normal(&rng) * rsc2 * 0.3f;
        e->deep_rt.w2[i]  = rng_normal(&rng) * rsc2 * 0.3f;
    }
    return e;
fail:
    sparky_destroy(e);
    return NULL;
}

void sparky_destroy(sparky_engine_t *e) {
    if (!e) return;
    mat_free(&e->tok_embed);
    if (e->layers) {
        for (uint32_t l = 0; l < e->cfg.n_layers; ++l) {
            free(e->layers[l].attn_norm);
            free(e->layers[l].ffn_norm);
            free(e->layers[l].bq);
            free(e->layers[l].bk);
            free(e->layers[l].bv);
            mat_free(&e->layers[l].wq);
            mat_free(&e->layers[l].wk);
            mat_free(&e->layers[l].wv);
            mat_free(&e->layers[l].wo);
            mat_free(&e->layers[l].w_gate);
            mat_free(&e->layers[l].w_up);
            mat_free(&e->layers[l].w_down);
        }
        free(e->layers);
    }
    free(e->final_norm);
    mat_free(&e->lm_head);
    router_free(&e->early_rt);
    router_free(&e->deep_rt);
    free(e->early_lm_ln_w);
    free(e->early_lm_ln_b);
    mat_free(&e->early_lm_proj);
    lora_free(&e->lm_lora);
    free(e->rope_cos); free(e->rope_sin); free(e->tok_clip);
    free(e->x_cur); free(e->x_norm); free(e->q_buf); free(e->k_buf); free(e->v_buf);
    free(e->attn_out); free(e->attn_scores); free(e->ff_gate); free(e->ff_up); free(e->ff_down);
    free(e->k_cache); free(e->v_cache); free(e->h_mid); free(e->h_early); free(e->h_early_lm); free(e->h_deep);
    free(e->logits); free(e->probs); free(e->rt_ln); free(e->rt_h); free(e->lora_tmp);
    free(e->x_norm_tile); free(e->q_tile); free(e->attn_tile);
    free(e->ff_gate_tile); free(e->ff_up_tile); free(e->ff_down_tile); free(e->act_q8_tile);
    free(e);
}

/* ---- Precomputed NeoX Half-Split RoPE (matches HF Qwen2.5 / Llama / DeepSeek) ---- */
static void rope_apply_neox(const sparky_engine_t *e, float *vec, uint32_t n_heads, uint32_t hd, uint32_t pos) {
    uint32_t half = hd / 2u;
    const float *cs = e->rope_cos + (size_t)pos * half;
    const float *sn = e->rope_sin + (size_t)pos * half;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *v = vec + (size_t)h * hd;
        for (uint32_t i = 0; i < half; ++i) {
            float v0 = v[i];
            float v1 = v[i + half];
            v[i]        = v0 * cs[i] - v1 * sn[i];
            v[i + half] = v0 * sn[i] + v1 * cs[i];
        }
    }
}

static void embed_lookup(const sparky_mat_t *E, uint32_t tok_id, float *out) {
    uint32_t id = (tok_id < E->rows) ? tok_id : 0u;
    if (E->quant_mode == SPARKY_QUANT_FP32) {
        memcpy(out, E->f32 + (size_t)id * E->cols, (size_t)E->cols * sizeof(float));
    } else if (E->quant_mode == SPARKY_QUANT_Q8_0) {
        size_t bpr = blocks_for_cols(E->cols);
        const sparky_q8_block_t *row = E->q8 + (size_t)id * bpr;
        for (size_t b = 0; b < bpr; ++b) {
            uint32_t base = (uint32_t)(b * 32u);
            uint32_t rem = (base + 32u <= E->cols) ? 32u : (E->cols - base);
            float sc = row[b].scale;
            for (uint32_t j = 0; j < rem; ++j) out[base + j] = sc * (float)row[b].qs[j];
        }
    } else {
        size_t bpr = blocks_for_cols(E->cols);
        const sparky_q4_block_t *row = E->q4 + (size_t)id * bpr;
        for (size_t b = 0; b < bpr; ++b) {
            uint32_t base = (uint32_t)(b * 32u);
            uint32_t rem = (base + 32u <= E->cols) ? 32u : (E->cols - base);
            float sc = row[b].scale;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint8_t byte = row[b].qs[j];
                if (j < rem) out[base + j] = sc * (float)((int)(byte & 0x0Fu) - 8);
                if (j + 16u < rem) out[base + j + 16u] = sc * (float)((int)(byte >> 4) - 8);
            }
        }
    }
}

/*
 * Layer-outer 4-token tiled forward pass:
 *   - Streams each layer's weight matrix n_toks/4 times instead of n_toks times (4x less weight BW)
 *   - Fuses activation Q8_0 quantization across Q/K/V and Gate/Up projections
 *   - Uses integer SIMD128/NEON GEMM for Q8_0 and Q4_0 weights
 *   - Updates `e->h_mid[n_toks, D]` in-place so Tap-2 resumes with zero copies
 */
static void run_layer_range(sparky_engine_t *e, const uint32_t *tokens, uint32_t n_toks, uint32_t l_start, uint32_t l_end) {
    if (n_toks == 0) return;
    uint32_t D = e->cfg.d_model, FF = e->cfg.d_ff;
    uint32_t H = e->cfg.n_heads, KV = e->cfg.n_kv_heads;
    uint32_t HD = D / H, kv_dim = KV * HD, group = H / KV;
    float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    bool use_q_act = (e->cfg.quant_mode != SPARKY_QUANT_FP32);

    if (l_start == 0) {
        for (uint32_t pos = 0; pos < n_toks; ++pos) {
            embed_lookup(&e->tok_embed, tokens[pos], e->h_mid + (size_t)pos * D);
        }
    }

    for (uint32_t l = l_start; l < l_end; ++l) {
        const sparky_layer_t *ly = &e->layers[l];
        float *k_layer = e->k_cache + (size_t)l * e->cfg.max_seq_len * kv_dim;
        float *v_layer = e->v_cache + (size_t)l * e->cfg.max_seq_len * kv_dim;

        for (uint32_t pos = 0; pos < n_toks; pos += SPARKY_TILE) {
            uint32_t T = (pos + SPARKY_TILE <= n_toks) ? SPARKY_TILE : (n_toks - pos);

            /* 1. Pre-attention RMSNorm + fused QKV activation quantization */
            for (uint32_t t = 0; t < T; ++t) {
                const float *xin = e->h_mid + (size_t)(pos + t) * D;
                float *xn = e->x_norm_tile + (size_t)t * D;
                if (ly->attn_norm_unit) {
                    sparky_rmsnorm_unit(xin, xn, D, e->cfg.rms_norm_eps);
                } else {
                    sparky_rmsnorm(xin, ly->attn_norm, xn, D, e->cfg.rms_norm_eps);
                }
                if (use_q_act) {
                    sparky_q8_0_quantize(xn, e->act_q8_tile + (size_t)t * e->act_q8_bpr, D);
                }
            }

            /* 2. Tiled Q, K, V projections (K, V written directly into KV cache) */
            float *k_dst = k_layer + (size_t)pos * kv_dim;
            float *v_dst = v_layer + (size_t)pos * kv_dim;
            if (use_q_act) {
                sparky_gemm_q8_act_tile(&ly->wq, e->act_q8_tile, e->act_q8_bpr, T, e->q_tile, D);
                sparky_gemm_q8_act_tile(&ly->wk, e->act_q8_tile, e->act_q8_bpr, T, k_dst, kv_dim);
                sparky_gemm_q8_act_tile(&ly->wv, e->act_q8_tile, e->act_q8_bpr, T, v_dst, kv_dim);
            } else {
                sparky_gemm_f32_tile(&ly->wq, e->x_norm_tile, D, T, e->q_tile, D);
                sparky_gemm_f32_tile(&ly->wk, e->x_norm_tile, D, T, k_dst, kv_dim);
                sparky_gemm_f32_tile(&ly->wv, e->x_norm_tile, D, T, v_dst, kv_dim);
            }

            /* 3. QKV bias + NeoX RoPE + Causal GQA Attention */
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t p = pos + t;
                float *qp = e->q_tile + (size_t)t * D;
                float *kp = k_layer + (size_t)p * kv_dim;
                float *vp = v_layer + (size_t)p * kv_dim;
                for (uint32_t i = 0; i < D; ++i) qp[i] += ly->bq[i];
                for (uint32_t i = 0; i < kv_dim; ++i) {
                    kp[i] += ly->bk[i];
                    vp[i] += ly->bv[i];
                }
                rope_apply_neox(e, qp, H, HD, p);
                rope_apply_neox(e, kp, KV, HD, p);
            }

            memset(e->attn_tile, 0, (size_t)T * D * sizeof(float));
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t p = pos + t;
                const float *qp = e->q_tile + (size_t)t * D;
                float *ao = e->attn_tile + (size_t)t * D;
                for (uint32_t h = 0; h < H; ++h) {
                    uint32_t kvh = h / group;
                    const float *qh = qp + (size_t)h * HD;
                    for (uint32_t s = 0; s <= p; ++s) {
                        const float *kt = k_layer + (size_t)s * kv_dim + (size_t)kvh * HD;
                        e->attn_scores[s] = sparky_dot_f32(qh, kt, HD) * inv_sqrt_hd;
                    }
                    sparky_softmax(e->attn_scores, e->attn_scores, p + 1u);
                    float *oh = ao + (size_t)h * HD;
                    for (uint32_t s = 0; s <= p; ++s) {
                        const float *vt = v_layer + (size_t)s * kv_dim + (size_t)kvh * HD;
                        sparky_axpy_f32(oh, vt, e->attn_scores[s], HD);
                    }
                }
            }

            /* 4. Tiled Wo output projection + residual add */
            if (use_q_act) {
                for (uint32_t t = 0; t < T; ++t) {
                    sparky_q8_0_quantize(e->attn_tile + (size_t)t * D, e->act_q8_tile + (size_t)t * e->act_q8_bpr, D);
                }
                sparky_gemm_q8_act_tile(&ly->wo, e->act_q8_tile, e->act_q8_bpr, T, e->ff_down_tile, D);
            } else {
                sparky_gemm_f32_tile(&ly->wo, e->attn_tile, D, T, e->ff_down_tile, D);
            }
            for (uint32_t t = 0; t < T; ++t) {
                float *xh = e->h_mid + (size_t)(pos + t) * D;
                const float *do_t = e->ff_down_tile + (size_t)t * D;
                for (uint32_t i = 0; i < D; ++i) xh[i] += do_t[i];
            }

            /* 5. Pre-FFN RMSNorm + fused Gate/Up activation quantization */
            for (uint32_t t = 0; t < T; ++t) {
                const float *xin = e->h_mid + (size_t)(pos + t) * D;
                float *xn = e->x_norm_tile + (size_t)t * D;
                if (ly->ffn_norm_unit) {
                    sparky_rmsnorm_unit(xin, xn, D, e->cfg.rms_norm_eps);
                } else {
                    sparky_rmsnorm(xin, ly->ffn_norm, xn, D, e->cfg.rms_norm_eps);
                }
                if (use_q_act) {
                    sparky_q8_0_quantize(xn, e->act_q8_tile + (size_t)t * e->act_q8_bpr, D);
                }
            }

            /* 6. Tiled SwiGLU (W_gate, W_up -> SiLU(gate)*up -> W_down + residual) */
            if (use_q_act) {
                sparky_gemm_q8_act_tile(&ly->w_gate, e->act_q8_tile, e->act_q8_bpr, T, e->ff_gate_tile, FF);
                sparky_gemm_q8_act_tile(&ly->w_up,   e->act_q8_tile, e->act_q8_bpr, T, e->ff_up_tile,   FF);
            } else {
                sparky_gemm_f32_tile(&ly->w_gate, e->x_norm_tile, D, T, e->ff_gate_tile, FF);
                sparky_gemm_f32_tile(&ly->w_up,   e->x_norm_tile, D, T, e->ff_up_tile,   FF);
            }
            for (uint32_t t = 0; t < T; ++t) {
                float *gt = e->ff_gate_tile + (size_t)t * FF;
                const float *ut = e->ff_up_tile + (size_t)t * FF;
                for (uint32_t i = 0; i < FF; ++i) {
                    float g = gt[i];
                    float sig = 1.0f / (1.0f + expf(-g));
                    gt[i] = (g * sig) * ut[i];
                }
                if (use_q_act) {
                    sparky_q8_0_quantize(gt, e->act_q8_tile + (size_t)t * e->act_q8_bpr, FF);
                }
            }
            if (use_q_act) {
                sparky_gemm_q8_act_tile(&ly->w_down, e->act_q8_tile, e->act_q8_bpr, T, e->ff_down_tile, D);
            } else {
                sparky_gemm_f32_tile(&ly->w_down, e->ff_gate_tile, FF, T, e->ff_down_tile, D);
            }
            for (uint32_t t = 0; t < T; ++t) {
                float *xh = e->h_mid + (size_t)(pos + t) * D;
                const float *do_t = e->ff_down_tile + (size_t)t * D;
                for (uint32_t i = 0; i < D; ++i) xh[i] += do_t[i];
            }
        }
    }

    memcpy(e->x_cur, e->h_mid + (size_t)(n_toks - 1u) * D, (size_t)D * sizeof(float));
}

#if !defined(SPARKY_INFERENCE_ONLY)
static void forward_both_taps(sparky_engine_t *e, const uint32_t *tokens, uint32_t n_toks) {
    if (n_toks == 0) return;
    uint32_t n = clip_tokens_head_tail(tokens, n_toks, e->tok_clip, e->cfg.max_seq_len);
    run_layer_range(e, e->tok_clip, n, 0, e->cfg.early_layer + 1u);
    memcpy(e->h_early, e->x_cur, (size_t)e->cfg.d_model * sizeof(float));
    if (e->cfg.early_layer + 1u < e->cfg.n_layers) {
        run_layer_range(e, e->tok_clip, n, e->cfg.early_layer + 1u, e->cfg.n_layers);
    }
    sparky_rmsnorm(e->x_cur, e->final_norm, e->h_deep, e->cfg.d_model, e->cfg.rms_norm_eps);
}
#endif

/* h_out = h + proj(LayerNorm(h)). A zero projection leaves the early hidden state unchanged. */
static void early_token_hidden(sparky_engine_t *e, const float *h, float *h_out) {
    uint32_t D = e->cfg.d_model;
    sparky_layernorm(h, e->early_lm_ln_w, e->early_lm_ln_b, e->rt_ln, D, 1e-5f);
    sparky_matvec(&e->early_lm_proj, e->rt_ln, h_out);
    for (uint32_t i = 0; i < D; ++i) h_out[i] += h[i];
}

static void router_forward(const sparky_router_mlp_t *rt, const float *h, float *ln_buf, float *hid_buf, float out_logits[3]) {
    uint32_t D = rt->d_model, H = rt->hidden;
    sparky_layernorm(h, rt->ln_w, rt->ln_b, ln_buf, D, 1e-5f);
    for (uint32_t j = 0; j < H; ++j) {
        float s = rt->b1[j] + sparky_dot_f32(rt->w1 + (size_t)j * D, ln_buf, D);
        float sig = 1.0f / (1.0f + expf(-s));
        hid_buf[j] = s * sig;
    }
    for (uint32_t c = 0; c < 3; ++c) {
        out_logits[c] = rt->b2[c] + sparky_dot_f32(rt->w2 + (size_t)c * H, hid_buf, H);
    }
}

static void lm_head_with_lora(sparky_engine_t *e, const float *h, float *logits_out) {
    sparky_matvec(&e->lm_head, h, logits_out);
    const sparky_lora_t *lo = &e->lm_lora;
    if (lo->rank == 0) return;
    float sc = lo->alpha / (float)lo->rank;
    for (uint32_t r = 0; r < lo->rank; ++r) {
        e->lora_tmp[r] = sparky_dot_f32(lo->A + (size_t)r * lo->d_in, h, lo->d_in) * sc;
    }
    for (uint32_t v = 0; v < lo->d_out; ++v) {
        logits_out[v] += sparky_dot_f32(lo->B + (size_t)v * lo->rank, e->lora_tmp, lo->rank);
    }
}

static void top2_and_p1(const float *logits, float *probs, uint32_t V, uint32_t *out_tok, float *out_p1, float *out_margin) {
    sparky_softmax(logits, probs, V);
    uint32_t best_i = 0;
    float best_v = logits[0];
    float second_v = -1e30f;
    for (uint32_t i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            second_v = best_v;
            best_v = logits[i];
            best_i = i;
        } else if (logits[i] > second_v) {
            second_v = logits[i];
        }
    }
    *out_tok = best_i;
    *out_p1 = probs[best_i];
    *out_margin = (V > 1) ? (best_v - second_v) : 10.0f;
}

static void make_platt_features(
    const float rt[3],
    float p1,
    float margin,
    bool has_tools,
    const sparky_req_meta_t *meta,
    float x[SPARKY_PLATT_DIM]
) {
    float p1c = isfinite(p1) ? p1 : 0.0f;
    if (p1c < 1e-6f) p1c = 1e-6f;
    if (p1c > 1.0f - 1e-6f) p1c = 1.0f - 1e-6f;
    x[0] = isfinite(rt[0]) ? rt[0] : 0.0f;
    x[1] = isfinite(rt[1]) ? rt[1] : 0.0f;
    x[2] = isfinite(rt[2]) ? rt[2] : 0.0f;
    x[3] = logf(p1c);
    x[4] = logf(1.0f - p1c);
    x[5] = isfinite(margin) ? margin : 0.0f;
    x[6] = has_tools ? 1.0f : 0.0f;
    if (meta != NULL) {
        uint32_t nm = meta->n_msgs;
        uint8_t lr = meta->last_role;
        x[7]  = (nm > 0u && nm <= 2u && lr == SPARKY_ROLE_USER) ? 1.0f : 0.0f;
        x[8]  = (nm > 0u) ? logf(1.0f + (float)(nm > 4096u ? 4096u : nm)) : 0.0f;
        x[9]  = (lr == SPARKY_ROLE_USER) ? 1.0f : 0.0f;
        x[10] = (lr == SPARKY_ROLE_TOOL) ? 1.0f : 0.0f;
        x[11] = meta->has_json_schema ? 1.0f : 0.0f;
        x[12] = meta->temp_le_01 ? 1.0f : 0.0f;
    } else {
        x[7] = 0.0f;
        x[8] = 0.0f;
        x[9] = 0.0f;
        x[10] = 0.0f;
        x[11] = 0.0f;
        x[12] = 0.0f;
    }
}

static float score_platt(const sparky_platt_head_t *h, const float x[SPARKY_PLATT_DIM]) {
    if (!h->fitted) return 0.0f;
    float z = h->intercept;
    for (int i = 0; i < SPARKY_PLATT_DIM; ++i) z += h->coef[i] * x[i];
    if (!isfinite(z)) return 0.0f;
    if (z > 40.0f) z = 40.0f;
    if (z < -40.0f) z = -40.0f;
    return 1.0f / (1.0f + expf(-z));
}

static const sparky_bucket_t *find_bucket(const sparky_calibrator_t *c, uint64_t kh) {
    for (uint32_t i = 0; i < c->n_buckets; ++i) {
        if (c->buckets[i].active && c->buckets[i].key_hash == kh) return &c->buckets[i];
    }
    return NULL;
}

int sparky_draft_ex(
    sparky_engine_t *e,
    const uint32_t *prompt_tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    bool has_tools,
    const sparky_req_meta_t *meta,
    float tau_override,
    sparky_decision_t *out
) {
    if (!e || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->channel = SPARKY_CH_TOOL;
    out->effective_tau = 1.01f;
    out->abstain_reason = "empty_prompt";

    if (!prompt_tokens || n_tokens == 0) return 0;
    if (!isfinite(tau_override) || tau_override < 0.0f) tau_override = 0.0f;
    if (tau_override > 1.0f) tau_override = 1.0f;

    uint64_t t0 = now_us();
    e->stats.draft_reqs++;

    /* Pre-Layer-0 deterministic abstain when tool_choice forces a tool call */
    if (meta != NULL && meta->force_tool) {
        out->emitted = false;
        out->channel = SPARKY_CH_TOOL;
        out->exit_layer = 0;
        out->p_tool = 1.0f;
        out->abstain_reason = "forced_tool_choice";
        out->latency_us = now_us() - t0;
        return 0;
    }

    /* Route reasoning_effort ("low"|"medium"|"high") into the "enabled" thinking bucket */
    char tm_norm[32];
    trim_lower_copy(thinking_mode, tm_norm, sizeof(tm_norm));
    const char *eff_think = thinking_mode;
    if (meta != NULL && meta->reasoning_effort && strcmp(tm_norm, "disabled") != 0) {
        eff_think = "enabled";
    }

    char eff_prov[128];
    sparky_resolve_sub_provider(provider, upstream_model, eff_prov, sizeof(eff_prov));
    bool ambiguous = sparky_is_ambiguous_provider(eff_prov);
    uint64_t bhash = sparky_bucket_hash(model, eff_prov, eff_think);
    const sparky_bucket_t *bkt = ambiguous ? NULL : find_bucket(&e->calib, bhash);

    /* Pre-Layer-0 fast abstain for unresolved ambiguous aggregators (zero wasted compute) */
    if (ambiguous) {
        out->emitted = false;
        out->channel = SPARKY_CH_TOOL;
        out->exit_layer = 0;
        out->abstain_reason = "ambiguous_provider";
        out->latency_us = now_us() - t0;
        return 0;
    }

    /* Pre-Layer-0 fast abstain for uncalibrated buckets when a calibrated table is loaded */
    if (bkt == NULL && e->calib.n_buckets > 0u) {
        out->emitted = false;
        out->channel = SPARKY_CH_TOOL;
        out->exit_layer = 0;
        out->abstain_reason = "uncalibrated_bucket";
        out->latency_us = now_us() - t0;
        return 0;
    }

    uint32_t n = clip_tokens_head_tail(prompt_tokens, n_tokens, e->tok_clip, e->cfg.max_seq_len);

    /* ---- TAP 1: Short-circuit layers 0 .. early_layer ---- */
    run_layer_range(e, e->tok_clip, n, 0, e->cfg.early_layer + 1u);
    memcpy(e->h_early, e->x_cur, (size_t)e->cfg.d_model * sizeof(float));

    router_forward(&e->early_rt, e->h_early, e->rt_ln, e->rt_h, out->e_rt);
    early_token_hidden(e, e->h_early, e->h_early_lm);
    sparky_rmsnorm(e->h_early_lm, e->final_norm, e->x_norm, e->cfg.d_model, e->cfg.rms_norm_eps);
    lm_head_with_lora(e, e->x_norm, e->logits);

    uint32_t e_tok = 0;
    float e_p1 = 0.0f, e_mg = 0.0f;
    top2_and_p1(e->logits, e->probs, e->cfg.vocab_out, &e_tok, &e_p1, &e_mg);
    float e_rt_p[3];
    sparky_softmax(out->e_rt, e_rt_p, 3);

    float xe[SPARKY_PLATT_DIM];
    make_platt_features(out->e_rt, e_p1, e_mg, has_tools, meta, xe);

    if (has_tools) {
        float p_tool_e = score_platt(&e->calib.tool_abstain_early, xe);
        if (p_tool_e >= e->calib.tau_tool_abstain_early) {
            out->emitted = false;
            out->channel = SPARKY_CH_TOOL;
            out->exit_layer = e->cfg.early_layer + 1u;
            out->score = p_tool_e;
            out->p_tool = p_tool_e;
            out->p_reasoning = e_rt_p[1];
            out->raw_p1 = e_p1;
            out->margin = e_mg;
            out->effective_tau = e->calib.tau_tool_abstain_early;
            out->abstain_reason = "early_tool_wait";
            out->latency_us = now_us() - t0;
            e->stats.early_exits++;
            return 0;
        }
    } else if (bkt != NULL) {
        float tau_ce = bkt->tau_content_early;
        float tau_re = bkt->tau_reason_early;
        if (tau_override > tau_ce) tau_ce = tau_override;
        if (tau_override > tau_re) tau_re = tau_override;
        float p_ce = score_platt(&e->calib.content_early, xe);
        float p_re = score_platt(&e->calib.reason_early, xe);
        bool emit_content = (p_ce >= tau_ce && p_ce >= p_re);
        bool emit_reason = (!emit_content && p_re >= tau_re && p_re >= p_ce);
        if (emit_content || emit_reason) {
            out->emitted = true;
            out->channel = emit_content ? SPARKY_CH_CONTENT : SPARKY_CH_REASONING;
            out->exit_layer = e->cfg.early_layer + 1u;
            out->top_token = e_tok;
            out->score = emit_content ? p_ce : p_re;
            out->raw_p1 = e_p1;
            out->margin = e_mg;
            out->p_tool = e_rt_p[2];
            out->p_reasoning = e_rt_p[1];
            out->effective_tau = emit_content ? tau_ce : tau_re;
            out->abstain_reason = "none";
            out->latency_us = now_us() - t0;
            e->stats.early_exits++;
            e->stats.draft_emits++;
            return 0;
        }
    }

    /* ---- TAP 2: Deep specialist layers (zero-recompute resume from h_mid) ---- */
    if (e->cfg.early_layer + 1u < e->cfg.n_layers) {
        run_layer_range(e, e->tok_clip, n, e->cfg.early_layer + 1u, e->cfg.n_layers);
    }
    sparky_rmsnorm(e->x_cur, e->final_norm, e->h_deep, e->cfg.d_model, e->cfg.rms_norm_eps);
    router_forward(&e->deep_rt, e->h_deep, e->rt_ln, e->rt_h, out->d_rt);
    lm_head_with_lora(e, e->h_deep, e->logits);

    uint32_t d_tok = 0;
    float d_p1 = 0.0f, d_mg = 0.0f;
    top2_and_p1(e->logits, e->probs, e->cfg.vocab_out, &d_tok, &d_p1, &d_mg);
    float d_rt_p[3];
    sparky_softmax(out->d_rt, d_rt_p, 3);

    float xd[SPARKY_PLATT_DIM];
    make_platt_features(out->d_rt, d_p1, d_mg, has_tools, meta, xd);
    float p_cd = score_platt(&e->calib.content_final, xd);
    float p_rd = score_platt(&e->calib.reason_final, xd);

    out->exit_layer = e->cfg.n_layers;
    out->top_token = d_tok;
    out->raw_p1 = d_p1;
    out->margin = d_mg;
    out->p_tool = d_rt_p[2];
    out->p_reasoning = d_rt_p[1];
    e->stats.final_exits++;

    if (bkt != NULL) {
        float tau_cd = bkt->tau_content_final;
        float tau_rd = bkt->tau_reason_final;
        if (tau_override > tau_cd) tau_cd = tau_override;
        if (tau_override > tau_rd) tau_rd = tau_override;

        if (p_cd >= tau_cd && p_cd >= p_rd) {
            out->emitted = true;
            out->channel = SPARKY_CH_CONTENT;
            out->score = p_cd;
            out->effective_tau = tau_cd;
            out->abstain_reason = "none";
            out->latency_us = now_us() - t0;
            e->stats.draft_emits++;
            return 0;
        }
        /* Strict channel-tie guard: never emit reasoning if content probability is strictly higher */
        if (p_rd >= tau_rd && p_rd >= p_cd) {
            out->emitted = true;
            out->channel = SPARKY_CH_REASONING;
            out->score = p_rd;
            out->effective_tau = tau_rd;
            out->abstain_reason = "none";
            out->latency_us = now_us() - t0;
            e->stats.draft_emits++;
            return 0;
        }
        out->effective_tau = (tau_cd < tau_rd) ? tau_cd : tau_rd;
    }

    out->emitted = false;
    out->channel = SPARKY_CH_TOOL;
    out->score = (p_cd > p_rd) ? p_cd : p_rd;
    out->abstain_reason = (bkt == NULL) ? "uncalibrated_bucket" : "low_conf";
    out->latency_us = now_us() - t0;
    return 0;
}

int sparky_draft(
    sparky_engine_t *e,
    const uint32_t *prompt_tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    bool has_tools,
    float tau_override,
    sparky_decision_t *out
) {
    return sparky_draft_ex(
        e, prompt_tokens, n_tokens, model, provider, upstream_model,
        thinking_mode, has_tools, NULL, tau_override, out
    );
}

#if !defined(SPARKY_INFERENCE_ONLY)
/* ---- Online Observation Ingestion ---- */
int sparky_observe_ex(
    sparky_engine_t *e,
    const uint32_t *prompt_tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    bool has_tools,
    const sparky_req_meta_t *meta,
    int route_y,
    uint32_t target_tok
) {
    if (!e || !prompt_tokens || n_tokens == 0 || route_y < 0 || route_y > 2) return -1;
    if (route_y != SPARKY_CH_TOOL && target_tok >= e->cfg.vocab_out) return -1;

    char eff_prov[128];
    sparky_resolve_sub_provider(provider, upstream_model, eff_prov, sizeof(eff_prov));

    char tm[32];
    trim_lower_copy(thinking_mode, tm, sizeof(tm));
    const char *eff_think = thinking_mode;
    if (meta != NULL && meta->reasoning_effort && strcmp(tm, "disabled") != 0) {
        eff_think = "enabled";
        snprintf(tm, sizeof(tm), "enabled");
    }

    sparky_obs_t *slot = &e->ring[e->ring_head];
    uint32_t cap = (SPARKY_MAX_OBS_TOK < e->cfg.max_seq_len) ? SPARKY_MAX_OBS_TOK : e->cfg.max_seq_len;
    slot->n_tokens = clip_tokens_head_tail(prompt_tokens, n_tokens, slot->tokens, cap);
    slot->bucket_hash = sparky_bucket_hash(model, eff_prov, eff_think);
    slot->n_msgs = meta ? meta->n_msgs : 0u;
    slot->has_tools = has_tools ? 1u : 0u;
    slot->last_role = meta ? meta->last_role : SPARKY_ROLE_UNKNOWN;
    slot->has_json_schema = (meta && meta->has_json_schema) ? 1u : 0u;
    slot->temp_le_01 = (meta && meta->temp_le_01) ? 1u : 0u;
    slot->thinking_mode = (strcmp(tm, "disabled") == 0) ? SPARKY_THINK_DISABLED
                        : (strcmp(tm, "enabled") == 0)  ? SPARKY_THINK_ENABLED
                                                        : SPARKY_THINK_AUTO;
    slot->route_y = (uint8_t)route_y;
    slot->target_tok = (route_y != SPARKY_CH_TOOL) ? target_tok : 0u;
    slot->ambiguous_provider = sparky_is_ambiguous_provider(eff_prov);

    e->ring_head = (e->ring_head + 1u) % SPARKY_RING_CAP;
    if (e->ring_count < SPARKY_RING_CAP) e->ring_count++;
    e->stats.obs_ingested++;
    return 0;
}

int sparky_observe(
    sparky_engine_t *e,
    const uint32_t *prompt_tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    bool has_tools,
    int route_y,
    uint32_t target_tok
) {
    return sparky_observe_ex(
        e, prompt_tokens, n_tokens, model, provider, upstream_model,
        thinking_mode, has_tools, NULL, route_y, target_tok
    );
}

/* Oldest `train_n` examples are trainable. The newest remainder is the calibration holdout.
 * Below 32 examples there is no holdout: both sides see the whole ring. */
static void ring_train_cal_split(uint32_t n, uint32_t *train_n, uint32_t *cal_start) {
    if (n < 32u) {
        *train_n = n;
        *cal_start = 0u;
        return;
    }
    uint32_t hold = n / 4u;
    if (hold == 0u) hold = 1u;
    *cal_start = n - hold;
    *train_n = *cal_start;
}

/* Chronological ring index: 0 = oldest, ring_count-1 = newest. */
static inline uint32_t ring_chrono_idx(const sparky_engine_t *e, uint32_t pos) {
    uint32_t start = (e->ring_count == SPARKY_RING_CAP) ? e->ring_head : 0u;
    return (start + pos) % SPARKY_RING_CAP;
}

/* ---- AdamW helper ---- */
static void adamw_step_arr(float *w, const float *g, float *m, float *v, size_t n, float lr, float wd, uint32_t step) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (size_t i = 0; i < n; ++i) {
        float gi = g[i];
        m[i] = b1 * m[i] + (1.0f - b1) * gi;
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        w[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[i]);
    }
}

/* Analytical gradient accumulation for 3-channel router MLP (W1, b1, W2, b2; LayerNorm frozen) */
static int router_accum_grad(
    const sparky_router_mlp_t *rt,
    const float *h_in,
    int target_y,
    float sample_weight,
    float *ln_buf,
    float *z1_buf,
    float *a1_buf,
    float *acc_gw1,
    float *acc_gb1,
    float *acc_gw2,
    float acc_gb2[3],
    float *out_loss
) {
    uint32_t D = rt->d_model, H = rt->hidden;
    sparky_layernorm(h_in, rt->ln_w, rt->ln_b, ln_buf, D, 1e-5f);
    for (uint32_t j = 0; j < H; ++j) {
        float s = rt->b1[j] + sparky_dot_f32(rt->w1 + (size_t)j * D, ln_buf, D);
        z1_buf[j] = s;
        float sig = 1.0f / (1.0f + expf(-s));
        a1_buf[j] = s * sig;
    }
    float logits[3], probs[3];
    for (uint32_t c = 0; c < 3; ++c) {
        logits[c] = rt->b2[c] + sparky_dot_f32(rt->w2 + (size_t)c * H, a1_buf, H);
    }
    sparky_softmax(logits, probs, 3);
    float loss = -logf(probs[target_y] > 1e-7f ? probs[target_y] : 1e-7f) * sample_weight;

    float dlog[3];
    for (int c = 0; c < 3; ++c) dlog[c] = (probs[c] - (c == target_y ? 1.0f : 0.0f)) * sample_weight;

    for (uint32_t c = 0; c < 3; ++c) {
        acc_gb2[c] += dlog[c];
        sparky_axpy_f32(acc_gw2 + (size_t)c * H, a1_buf, dlog[c], H);
    }
    for (uint32_t j = 0; j < H; ++j) {
        float da = rt->w2[j] * dlog[0] + rt->w2[H + j] * dlog[1] + rt->w2[2u * H + j] * dlog[2];
        float s = z1_buf[j];
        float sig = 1.0f / (1.0f + expf(-s));
        float dsilu = sig * (1.0f + s * (1.0f - sig));
        float dz = da * dsilu;
        acc_gb1[j] += dz;
        sparky_axpy_f32(acc_gw1 + (size_t)j * D, ln_buf, dz, D);
    }
    if (out_loss) *out_loss = loss;
    return 0;
}

/* Analytical gradient accumulation for LM head LoRA (A, B); reuses e->probs/e->lora_tmp if reuse_fwd is true */
static int lora_accum_grad(
    sparky_engine_t *e,
    const float *h_in,
    uint32_t target_tok,
    float sample_weight,
    bool reuse_fwd,
    float *du_buf,
    float *acc_gA,
    float *acc_gB,
    float *out_loss
) {
    sparky_lora_t *lo = &e->lm_lora;
    if (lo->rank == 0) {
        if (out_loss) *out_loss = 0.0f;
        return 0;
    }
    uint32_t D = lo->d_in, V = lo->d_out, R = lo->rank;
    float sc = lo->alpha / (float)R;

    if (!reuse_fwd) {
        lm_head_with_lora(e, h_in, e->logits);
        sparky_softmax(e->logits, e->probs, V);
    }
    float pt = e->probs[target_tok];
    float loss = -logf(pt > 1e-7f ? pt : 1e-7f) * sample_weight;

    memset(du_buf, 0, R * sizeof(float));
    for (uint32_t v = 0; v < V; ++v) {
        float dl = (e->probs[v] - (v == target_tok ? 1.0f : 0.0f)) * sample_weight;
        const float *br = lo->B + (size_t)v * R;
        float *gbr = acc_gB + (size_t)v * R;
        for (uint32_t r = 0; r < R; ++r) {
            gbr[r] += dl * e->lora_tmp[r];
            du_buf[r] += dl * br[r];
        }
    }
    for (uint32_t r = 0; r < R; ++r) {
        sparky_axpy_f32(acc_gA + (size_t)r * D, h_in, du_buf[r] * sc, D);
    }
    if (out_loss) *out_loss = loss;
    return 0;
}

/* Online training. hard_negatives up-weights channel flips (5x) and confident wrong tokens (3x). */
int sparky_train_online(sparky_engine_t *e, uint32_t max_steps, float lr, bool hard_negatives, float *out_mean_loss) {
    if (!e || e->ring_count == 0 || max_steps == 0) return -1;
    if (!isfinite(lr) || lr <= 0.0f || lr > 1.0f) return -1;

    uint32_t train_n = 0, cal_start_unused = 0;
    ring_train_cal_split(e->ring_count, &train_n, &cal_start_unused);
    (void)cal_start_unused;
    if (train_n == 0) return -1;

    uint32_t D = e->cfg.d_model, H = e->cfg.router_hidden, R = e->cfg.lora_rank, V = e->cfg.vocab_out;
    float *ln_buf = (float *)malloc(D * sizeof(float));
    float *z1_buf = (float *)malloc(H * sizeof(float));
    float *a1_buf = (float *)malloc(H * sizeof(float));
    float *ew1 = (float *)calloc((size_t)H * D, sizeof(float));
    float *eb1 = (float *)calloc(H, sizeof(float));
    float *ew2 = (float *)calloc((size_t)3 * H, sizeof(float));
    float *dw1 = (float *)calloc((size_t)H * D, sizeof(float));
    float *db1 = (float *)calloc(H, sizeof(float));
    float *dw2 = (float *)calloc((size_t)3 * H, sizeof(float));
    float *gA  = (R > 0) ? (float *)calloc((size_t)R * D, sizeof(float)) : NULL;
    float *gB  = (R > 0) ? (float *)calloc((size_t)V * R, sizeof(float)) : NULL;
    float *du  = (R > 0) ? (float *)calloc(R, sizeof(float)) : NULL;
    uint32_t *order = (uint32_t *)malloc(train_n * sizeof(uint32_t));

    if (!ln_buf || !z1_buf || !a1_buf || !ew1 || !eb1 || !ew2 || !dw1 || !db1 || !dw2 || !order ||
        (R > 0 && (!gA || !gB || !du))) {
        free(ln_buf); free(z1_buf); free(a1_buf);
        free(ew1); free(eb1); free(ew2); free(dw1); free(db1); free(dw2);
        free(gA); free(gB); free(du); free(order);
        return -1;
    }

    for (uint32_t i = 0; i < train_n; ++i) order[i] = i;

    const uint32_t batch_size = (train_n >= 8u) ? 8u : train_n;
    float total_loss = 0.0f;
    uint32_t samples_seen = 0;
    uint32_t cursor = train_n; /* triggers initial Fisher-Yates shuffle */

    float eb2[3], db2[3];
    while (samples_seen < max_steps) {
        uint32_t cur_b = max_steps - samples_seen;
        if (cur_b > batch_size) cur_b = batch_size;

        memset(ew1, 0, (size_t)H * D * sizeof(float));
        memset(eb1, 0, H * sizeof(float));
        memset(ew2, 0, (size_t)3 * H * sizeof(float));
        memset(eb2, 0, sizeof(eb2));
        memset(dw1, 0, (size_t)H * D * sizeof(float));
        memset(db1, 0, H * sizeof(float));
        memset(dw2, 0, (size_t)3 * H * sizeof(float));
        memset(db2, 0, sizeof(db2));
        if (R > 0) {
            memset(gA, 0, (size_t)R * D * sizeof(float));
            memset(gB, 0, (size_t)V * R * sizeof(float));
        }

        uint32_t lm_count = 0;
        for (uint32_t bi = 0; bi < cur_b; ++bi) {
            if (cursor >= train_n) {
                for (uint32_t i = train_n - 1u; i > 0; --i) {
                    uint32_t j = (uint32_t)(rng_next(&e->train_rng) % (i + 1u));
                    uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
                cursor = 0;
            }
            uint32_t idx = ring_chrono_idx(e, order[cursor++]);
            const sparky_obs_t *obs = &e->ring[idx];
            forward_both_taps(e, obs->tokens, obs->n_tokens);

            /* 5x on a channel flip, 3x on a confident wrong token, otherwise 1x. */
            float w = 1.0f;
            bool lm_fwd_ready = false;
            if (hard_negatives) {
                float e_rt[3], e_p[3], d_rt[3], d_p[3];
                router_forward(&e->early_rt, e->h_early, e->rt_ln, e->rt_h, e_rt);
                sparky_softmax(e_rt, e_p, 3);
                router_forward(&e->deep_rt,  e->h_deep,  e->rt_ln, e->rt_h, d_rt);
                sparky_softmax(d_rt, d_p, 3);

                if (obs->route_y == SPARKY_CH_TOOL &&
                    (d_p[0] >= 0.15f || d_p[1] >= 0.15f || e_p[0] >= 0.15f)) {
                    w = 5.0f;
                } else if ((obs->route_y == SPARKY_CH_REASONING && (d_p[0] >= 0.15f || e_p[0] >= 0.15f)) ||
                           (obs->route_y == SPARKY_CH_CONTENT && (d_p[1] >= 0.15f || e_p[1] >= 0.15f))) {
                    w = 5.0f;
                } else if (obs->route_y != SPARKY_CH_TOOL) {
                    lm_head_with_lora(e, e->h_deep, e->logits);
                    uint32_t top = 0; float p1 = 0, mg = 0;
                    top2_and_p1(e->logits, e->probs, V, &top, &p1, &mg);
                    lm_fwd_ready = true;
                    if (top != obs->target_tok && p1 >= 0.35f) w = 3.0f;
                }
            }

            float l_e = 0.0f, l_d = 0.0f, l_lm = 0.0f;
            float inv_b = 1.0f / (float)cur_b;
            router_accum_grad(&e->early_rt, e->h_early, obs->route_y, w * 0.65f * inv_b,
                              ln_buf, z1_buf, a1_buf, ew1, eb1, ew2, eb2, &l_e);
            router_accum_grad(&e->deep_rt,  e->h_deep,  obs->route_y, w * 1.20f * inv_b,
                              ln_buf, z1_buf, a1_buf, dw1, db1, dw2, db2, &l_d);
            if (obs->route_y != SPARKY_CH_TOOL) {
                lora_accum_grad(e, e->h_deep, obs->target_tok, w * inv_b, lm_fwd_ready, du, gA, gB, &l_lm);
                lm_count++;
            }
            total_loss += (l_e + l_d + l_lm) * (float)cur_b;
            samples_seen++;
            e->stats.train_steps++;
        }

        e->early_rt.adam_step++;
        adamw_step_arr(e->early_rt.w1, ew1, e->early_rt.m_w1, e->early_rt.v_w1, (size_t)H * D, lr, 0.01f, e->early_rt.adam_step);
        adamw_step_arr(e->early_rt.b1, eb1, e->early_rt.m_b1, e->early_rt.v_b1, H, lr, 0.0f, e->early_rt.adam_step);
        adamw_step_arr(e->early_rt.w2, ew2, e->early_rt.m_w2, e->early_rt.v_w2, (size_t)3 * H, lr, 0.01f, e->early_rt.adam_step);
        adamw_step_arr(e->early_rt.b2, eb2, e->early_rt.m_b2, e->early_rt.v_b2, 3, lr, 0.0f, e->early_rt.adam_step);

        e->deep_rt.adam_step++;
        adamw_step_arr(e->deep_rt.w1, dw1, e->deep_rt.m_w1, e->deep_rt.v_w1, (size_t)H * D, lr, 0.01f, e->deep_rt.adam_step);
        adamw_step_arr(e->deep_rt.b1, db1, e->deep_rt.m_b1, e->deep_rt.v_b1, H, lr, 0.0f, e->deep_rt.adam_step);
        adamw_step_arr(e->deep_rt.w2, dw2, e->deep_rt.m_w2, e->deep_rt.v_w2, (size_t)3 * H, lr, 0.01f, e->deep_rt.adam_step);
        adamw_step_arr(e->deep_rt.b2, db2, e->deep_rt.m_b2, e->deep_rt.v_b2, 3, lr, 0.0f, e->deep_rt.adam_step);

        if (R > 0 && lm_count > 0) {
            e->lm_lora.adam_step++;
            adamw_step_arr(e->lm_lora.A, gA, e->lm_lora.m_A, e->lm_lora.v_A, (size_t)R * D, lr, 0.01f, e->lm_lora.adam_step);
            adamw_step_arr(e->lm_lora.B, gB, e->lm_lora.m_B, e->lm_lora.v_B, (size_t)V * R, lr, 0.01f, e->lm_lora.adam_step);
        }
    }

    e->stats.last_train_loss = total_loss / (float)samples_seen;
    if (out_mean_loss) *out_mean_loss = e->stats.last_train_loss;

    free(ln_buf); free(z1_buf); free(a1_buf);
    free(ew1); free(eb1); free(ew2); free(dw1); free(db1); free(dw2);
    free(gA); free(gB); free(du); free(order);
    return 0;
}

/* ---- Standardized, Armijo-Damped L2-Regularized IRLS Logistic Regression ---- */
static double platt_obj(
    const double *Xs,
    const uint8_t *y,
    uint32_t n,
    const double w[SPARKY_PLATT_DIM + 1],
    double l2_lambda
) {
    const int P = SPARKY_PLATT_DIM + 1;
    double obj = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double *xi = Xs + (size_t)i * SPARKY_PLATT_DIM;
        double z = w[SPARKY_PLATT_DIM];
        for (int j = 0; j < SPARKY_PLATT_DIM; ++j) z += w[j] * xi[j];
        if (z > 0.0) obj += log(1.0 + exp(-z)) + (y[i] ? 0.0 : z);
        else         obj += log(1.0 + exp(z))  - (y[i] ? z : 0.0);
    }
    for (int j = 0; j < SPARKY_PLATT_DIM; ++j) obj += 0.5 * l2_lambda * w[j] * w[j];
    obj += 0.5 * 1e-4 * w[P - 1] * w[P - 1];
    return obj;
}

static bool fit_platt_irls(const float *X, const uint8_t *y, uint32_t n, float l2_lambda, sparky_platt_head_t *out) {
    memset(out, 0, sizeof(*out));
    uint32_t pos = 0;
    for (uint32_t i = 0; i < n; ++i) pos += (y[i] != 0);
    if (n < 10 || pos < 2 || (n - pos) < 2) return false;

    const int P = SPARKY_PLATT_DIM + 1;
    double mean[SPARKY_PLATT_DIM] = {0};
    double stdv[SPARKY_PLATT_DIM] = {0};
    for (uint32_t i = 0; i < n; ++i) {
        for (int j = 0; j < SPARKY_PLATT_DIM; ++j) mean[j] += (double)X[(size_t)i * SPARKY_PLATT_DIM + j];
    }
    for (int j = 0; j < SPARKY_PLATT_DIM; ++j) mean[j] /= (double)n;
    for (uint32_t i = 0; i < n; ++i) {
        for (int j = 0; j < SPARKY_PLATT_DIM; ++j) {
            double d = (double)X[(size_t)i * SPARKY_PLATT_DIM + j] - mean[j];
            stdv[j] += d * d;
        }
    }
    for (int j = 0; j < SPARKY_PLATT_DIM; ++j) {
        double s = sqrt(stdv[j] / (double)n);
        stdv[j] = (s > 1e-6) ? s : 1.0;
    }

    double *Xs = (double *)malloc((size_t)n * SPARKY_PLATT_DIM * sizeof(double));
    if (!Xs) return false;
    for (uint32_t i = 0; i < n; ++i) {
        for (int j = 0; j < SPARKY_PLATT_DIM; ++j) {
            Xs[(size_t)i * SPARKY_PLATT_DIM + j] = ((double)X[(size_t)i * SPARKY_PLATT_DIM + j] - mean[j]) / stdv[j];
        }
    }

    double w[SPARKY_PLATT_DIM + 1];
    memset(w, 0, sizeof(w));
    double cur_obj = platt_obj(Xs, y, n, w, (double)l2_lambda);

    for (int iter = 0; iter < 20; ++iter) {
        double g[SPARKY_PLATT_DIM + 1];
        double H[(SPARKY_PLATT_DIM + 1) * (SPARKY_PLATT_DIM + 1)];
        memset(g, 0, sizeof(g));
        memset(H, 0, sizeof(H));

        for (uint32_t i = 0; i < n; ++i) {
            double xi[SPARKY_PLATT_DIM + 1];
            for (int j = 0; j < SPARKY_PLATT_DIM; ++j) xi[j] = Xs[(size_t)i * SPARKY_PLATT_DIM + j];
            xi[SPARKY_PLATT_DIM] = 1.0;

            double z = 0.0;
            for (int j = 0; j < P; ++j) z += w[j] * xi[j];
            if (z > 30.0) z = 30.0;
            if (z < -30.0) z = -30.0;
            double p = 1.0 / (1.0 + exp(-z));
            double r = p - (y[i] ? 1.0 : 0.0);
            double wt = p * (1.0 - p);
            if (wt < 1e-8) wt = 1e-8;
            for (int j = 0; j < P; ++j) {
                g[j] += r * xi[j];
                for (int k = 0; k < P; ++k) H[j * P + k] += wt * xi[j] * xi[k];
            }
        }
        for (int j = 0; j < P; ++j) {
            double reg = (j < SPARKY_PLATT_DIM) ? (double)l2_lambda : 1e-4;
            g[j] += reg * w[j];
            H[j * P + j] += reg;
        }

        /* Solve H * delta = g via Gaussian elimination with partial pivoting */
        double A[SPARKY_PLATT_DIM + 1][SPARKY_PLATT_DIM + 2];
        for (int r = 0; r < P; ++r) {
            for (int c = 0; c < P; ++c) A[r][c] = H[r * P + c];
            A[r][P] = g[r];
        }
        bool singular = false;
        for (int col = 0; col < P; ++col) {
            int piv = col;
            for (int r = col + 1; r < P; ++r) {
                if (fabs(A[r][col]) > fabs(A[piv][col])) piv = r;
            }
            if (fabs(A[piv][col]) < 1e-12) { singular = true; break; }
            if (piv != col) {
                for (int c = col; c <= P; ++c) {
                    double tmp = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = tmp;
                }
            }
            for (int r = col + 1; r < P; ++r) {
                double f = A[r][col] / A[col][col];
                for (int c = col; c <= P; ++c) A[r][c] -= f * A[col][c];
            }
        }
        if (singular) break;

        double delta[SPARKY_PLATT_DIM + 1] = {0};
        for (int r = P - 1; r >= 0; --r) {
            double s = A[r][P];
            for (int c = r + 1; c < P; ++c) s -= A[r][c] * delta[c];
            delta[r] = s / A[r][r];
        }

        /* Armijo backtracking line search guarantees monotonic decrease & stability */
        double step = 1.0;
        double w_try[SPARKY_PLATT_DIM + 1];
        double next_obj = cur_obj;
        bool accepted = false;
        for (int ls = 0; ls < 8; ++ls) {
            for (int j = 0; j < P; ++j) w_try[j] = w[j] - step * delta[j];
            next_obj = platt_obj(Xs, y, n, w_try, (double)l2_lambda);
            if (isfinite(next_obj) && next_obj <= cur_obj + 1e-9) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;
        double step_norm = 0.0;
        for (int j = 0; j < P; ++j) {
            double d = w[j] - w_try[j];
            step_norm += d * d;
            w[j] = w_try[j];
        }
        cur_obj = next_obj;
        if (step_norm < 1e-10) break;
    }
    free(Xs);

    /* Un-standardize back into raw feature coordinates */
    double intercept = w[SPARKY_PLATT_DIM];
    for (int j = 0; j < SPARKY_PLATT_DIM; ++j) {
        double cj = w[j] / stdv[j];
        if (!isfinite(cj)) return false;
        out->coef[j] = (float)cj;
        intercept -= cj * mean[j];
    }
    if (!isfinite(intercept)) return false;
    out->intercept = (float)intercept;
    out->fitted = true;
    return true;
}

/* Stratified K-fold OOF Platt scoring on an explicit boolean eligibility mask */
static void compute_oof_scores_masked(
    const float *X,
    const uint8_t *y,
    const uint8_t *mask,
    uint32_t N,
    float l2_lambda,
    float *out_oof
) {
    memset(out_oof, 0, N * sizeof(float));
    uint32_t *elig = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *fold_of = (uint32_t *)malloc(N * sizeof(uint32_t));
    float *Xtr = (float *)malloc((size_t)N * SPARKY_PLATT_DIM * sizeof(float));
    uint8_t *ytr = (uint8_t *)malloc(N);
    if (!elig || !fold_of || !Xtr || !ytr) {
        free(elig); free(fold_of); free(Xtr); free(ytr);
        return;
    }

    uint32_t M = 0, pos_c = 0, neg_c = 0;
    for (uint32_t i = 0; i < N; ++i) {
        if (!mask[i]) continue;
        elig[M++] = i;
        if (y[i]) pos_c++; else neg_c++;
    }
    uint32_t min_cls = (pos_c < neg_c) ? pos_c : neg_c;
    if (M < 10 || min_cls < 2) {
        free(elig); free(fold_of); free(Xtr); free(ytr);
        return;
    }
    uint32_t folds = (M >= 25u && min_cls >= 5u) ? 5u : (min_cls >= 3u ? 3u : 2u);

    /* Stratified assignment: interleave positive and negative indices independently */
    uint32_t p_idx = 0, n_idx = 0;
    for (uint32_t k = 0; k < M; ++k) {
        uint32_t idx = elig[k];
        if (y[idx]) fold_of[k] = (p_idx++) % folds;
        else        fold_of[k] = (n_idx++) % folds;
    }

    for (uint32_t f = 0; f < folds; ++f) {
        uint32_t ntr = 0;
        for (uint32_t k = 0; k < M; ++k) {
            if (fold_of[k] != f) {
                uint32_t idx = elig[k];
                memcpy(Xtr + (size_t)ntr * SPARKY_PLATT_DIM, X + (size_t)idx * SPARKY_PLATT_DIM,
                       SPARKY_PLATT_DIM * sizeof(float));
                ytr[ntr++] = y[idx];
            }
        }
        sparky_platt_head_t fold_head;
        bool ok = fit_platt_irls(Xtr, ytr, ntr, l2_lambda, &fold_head);
        for (uint32_t k = 0; k < M; ++k) {
            if (fold_of[k] == f) {
                uint32_t idx = elig[k];
                out_oof[idx] = ok ? score_platt(&fold_head, X + (size_t)idx * SPARKY_PLATT_DIM) : 0.0f;
            }
        }
    }
    free(elig); free(fold_of); free(Xtr); free(ytr);
}

static bool fit_platt_masked(
    const float *X,
    const uint8_t *y,
    const uint8_t *mask,
    uint32_t N,
    float l2_lambda,
    sparky_platt_head_t *out
) {
    float *Xm = (float *)malloc((size_t)N * SPARKY_PLATT_DIM * sizeof(float));
    uint8_t *ym = (uint8_t *)malloc(N);
    if (!Xm || !ym) { free(Xm); free(ym); memset(out, 0, sizeof(*out)); return false; }
    uint32_t M = 0;
    for (uint32_t i = 0; i < N; ++i) {
        if (!mask[i]) continue;
        memcpy(Xm + (size_t)M * SPARKY_PLATT_DIM, X + (size_t)i * SPARKY_PLATT_DIM, SPARKY_PLATT_DIM * sizeof(float));
        ym[M++] = y[i];
    }
    bool ok = fit_platt_irls(Xm, ym, M, l2_lambda, out);
    free(Xm); free(ym);
    return ok;
}

int sparky_refit_calibrator(sparky_engine_t *e, float target_acc) {
    if (!e || e->ring_count < 16) return -1;
    if (!isfinite(target_acc) || target_acc < 0.5f || target_acc > 1.0f) return -1;

    uint32_t train_n_unused = 0, cal_start = 0;
    ring_train_cal_split(e->ring_count, &train_n_unused, &cal_start);
    (void)train_n_unused;
    uint32_t N = e->ring_count - cal_start;
    if (N == 0u) return -1;

    float *Xe = (float *)calloc((size_t)N * SPARKY_PLATT_DIM, sizeof(float));
    float *Xd = (float *)calloc((size_t)N * SPARKY_PLATT_DIM, sizeof(float));
    uint8_t *y_ce = (uint8_t *)calloc(N, 1);
    uint8_t *y_re = (uint8_t *)calloc(N, 1);
    uint8_t *y_cd = (uint8_t *)calloc(N, 1);
    uint8_t *y_rd = (uint8_t *)calloc(N, 1);
    uint8_t *y_t  = (uint8_t *)calloc(N, 1);
    uint8_t *m_clean  = (uint8_t *)calloc(N, 1);
    uint8_t *m_notool = (uint8_t *)calloc(N, 1);
    uint8_t *m_tool   = (uint8_t *)calloc(N, 1);
    float *oof_ce = (float *)calloc(N, sizeof(float));
    float *oof_re = (float *)calloc(N, sizeof(float));
    float *oof_cd = (float *)calloc(N, sizeof(float));
    float *oof_rd = (float *)calloc(N, sizeof(float));
    float *oof_t  = (float *)calloc(N, sizeof(float));
    const sparky_obs_t **cal_obs = (const sparky_obs_t **)calloc(N, sizeof(const sparky_obs_t *));

    if (!Xe || !Xd || !y_ce || !y_re || !y_cd || !y_rd || !y_t || !m_clean || !m_notool || !m_tool ||
        !oof_ce || !oof_re || !oof_cd || !oof_rd || !oof_t || !cal_obs) {
        free(Xe); free(Xd); free(y_ce); free(y_re); free(y_cd); free(y_rd); free(y_t);
        free(m_clean); free(m_notool); free(m_tool);
        free(oof_ce); free(oof_re); free(oof_cd); free(oof_rd); free(oof_t); free(cal_obs);
        return -1;
    }

    for (uint32_t i = 0; i < N; ++i) {
        const sparky_obs_t *obs = &e->ring[ring_chrono_idx(e, cal_start + i)];
        cal_obs[i] = obs;
        forward_both_taps(e, obs->tokens, obs->n_tokens);

        float er[3], dr[3];
        router_forward(&e->early_rt, e->h_early, e->rt_ln, e->rt_h, er);
        router_forward(&e->deep_rt,  e->h_deep,  e->rt_ln, e->rt_h, dr);

        early_token_hidden(e, e->h_early, e->h_early_lm);
        sparky_rmsnorm(e->h_early_lm, e->final_norm, e->x_norm, e->cfg.d_model, e->cfg.rms_norm_eps);
        lm_head_with_lora(e, e->x_norm, e->logits);
        uint32_t e_tok = 0; float e_p1 = 0, e_mg = 0;
        top2_and_p1(e->logits, e->probs, e->cfg.vocab_out, &e_tok, &e_p1, &e_mg);

        lm_head_with_lora(e, e->h_deep, e->logits);
        uint32_t d_tok = 0; float d_p1 = 0, d_mg = 0;
        top2_and_p1(e->logits, e->probs, e->cfg.vocab_out, &d_tok, &d_p1, &d_mg);

        sparky_req_meta_t obs_meta = {
            .n_msgs = obs->n_msgs,
            .last_role = obs->last_role,
            .has_json_schema = obs->has_json_schema != 0,
            .temp_le_01 = obs->temp_le_01 != 0,
            .force_tool = false,
            .reasoning_effort = false,
        };
        make_platt_features(er, e_p1, e_mg, obs->has_tools != 0, &obs_meta, Xe + (size_t)i * SPARKY_PLATT_DIM);
        make_platt_features(dr, d_p1, d_mg, obs->has_tools != 0, &obs_meta, Xd + (size_t)i * SPARKY_PLATT_DIM);

        y_ce[i] = (obs->route_y == SPARKY_CH_CONTENT && e_tok == obs->target_tok) ? 1u : 0u;
        y_re[i] = (obs->route_y == SPARKY_CH_REASONING && e_tok == obs->target_tok) ? 1u : 0u;
        y_cd[i] = (obs->route_y == SPARKY_CH_CONTENT && d_tok == obs->target_tok) ? 1u : 0u;
        y_rd[i] = (obs->route_y == SPARKY_CH_REASONING && d_tok == obs->target_tok) ? 1u : 0u;
        y_t[i]  = (obs->route_y == SPARKY_CH_TOOL) ? 1u : 0u;

        bool clean = !obs->ambiguous_provider;
        m_clean[i]  = clean ? 1u : 0u;
        m_notool[i] = (clean && !obs->has_tools) ? 1u : 0u;
        m_tool[i]   = (clean &&  obs->has_tools) ? 1u : 0u;
    }

    /* Stratified OOF scores restricted to the EXACT serving subset for each head */
    compute_oof_scores_masked(Xe, y_ce, m_notool, N, 0.25f, oof_ce);
    compute_oof_scores_masked(Xe, y_re, m_notool, N, 0.25f, oof_re);
    compute_oof_scores_masked(Xd, y_cd, m_clean,  N, 0.25f, oof_cd);
    compute_oof_scores_masked(Xd, y_rd, m_clean,  N, 0.25f, oof_rd);
    compute_oof_scores_masked(Xe, y_t,  m_tool,   N, 0.25f, oof_t);

    /* Final Platt heads refit on each exact serving subset */
    fit_platt_masked(Xe, y_ce, m_notool, N, 0.25f, &e->calib.content_early);
    fit_platt_masked(Xe, y_re, m_notool, N, 0.25f, &e->calib.reason_early);
    fit_platt_masked(Xd, y_cd, m_clean,  N, 0.25f, &e->calib.content_final);
    fit_platt_masked(Xd, y_rd, m_clean,  N, 0.25f, &e->calib.reason_final);
    fit_platt_masked(Xe, y_t,  m_tool,   N, 0.25f, &e->calib.tool_abstain_early);

    /* Select L10 tool-abstain threshold on OOF scores with <= 0.5% emit recall loss */
    e->calib.tau_tool_abstain_early = 1.01f;
    if (e->calib.tool_abstain_early.fitted) {
        static const float tcands[] = {0.70f, 0.80f, 0.85f, 0.90f, 0.95f, 0.98f};
        for (size_t c = 0; c < sizeof(tcands) / sizeof(tcands[0]); ++c) {
            uint32_t lost = 0, tot_em = 0, cut = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (!m_tool[i]) continue;
                float p = oof_t[i];
                if (cal_obs[i]->route_y != SPARKY_CH_TOOL) {
                    tot_em++;
                    if (p >= tcands[c]) lost++;
                } else if (p >= tcands[c]) {
                    cut++;
                }
            }
            if (cut >= 3 && (tot_em == 0 || (float)lost / (float)tot_em <= 0.005f)) {
                e->calib.tau_tool_abstain_early = tcands[c];
                break;
            }
        }
    }

    /* Per-bucket OOF threshold selection (only store buckets with at least one calibrated threshold) */
    e->calib.n_buckets = 0;
    static const float cands[] = {0.88f, 0.90f, 0.93f, 0.95f, 0.97f, 0.985f, 0.995f};
    for (uint32_t i = 0; i < N && e->calib.n_buckets < SPARKY_MAX_BUCKETS; ++i) {
        if (cal_obs[i]->ambiguous_provider) continue;
        uint64_t kh = cal_obs[i]->bucket_hash;
        bool seen = false;
        for (uint32_t p = 0; p < i; ++p) {
            if (!cal_obs[p]->ambiguous_provider && cal_obs[p]->bucket_hash == kh) { seen = true; break; }
        }
        if (seen) continue;

        sparky_bucket_t b;
        memset(&b, 0, sizeof(b));
        b.key_hash = kh;
        b.tau_content_early = 1.01f;
        b.tau_reason_early  = 1.01f;
        b.tau_content_final = 1.01f;
        b.tau_reason_final  = 1.01f;
        b.active = true;

        for (size_t c = 0; c < sizeof(cands) / sizeof(cands[0]); ++c) {
            if (cands[c] < 0.93f) continue;
            uint32_t em = 0, ok = 0;
            for (uint32_t j = 0; j < N; ++j) {
                if (cal_obs[j]->bucket_hash != kh || cal_obs[j]->has_tools) continue;
                if (oof_ce[j] >= cands[c]) { em++; if (y_ce[j]) ok++; }
            }
            if ((em >= 5 && ok == em) || (em >= 15 && (float)ok / (float)em >= target_acc)) {
                b.tau_content_early = cands[c];
                break;
            }
        }
        for (size_t c = 0; c < sizeof(cands) / sizeof(cands[0]); ++c) {
            if (cands[c] < 0.93f) continue;
            uint32_t em = 0, ok = 0;
            for (uint32_t j = 0; j < N; ++j) {
                if (cal_obs[j]->bucket_hash != kh || cal_obs[j]->has_tools) continue;
                if (oof_re[j] >= cands[c]) { em++; if (y_re[j]) ok++; }
            }
            if ((em >= 5 && ok == em) || (em >= 15 && (float)ok / (float)em >= target_acc)) {
                b.tau_reason_early = cands[c];
                break;
            }
        }
        for (size_t c = 0; c < sizeof(cands) / sizeof(cands[0]); ++c) {
            uint32_t em = 0, ok = 0;
            for (uint32_t j = 0; j < N; ++j) {
                if (cal_obs[j]->bucket_hash != kh) continue;
                if (oof_cd[j] >= cands[c]) { em++; if (y_cd[j]) ok++; }
            }
            if ((em >= 5 && ok == em) || (em >= 15 && (float)ok / (float)em >= target_acc)) {
                b.tau_content_final = cands[c];
                b.cal_emits = em;
                b.cal_ok = ok;
                break;
            }
        }
        for (size_t c = 0; c < sizeof(cands) / sizeof(cands[0]); ++c) {
            uint32_t em = 0, ok = 0;
            for (uint32_t j = 0; j < N; ++j) {
                if (cal_obs[j]->bucket_hash != kh) continue;
                if (oof_rd[j] >= cands[c]) { em++; if (y_rd[j]) ok++; }
            }
            if ((em >= 5 && ok == em) || (em >= 15 && (float)ok / (float)em >= target_acc)) {
                b.tau_reason_final = cands[c];
                break;
            }
        }
        if (b.tau_content_early <= 1.0f || b.tau_reason_early <= 1.0f ||
            b.tau_content_final <= 1.0f || b.tau_reason_final <= 1.0f) {
            e->calib.buckets[e->calib.n_buckets++] = b;
        }
    }

    e->stats.calib_refits++;
    free(Xe); free(Xd); free(y_ce); free(y_re); free(y_cd); free(y_rd); free(y_t);
    free(m_clean); free(m_notool); free(m_tool);
    free(oof_ce); free(oof_re); free(oof_cd); free(oof_rd); free(oof_t); free(cal_obs);
    return 0;
}
#endif /* !defined(SPARKY_INFERENCE_ONLY) */

#if !defined(SPARKY_INFERENCE_ONLY)
/* ---- .spky Binary Writer (omitted in inference-only WASM builds) ---- */
static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}
#endif

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

#if !defined(SPARKY_INFERENCE_ONLY)
static void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)(v & 0xffffffffull));
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}
#endif

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

#if !defined(SPARKY_INFERENCE_ONLY)
static void write_f32_le(uint8_t *p, float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    write_u32_le(p, u);
}
#endif

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

#if !defined(SPARKY_INFERENCE_ONLY)
typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
} byte_writer_t;

static bool bw_write(byte_writer_t *bw, const void *src, size_t n) {
    if (n > bw->cap - bw->pos) return false;
    memcpy(bw->buf + bw->pos, src, n);
    bw->pos += n;
    return true;
}

static bool bw_write_u32(byte_writer_t *bw, uint32_t v) {
    uint8_t tmp[4];
    write_u32_le(tmp, v);
    return bw_write(bw, tmp, 4);
}

static bool bw_write_u64(byte_writer_t *bw, uint64_t v) {
    uint8_t tmp[8];
    write_u64_le(tmp, v);
    return bw_write(bw, tmp, 8);
}

static bool bw_write_f32(byte_writer_t *bw, float v) {
    uint8_t tmp[4];
    write_f32_le(tmp, v);
    return bw_write(bw, tmp, 4);
}

static bool bw_write_mat(byte_writer_t *bw, const sparky_mat_t *m) {
    size_t sz = mat_byte_size(m);
    const void *src = (m->quant_mode == SPARKY_QUANT_Q8_0) ? (const void *)m->q8
                    : (m->quant_mode == SPARKY_QUANT_Q4_0) ? (const void *)m->q4
                    : (const void *)m->f32;
    return bw_write(bw, src, sz);
}

static bool bw_write_platt(byte_writer_t *bw, const sparky_platt_head_t *h) {
    for (int i = 0; i < SPARKY_PLATT_DIM; ++i) {
        if (!bw_write_f32(bw, h->coef[i])) return false;
    }
    return bw_write_f32(bw, h->intercept) && bw_write_u32(bw, h->fitted ? 1u : 0u);
}

static bool bw_write_calib(byte_writer_t *bw, const sparky_calibrator_t *c) {
    uint32_t nb = (c->n_buckets <= SPARKY_MAX_BUCKETS) ? c->n_buckets : SPARKY_MAX_BUCKETS;
    bool ok = bw_write_platt(bw, &c->content_early)
           && bw_write_platt(bw, &c->reason_early)
           && bw_write_platt(bw, &c->content_final)
           && bw_write_platt(bw, &c->reason_final)
           && bw_write_platt(bw, &c->tool_abstain_early)
           && bw_write_f32(bw, c->tau_tool_abstain_early)
           && bw_write_u32(bw, nb);
    for (uint32_t i = 0; ok && i < nb; ++i) {
        const sparky_bucket_t *b = &c->buckets[i];
        ok = bw_write_u64(bw, b->key_hash)
          && bw_write_f32(bw, b->tau_content_early)
          && bw_write_f32(bw, b->tau_reason_early)
          && bw_write_f32(bw, b->tau_content_final)
          && bw_write_f32(bw, b->tau_reason_final)
          && bw_write_u32(bw, b->cal_emits)
          && bw_write_u32(bw, b->cal_ok)
          && bw_write_u32(bw, b->active ? 1u : 0u);
    }
    return ok;
}
#endif /* !defined(SPARKY_INFERENCE_ONLY) */

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
} byte_reader_t;

static bool br_read(byte_reader_t *br, void *dst, size_t n) {
    if (n > br->len - br->pos) return false;
    memcpy(dst, br->buf + br->pos, n);
    br->pos += n;
    return true;
}

static bool br_read_floats_finite(byte_reader_t *br, float *dst, size_t n_floats) {
    size_t bytes = 0;
    if (!checked_mul_sz(n_floats, sizeof(float), &bytes)) return false;
    if (!br_read(br, dst, bytes)) return false;
    for (size_t i = 0; i < n_floats; ++i) {
        if (!isfinite(dst[i])) return false;
    }
    return true;
}

static bool br_read_mat_finite(byte_reader_t *br, sparky_mat_t *m) {
    size_t sz = mat_byte_size(m);
    if (sz == 0) return false;
    if (m->quant_mode == SPARKY_QUANT_Q8_0) {
        if (!br_read(br, m->q8, sz)) return false;
        size_t n_blk = sz / sizeof(sparky_q8_block_t);
        for (size_t i = 0; i < n_blk; ++i) {
            if (!isfinite(m->q8[i].scale) || m->q8[i].scale < 0.0f) return false;
        }
        return true;
    }
    if (m->quant_mode == SPARKY_QUANT_Q4_0) {
        if (!br_read(br, m->q4, sz)) return false;
        size_t n_blk = sz / sizeof(sparky_q4_block_t);
        for (size_t i = 0; i < n_blk; ++i) {
            if (!isfinite(m->q4[i].scale) || m->q4[i].scale < 0.0f) return false;
        }
        return true;
    }
    return br_read_floats_finite(br, m->f32, sz / sizeof(float));
}

static bool br_read_u32(byte_reader_t *br, uint32_t *out) {
    uint8_t tmp[4];
    if (!br_read(br, tmp, 4)) return false;
    *out = read_u32_le(tmp);
    return true;
}

static bool br_read_u64(byte_reader_t *br, uint64_t *out) {
    uint8_t tmp[8];
    if (!br_read(br, tmp, 8)) return false;
    *out = read_u64_le(tmp);
    return true;
}

static bool br_read_f32_finite(byte_reader_t *br, float *out) {
    uint8_t tmp[4];
    if (!br_read(br, tmp, 4)) return false;
    float v = read_f32_le(tmp);
    if (!isfinite(v)) return false;
    *out = v;
    return true;
}

static bool br_read_platt(byte_reader_t *br, sparky_platt_head_t *h) {
    for (int i = 0; i < SPARKY_PLATT_DIM; ++i) {
        if (!br_read_f32_finite(br, &h->coef[i])) return false;
    }
    uint32_t fitted = 0;
    if (!br_read_f32_finite(br, &h->intercept) || !br_read_u32(br, &fitted)) return false;
    h->fitted = (fitted != 0);
    return true;
}

static bool br_read_calib(byte_reader_t *br, sparky_calibrator_t *c) {
    memset(c, 0, sizeof(*c));
    uint32_t nb = 0;
    bool ok = br_read_platt(br, &c->content_early)
           && br_read_platt(br, &c->reason_early)
           && br_read_platt(br, &c->content_final)
           && br_read_platt(br, &c->reason_final)
           && br_read_platt(br, &c->tool_abstain_early)
           && br_read_f32_finite(br, &c->tau_tool_abstain_early)
           && br_read_u32(br, &nb);
    if (!ok || nb > SPARKY_MAX_BUCKETS || c->tau_tool_abstain_early < 0.0f) return false;
    c->n_buckets = nb;
    for (uint32_t i = 0; ok && i < nb; ++i) {
        sparky_bucket_t *b = &c->buckets[i];
        uint32_t active = 0;
        ok = br_read_u64(br, &b->key_hash)
          && br_read_f32_finite(br, &b->tau_content_early)
          && br_read_f32_finite(br, &b->tau_reason_early)
          && br_read_f32_finite(br, &b->tau_content_final)
          && br_read_f32_finite(br, &b->tau_reason_final)
          && br_read_u32(br, &b->cal_emits)
          && br_read_u32(br, &b->cal_ok)
          && br_read_u32(br, &active);
        if (b->tau_content_early < 0.0f || b->tau_reason_early < 0.0f ||
            b->tau_content_final < 0.0f || b->tau_reason_final < 0.0f) return false;
        b->active = (active != 0);
    }
    return ok;
}

/* Compute exact minimum .spky byte length from header BEFORE allocating any heap memory */
static bool compute_min_spky_bytes(const sparky_config_t *cfg, uint32_t flags, size_t *out_min) {
    uint32_t D = cfg->d_model, FF = cfg->d_ff, L = cfg->n_layers;
    uint32_t H = cfg->n_heads, KV = cfg->n_kv_heads, V_in = cfg->vocab_size;
    uint32_t V_out = (cfg->vocab_out > 0) ? cfg->vocab_out : V_in;
    uint32_t RH = cfg->router_hidden, R = cfg->lora_rank;
    uint32_t kv_dim = KV * (D / H);

    size_t tot = SPARKY_HEADER_BYTES, msz = 0, tmp = 0;
    if (!mat_byte_size_checked(V_in, D, cfg->quant_mode, &msz) || !checked_add_sz(tot, msz, &tot)) return false;

    size_t per_layer = 0;
    if (!checked_mul_sz(D, 2u * sizeof(float), &per_layer)) return false;
    /* q/k/v biases, stored as fp32 even when the matrices are Q8. */
    size_t bias_floats = 0, bias_bytes = 0;
    if (!checked_add_sz((size_t)D, kv_dim, &bias_floats) || !checked_add_sz(bias_floats, kv_dim, &bias_floats)) return false;
    if (!checked_mul_sz(bias_floats, sizeof(float), &bias_bytes) || !checked_add_sz(per_layer, bias_bytes, &per_layer)) return false;
    uint32_t lr_dims[7][2] = {
        {D, D}, {kv_dim, D}, {kv_dim, D}, {D, D}, {FF, D}, {FF, D}, {D, FF}
    };
    for (int k = 0; k < 7; ++k) {
        if (!mat_byte_size_checked(lr_dims[k][0], lr_dims[k][1], cfg->quant_mode, &msz)) return false;
        if (!checked_add_sz(per_layer, msz, &per_layer)) return false;
    }
    if (!checked_mul_sz(L, per_layer, &tmp) || !checked_add_sz(tot, tmp, &tot)) return false;

    if (!checked_mul_sz(D, sizeof(float), &tmp) || !checked_add_sz(tot, tmp, &tot)) return false;
    if (!mat_byte_size_checked(V_out, D, cfg->quant_mode, &msz) || !checked_add_sz(tot, msz, &tot)) return false;

    size_t rt_f = 0, rt_bytes = 0;
    if (!checked_mul_sz(RH, D, &rt_f)) return false;
    if (!checked_add_sz(rt_f, (size_t)2u * D + (size_t)4u * RH + 3u, &rt_f)) return false;
    if (!checked_mul_sz(rt_f, 2u * sizeof(float), &rt_bytes) || !checked_add_sz(tot, rt_bytes, &tot)) return false;

    /* Early residual: LayerNorm weight, bias, and a DxD fp32 projection. */
    size_t early_f = 0, early_b = 0;
    if (!checked_mul_sz(D, D, &early_f) || !checked_add_sz(early_f, (size_t)2u * D, &early_f)) return false;
    if (!checked_mul_sz(early_f, sizeof(float), &early_b) || !checked_add_sz(tot, early_b, &tot)) return false;

    if (flags & 2u) {
        if (R > 0) {
            size_t nA = 0, nB = 0, ab = 0;
            if (!checked_mul_sz(R, D, &nA) || !checked_mul_sz(V_out, R, &nB)) return false;
            if (!checked_add_sz(nA, nB, &ab) || !checked_mul_sz(ab, sizeof(float), &tmp)) return false;
            if (!checked_add_sz(tot, tmp, &tot)) return false;
        }
        size_t min_cal = 5u * (SPARKY_PLATT_DIM * 4u + 8u) + 8u;
        if (!checked_add_sz(tot, min_cal, &tot)) return false;
    }
    *out_min = tot;
    return true;
}

#if !defined(SPARKY_INFERENCE_ONLY)
int sparky_save_buffer(const sparky_engine_t *e, uint8_t **out_buf, size_t *out_len) {
    if (!e || !out_buf || !out_len) return -1;
    uint32_t D = e->cfg.d_model, H = e->cfg.router_hidden, R = e->cfg.lora_rank, V = e->cfg.vocab_out;
    uint32_t kv_dim = e->cfg.n_kv_heads * (D / e->cfg.n_heads);

    size_t min_tot = 0, total = 0;
    if (!compute_min_spky_bytes(&e->cfg, 2u, &min_tot)) return -1;
    uint32_t nb = (e->calib.n_buckets <= SPARKY_MAX_BUCKETS) ? e->calib.n_buckets : SPARKY_MAX_BUCKETS;
    if (!checked_add_sz(min_tot, (size_t)nb * 36u, &total)) return -1;
    if (total > SPARKY_MAX_FILE_BYTES) return -1;

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return -1;

    uint8_t hdr[SPARKY_HEADER_BYTES];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = SPARKY_MAGIC_0; hdr[1] = SPARKY_MAGIC_1; hdr[2] = SPARKY_MAGIC_2; hdr[3] = SPARKY_MAGIC_3;
    write_u32_le(hdr + 4,  SPARKY_FORMAT_VERSION);
    write_u32_le(hdr + 8,  e->cfg.d_model);
    write_u32_le(hdr + 12, e->cfg.d_ff);
    write_u32_le(hdr + 16, e->cfg.n_layers);
    write_u32_le(hdr + 20, e->cfg.early_layer);
    write_u32_le(hdr + 24, e->cfg.n_heads);
    write_u32_le(hdr + 28, e->cfg.n_kv_heads);
    write_u32_le(hdr + 32, e->cfg.vocab_size);
    write_u32_le(hdr + 36, e->cfg.lora_rank);
    write_u32_le(hdr + 40, e->cfg.max_seq_len);
    write_u32_le(hdr + 44, e->cfg.quant_mode);
    uint32_t flags_out = 2u;
    if (V != e->cfg.vocab_size) {
        if (V > 65535u) { free(buf); return -1; }
        flags_out |= (V << 16);
    }
    write_u32_le(hdr + 48, flags_out); /* bit 1: LoRA+calibrator; upper 16 bits: optional vocab_out */
    write_u32_le(hdr + 52, e->cfg.router_hidden);
    write_f32_le(hdr + 56, e->cfg.rope_theta);
    write_f32_le(hdr + 60, e->cfg.rms_norm_eps);

    byte_writer_t bw = {buf, total, 0};
    bool ok = bw_write(&bw, hdr, SPARKY_HEADER_BYTES) && bw_write_mat(&bw, &e->tok_embed);
    for (uint32_t l = 0; ok && l < e->cfg.n_layers; ++l) {
        const sparky_layer_t *ly = &e->layers[l];
        ok = bw_write(&bw, ly->attn_norm, (size_t)D * sizeof(float))
          && bw_write_mat(&bw, &ly->wq) && bw_write(&bw, ly->bq, (size_t)D * sizeof(float))
          && bw_write_mat(&bw, &ly->wk) && bw_write(&bw, ly->bk, (size_t)kv_dim * sizeof(float))
          && bw_write_mat(&bw, &ly->wv) && bw_write(&bw, ly->bv, (size_t)kv_dim * sizeof(float))
          && bw_write_mat(&bw, &ly->wo)
          && bw_write(&bw, ly->ffn_norm, (size_t)D * sizeof(float))
          && bw_write_mat(&bw, &ly->w_gate) && bw_write_mat(&bw, &ly->w_up) && bw_write_mat(&bw, &ly->w_down);
    }
    ok = ok && bw_write(&bw, e->final_norm, (size_t)D * sizeof(float)) && bw_write_mat(&bw, &e->lm_head);
    const sparky_router_mlp_t *rts[2] = {&e->early_rt, &e->deep_rt};
    for (int k = 0; ok && k < 2; ++k) {
        ok = bw_write(&bw, rts[k]->ln_w, (size_t)D * sizeof(float))
          && bw_write(&bw, rts[k]->ln_b, (size_t)D * sizeof(float))
          && bw_write(&bw, rts[k]->w1, (size_t)H * D * sizeof(float))
          && bw_write(&bw, rts[k]->b1, (size_t)H * sizeof(float))
          && bw_write(&bw, rts[k]->w2, (size_t)3 * H * sizeof(float))
          && bw_write(&bw, rts[k]->b2, 3u * sizeof(float));
    }
    ok = ok && bw_write(&bw, e->early_lm_ln_w, (size_t)D * sizeof(float))
            && bw_write(&bw, e->early_lm_ln_b, (size_t)D * sizeof(float))
            && bw_write_mat(&bw, &e->early_lm_proj);
    if (ok && R > 0) {
        ok = bw_write(&bw, e->lm_lora.A, (size_t)R * D * sizeof(float))
          && bw_write(&bw, e->lm_lora.B, (size_t)V * R * sizeof(float));
    }
    ok = ok && bw_write_calib(&bw, &e->calib);
    if (!ok || bw.pos != total) {
        free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = total;
    return 0;
}
#endif /* !defined(SPARKY_INFERENCE_ONLY) */

sparky_engine_t *sparky_load_buffer(const uint8_t *buf, size_t len) {
    if (!buf || len < SPARKY_HEADER_BYTES || len > SPARKY_MAX_FILE_BYTES) return NULL;
    if (buf[0] != SPARKY_MAGIC_0 || buf[1] != SPARKY_MAGIC_1 ||
        buf[2] != SPARKY_MAGIC_2 || buf[3] != SPARKY_MAGIC_3) {
        return NULL;
    }
    if (read_u32_le(buf + 4) != SPARKY_FORMAT_VERSION) return NULL;

    sparky_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_model       = read_u32_le(buf + 8);
    cfg.d_ff          = read_u32_le(buf + 12);
    cfg.n_layers      = read_u32_le(buf + 16);
    cfg.early_layer   = read_u32_le(buf + 20);
    cfg.n_heads       = read_u32_le(buf + 24);
    cfg.n_kv_heads    = read_u32_le(buf + 28);
    cfg.vocab_size    = read_u32_le(buf + 32);
    cfg.lora_rank     = read_u32_le(buf + 36);
    cfg.max_seq_len   = read_u32_le(buf + 40);
    cfg.quant_mode    = read_u32_le(buf + 44);
    uint32_t flags    = read_u32_le(buf + 48);
    uint32_t vout_hdr = flags >> 16;
    cfg.vocab_out     = (vout_hdr > 0) ? vout_hdr : cfg.vocab_size;
    cfg.router_hidden = read_u32_le(buf + 52);
    if (cfg.router_hidden == 0) cfg.router_hidden = 256u;
    cfg.rope_theta    = read_f32_le(buf + 56);
    if (cfg.rope_theta == 0.0f) cfg.rope_theta = 10000.0f;
    cfg.rms_norm_eps  = read_f32_le(buf + 60);
    if (cfg.rms_norm_eps == 0.0f) cfg.rms_norm_eps = 1e-6f;

    if (!validate_config(&cfg)) return NULL;

    /* Verify exact minimum payload size BEFORE allocating any heap memory (prevents OOM DoS) */
    size_t min_bytes = 0;
    if (!compute_min_spky_bytes(&cfg, flags, &min_bytes) || len < min_bytes) return NULL;

    sparky_engine_t *e = engine_alloc_skeleton(&cfg, NULL);
    if (!e) return NULL;

    uint32_t D = cfg.d_model, H = cfg.router_hidden, R = cfg.lora_rank, V = cfg.vocab_out;
    uint32_t kv_dim = cfg.n_kv_heads * (D / cfg.n_heads);
    byte_reader_t br = {buf, len, SPARKY_HEADER_BYTES};
    bool ok = br_read_mat_finite(&br, &e->tok_embed);
    for (uint32_t l = 0; ok && l < cfg.n_layers; ++l) {
        sparky_layer_t *ly = &e->layers[l];
        ok = br_read_floats_finite(&br, ly->attn_norm, D)
          && br_read_mat_finite(&br, &ly->wq) && br_read_floats_finite(&br, ly->bq, D)
          && br_read_mat_finite(&br, &ly->wk) && br_read_floats_finite(&br, ly->bk, kv_dim)
          && br_read_mat_finite(&br, &ly->wv) && br_read_floats_finite(&br, ly->bv, kv_dim)
          && br_read_mat_finite(&br, &ly->wo)
          && br_read_floats_finite(&br, ly->ffn_norm, D)
          && br_read_mat_finite(&br, &ly->w_gate) && br_read_mat_finite(&br, &ly->w_up) && br_read_mat_finite(&br, &ly->w_down);
        if (ok) {
            ly->attn_norm_unit = is_unit_vec(ly->attn_norm, D);
            ly->ffn_norm_unit  = is_unit_vec(ly->ffn_norm, D);
        }
    }
    ok = ok && br_read_floats_finite(&br, e->final_norm, D) && br_read_mat_finite(&br, &e->lm_head);
    sparky_router_mlp_t *rts[2] = {&e->early_rt, &e->deep_rt};
    for (int k = 0; ok && k < 2; ++k) {
        ok = br_read_floats_finite(&br, rts[k]->ln_w, D)
          && br_read_floats_finite(&br, rts[k]->ln_b, D)
          && br_read_floats_finite(&br, rts[k]->w1, (size_t)H * D)
          && br_read_floats_finite(&br, rts[k]->b1, H)
          && br_read_floats_finite(&br, rts[k]->w2, (size_t)3 * H)
          && br_read_floats_finite(&br, rts[k]->b2, 3);
    }
    ok = ok && br_read_floats_finite(&br, e->early_lm_ln_w, D)
            && br_read_floats_finite(&br, e->early_lm_ln_b, D)
            && br_read_mat_finite(&br, &e->early_lm_proj);
    if (ok && (flags & 2u)) {
        if (R > 0) {
            ok = br_read_floats_finite(&br, e->lm_lora.A, (size_t)R * D)
              && br_read_floats_finite(&br, e->lm_lora.B, (size_t)V * R);
        }
        ok = ok && br_read_calib(&br, &e->calib);
    }
    /* Guard against (A=0, B=0) LoRA saddle point regardless of flags */
    if (ok && R > 0) {
        bool a_all_zero = true;
        for (size_t i = 0; i < (size_t)R * D; ++i) {
            if (e->lm_lora.A[i] != 0.0f) { a_all_zero = false; break; }
        }
        if (a_all_zero) {
            uint64_t rng = 0x51a4e7ULL;
            float sc = 1.0f / sqrtf((float)D);
            for (size_t i = 0; i < (size_t)R * D; ++i) e->lm_lora.A[i] = rng_normal(&rng) * sc;
        }
    }
    if (!ok) {
        sparky_destroy(e);
        return NULL;
    }
    return e;
}

#if !defined(SPARKY_INFERENCE_ONLY)
int sparky_save_file(const sparky_engine_t *e, const char *path) {
#if defined(__wasm__)
    (void)e; (void)path;
    return -1;
#else
    if (!path || !path[0]) return -1;
    uint8_t *buf = NULL;
    size_t len = 0;
    if (sparky_save_buffer(e, &buf, &len) != 0) return -1;

    char tmp_path[1024];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) { free(buf); return -1; }

    FILE *f = fopen(tmp_path, "wb");
    if (!f) { free(buf); return -1; }
    size_t wrote = fwrite(buf, 1, len, f);
    int fl = fflush(f);
    int fs = (fl == 0) ? fsync(fileno(f)) : -1;
    int cl = fclose(f);
    free(buf);
    if (wrote != len || fl != 0 || fs != 0 || cl != 0) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
#endif
}
#endif /* !defined(SPARKY_INFERENCE_ONLY) */

sparky_engine_t *sparky_load_file(const char *path) {
#if defined(__wasm__)
    (void)path;
    return NULL;
#else
    if (!path || !path[0]) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < (long)SPARKY_HEADER_BYTES || (size_t)sz > SPARKY_MAX_FILE_BYTES) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return NULL; }
    sparky_engine_t *e = sparky_load_buffer(buf, (size_t)sz);
    free(buf);
    return e;
#endif
}

sparky_config_t sparky_get_config(const sparky_engine_t *e) {
    sparky_config_t z;
    memset(&z, 0, sizeof(z));
    return e ? e->cfg : z;
}

sparky_stats_t sparky_get_stats(const sparky_engine_t *e) {
    sparky_stats_t z;
    memset(&z, 0, sizeof(z));
    return e ? e->stats : z;
}

#if !defined(SPARKY_INFERENCE_ONLY)
/* ---- Finite-difference numerical gradient check for unit tests ---- */
int sparky_test_verify_gradients(sparky_engine_t *e, float *out_max_rel_err_router, float *out_max_rel_err_lora) {
    if (!e || e->cfg.lora_rank == 0) return -1;
    uint32_t toks[4] = {1, 5, 12, 3};
    forward_both_taps(e, toks, 4);

    uint32_t D = e->cfg.d_model, H = e->cfg.router_hidden, R = e->cfg.lora_rank, V = e->cfg.vocab_out;
    float *ln = (float *)calloc(D, sizeof(float));
    float *z1 = (float *)calloc(H, sizeof(float));
    float *a1 = (float *)calloc(H, sizeof(float));
    float *gw1 = (float *)calloc((size_t)H * D, sizeof(float));
    float *gb1 = (float *)calloc(H, sizeof(float));
    float *gw2 = (float *)calloc((size_t)3 * H, sizeof(float));
    float *gA  = (float *)calloc((size_t)R * D, sizeof(float));
    float *gB  = (float *)calloc((size_t)V * R, sizeof(float));
    float *du  = (float *)calloc(R, sizeof(float));
    float *tmp_w1 = (float *)calloc((size_t)H * D, sizeof(float));
    float *tmp_b1 = (float *)calloc(H, sizeof(float));
    float *tmp_w2 = (float *)calloc((size_t)3 * H, sizeof(float));
    float *tmp_gA = (float *)calloc((size_t)R * D, sizeof(float));
    float *tmp_gB = (float *)calloc((size_t)V * R, sizeof(float));
    if (!ln || !z1 || !a1 || !gw1 || !gb1 || !gw2 || !gA || !gB || !du ||
        !tmp_w1 || !tmp_b1 || !tmp_w2 || !tmp_gA || !tmp_gB) {
        free(ln); free(z1); free(a1); free(gw1); free(gb1); free(gw2);
        free(gA); free(gB); free(du);
        free(tmp_w1); free(tmp_b1); free(tmp_w2); free(tmp_gA); free(tmp_gB);
        return -1;
    }

    float gb2[3] = {0, 0, 0}, tb2[3] = {0, 0, 0};
    router_accum_grad(&e->deep_rt, e->h_deep, 1, 2.5f, ln, z1, a1, gw1, gb1, gw2, gb2, NULL);

    const float eps = 5e-3f;
    float max_rt_err = 0.0f;
    for (uint32_t k = 0; k < 8 && k < H * D; ++k) {
        size_t idx = (k * 7u) % ((size_t)H * D);
        float orig = e->deep_rt.w1[idx], lp = 0.0f, lm = 0.0f;
        e->deep_rt.w1[idx] = orig + eps;
        router_accum_grad(&e->deep_rt, e->h_deep, 1, 2.5f, ln, z1, a1, tmp_w1, tmp_b1, tmp_w2, tb2, &lp);
        e->deep_rt.w1[idx] = orig - eps;
        router_accum_grad(&e->deep_rt, e->h_deep, 1, 2.5f, ln, z1, a1, tmp_w1, tmp_b1, tmp_w2, tb2, &lm);
        e->deep_rt.w1[idx] = orig;
        float num = (lp - lm) / (2.0f * eps), ana = gw1[idx];
        float err = fabsf(num - ana) / (fabsf(num) + fabsf(ana) + 1e-3f);
        if (err > max_rt_err) max_rt_err = err;
    }
    for (uint32_t k = 0; k < 8 && k < 3u * H; ++k) {
        size_t idx = (k * 5u) % ((size_t)3u * H);
        float orig = e->deep_rt.w2[idx], lp = 0.0f, lm = 0.0f;
        e->deep_rt.w2[idx] = orig + eps;
        router_accum_grad(&e->deep_rt, e->h_deep, 1, 2.5f, ln, z1, a1, tmp_w1, tmp_b1, tmp_w2, tb2, &lp);
        e->deep_rt.w2[idx] = orig - eps;
        router_accum_grad(&e->deep_rt, e->h_deep, 1, 2.5f, ln, z1, a1, tmp_w1, tmp_b1, tmp_w2, tb2, &lm);
        e->deep_rt.w2[idx] = orig;
        float num = (lp - lm) / (2.0f * eps), ana = gw2[idx];
        float err = fabsf(num - ana) / (fabsf(num) + fabsf(ana) + 1e-3f);
        if (err > max_rt_err) max_rt_err = err;
    }

    uint64_t rng = 12345ULL;
    for (size_t i = 0; i < (size_t)V * R; ++i) e->lm_lora.B[i] = rng_normal(&rng) * 0.05f;
    lora_accum_grad(e, e->h_deep, 7u % V, 3.0f, false, du, gA, gB, NULL);

    float max_lo_err = 0.0f;
    for (uint32_t k = 0; k < 8 && k < R * D; ++k) {
        size_t idx = (k * 5u) % ((size_t)R * D);
        float orig = e->lm_lora.A[idx], lp = 0.0f, lm = 0.0f;
        e->lm_lora.A[idx] = orig + eps;
        lora_accum_grad(e, e->h_deep, 7u % V, 3.0f, false, du, tmp_gA, tmp_gB, &lp);
        e->lm_lora.A[idx] = orig - eps;
        lora_accum_grad(e, e->h_deep, 7u % V, 3.0f, false, du, tmp_gA, tmp_gB, &lm);
        e->lm_lora.A[idx] = orig;
        float num = (lp - lm) / (2.0f * eps), ana = gA[idx];
        float err = fabsf(num - ana) / (fabsf(num) + fabsf(ana) + 1e-3f);
        if (err > max_lo_err) max_lo_err = err;
    }
    for (uint32_t k = 0; k < 8 && k < V * R; ++k) {
        size_t idx = (k * 11u) % ((size_t)V * R);
        float orig = e->lm_lora.B[idx], lp = 0.0f, lm = 0.0f;
        e->lm_lora.B[idx] = orig + eps;
        lora_accum_grad(e, e->h_deep, 7u % V, 3.0f, false, du, tmp_gA, tmp_gB, &lp);
        e->lm_lora.B[idx] = orig - eps;
        lora_accum_grad(e, e->h_deep, 7u % V, 3.0f, false, du, tmp_gA, tmp_gB, &lm);
        e->lm_lora.B[idx] = orig;
        float num = (lp - lm) / (2.0f * eps), ana = gB[idx];
        float err = fabsf(num - ana) / (fabsf(num) + fabsf(ana) + 1e-3f);
        if (err > max_lo_err) max_lo_err = err;
    }

    free(ln); free(z1); free(a1); free(gw1); free(gb1); free(gw2);
    free(gA); free(gB); free(du);
    free(tmp_w1); free(tmp_b1); free(tmp_w2); free(tmp_gA); free(tmp_gB);
    if (out_max_rel_err_router) *out_max_rel_err_router = max_rt_err;
    if (out_max_rel_err_lora) *out_max_rel_err_lora = max_lo_err;
    return 0;
}
#endif /* !defined(SPARKY_INFERENCE_ONLY) */
