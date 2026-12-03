#ifndef SPARKY_H
#define SPARKY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPARKY_MAGIC_0 'S'
#define SPARKY_MAGIC_1 'P'
#define SPARKY_MAGIC_2 'K'
#define SPARKY_MAGIC_3 'Y'
#define SPARKY_FORMAT_VERSION 2u
#define SPARKY_HEADER_BYTES 64u

#define SPARKY_QUANT_FP32 0u
#define SPARKY_QUANT_Q8_0 1u
#define SPARKY_QUANT_Q4_0 2u

#define SPARKY_CH_CONTENT   0
#define SPARKY_CH_REASONING 1
#define SPARKY_CH_TOOL      2

#define SPARKY_THINK_AUTO     0
#define SPARKY_THINK_DISABLED 1
#define SPARKY_THINK_ENABLED  2

#define SPARKY_MAX_BUCKETS 128
#define SPARKY_PLATT_DIM   13  /* [rt0..2, log(p1), log(1-p1), margin, has_tools, turn1, log_msgs, last_user, last_tool, json_schema, temp_le_01] */
#define SPARKY_RING_CAP    512
#define SPARKY_MAX_OBS_TOK 128

#define SPARKY_ROLE_UNKNOWN   0u
#define SPARKY_ROLE_USER      1u
#define SPARKY_ROLE_TOOL      2u
#define SPARKY_ROLE_ASSISTANT 3u

/* Packed WASM / ABI request flags for sparky_wasm_draft_ex */
#define SPARKY_REQ_ROLE_MASK       0x03u
#define SPARKY_REQ_HAS_JSON_SCHEMA 0x04u
#define SPARKY_REQ_TEMP_LE_01      0x08u
#define SPARKY_REQ_FORCE_TOOL      0x10u
#define SPARKY_REQ_REASON_EFFORT   0x20u

typedef struct {
    uint32_t n_msgs;           /* Conversation message count (0 = unknown) */
    uint8_t  last_role;        /* SPARKY_ROLE_* */
    bool     has_json_schema;  /* response_format / json_schema present */
    bool     temp_le_01;       /* Explicit 0.0 <= temperature <= 0.1 */
    bool     force_tool;       /* tool_choice == "required" or named function */
    bool     reasoning_effort; /* reasoning_effort in {"low","medium","high"} -> thinking="enabled" */
} sparky_req_meta_t;

/* Sanity bounds protecting 32-bit wasm32 and native loaders against hostile .spky headers */
#define SPARKY_MAX_D_MODEL        16384u
#define SPARKY_MAX_D_FF           65536u
#define SPARKY_MAX_LAYERS         128u
#define SPARKY_MAX_VOCAB          262144u
#define SPARKY_MAX_LORA_RANK      256u
#define SPARKY_MAX_SEQ_LEN        8192u
#define SPARKY_MAX_ROUTER_HIDDEN  4096u
#define SPARKY_MAX_FILE_BYTES     (256u * 1024u * 1024u)

typedef struct {
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_layers;
    uint32_t early_layer;   /* 0-indexed layer for Tap 1 early exit */
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;    /* Input embedding vocabulary size (V_in) */
    uint32_t vocab_out;     /* Output LM-head vocabulary size (0 -> defaults to vocab_size) */
    uint32_t lora_rank;
    uint32_t max_seq_len;
    uint32_t router_hidden; /* typically 256 (or 32-64 for compact WASM) */
    uint32_t quant_mode;    /* SPARKY_QUANT_FP32, SPARKY_QUANT_Q8_0, or SPARKY_QUANT_Q4_0 */
    float    rope_theta;    /* RoPE base (0 -> 10000). Qwen2.5 uses 1000000. */
    float    rms_norm_eps;  /* Backbone RMSNorm epsilon (0 -> 1e-6). Taken from the HF config on export. */
} sparky_config_t;

typedef struct {
    float    scale;
    int8_t   qs[32];
} sparky_q8_block_t;

_Static_assert(sizeof(sparky_q8_block_t) == 36, "sparky_q8_block_t must be 36 bytes");

/* Block-32 symmetric 4-bit quantization: low nibble = elem j (0..15), high nibble = elem j+16, bias +8 */
typedef struct {
    float    scale;
    uint8_t  qs[16];
} sparky_q4_block_t;

_Static_assert(sizeof(sparky_q4_block_t) == 20, "sparky_q4_block_t must be 20 bytes");

/* Either fp32, q8_0, or q4_0 matrix storage (row-major [rows, cols]) */
typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t quant_mode;
    float *f32;
    sparky_q8_block_t *q8;
    sparky_q4_block_t *q4;
} sparky_mat_t;

/* 3-channel Two-Tap router MLP: LayerNorm(D) -> Linear(D, H) -> SiLU -> Linear(H, 3) */
typedef struct {
    uint32_t d_model;
    uint32_t hidden;
    float *ln_w;  /* [D] (frozen during lightweight edge AdamW updates) */
    float *ln_b;  /* [D] */
    float *w1;    /* [H, D] */
    float *b1;    /* [H] */
    float *w2;    /* [3, H] */
    float *b2;    /* [3] */
    /* AdamW state for online continual training */
    float *m_w1, *v_w1, *m_b1, *v_b1;
    float *m_w2, *v_w2, *m_b2, *v_b2;
    uint32_t adam_step;
} sparky_router_mlp_t;

/* Low-rank LoRA adapter on LM head: delta_logits = (alpha/r) * B @ (A @ h) */
typedef struct {
    uint32_t d_in;
    uint32_t d_out;
    uint32_t rank;
    float    alpha;
    float *A;   /* [rank, d_in] */
    float *B;   /* [d_out, rank] */
    float *m_A, *v_A;
    float *m_B, *v_B;
    uint32_t adam_step;
} sparky_lora_t;

typedef struct {
    uint64_t key_hash;        /* FNV-1a 64-bit hash of "model|provider|thinking_mode" */
    float    tau_content_early; /* early-tap content threshold. The "_l10" name meant "after layer 10". */
    float    tau_reason_early;
    float    tau_content_final;
    float    tau_reason_final;
    uint32_t cal_emits;
    uint32_t cal_ok;
    bool     active;
} sparky_bucket_t;

typedef struct {
    float coef[SPARKY_PLATT_DIM];
    float intercept;
    bool  fitted;
} sparky_platt_head_t;

typedef struct {
    sparky_platt_head_t content_early;
    sparky_platt_head_t reason_early;
    sparky_platt_head_t content_final;
    sparky_platt_head_t reason_final;
    sparky_platt_head_t tool_abstain_early;
    float tau_tool_abstain_early;
    sparky_bucket_t buckets[SPARKY_MAX_BUCKETS];
    uint32_t n_buckets;
} sparky_calibrator_t;

typedef struct {
    uint32_t tokens[SPARKY_MAX_OBS_TOK];
    uint32_t n_tokens;
    uint64_t bucket_hash;
    uint32_t n_msgs;
    uint8_t  has_tools;
    uint8_t  last_role;
    uint8_t  has_json_schema;
    uint8_t  temp_le_01;
    uint8_t  thinking_mode;
    uint8_t  route_y;    /* 0=content, 1=reasoning, 2=tool */
    uint32_t target_tok; /* gold token 0 when route_y in {0,1} */
    bool     ambiguous_provider;
} sparky_obs_t;

typedef struct {
    bool     emitted;
    int      channel;         /* SPARKY_CH_CONTENT, SPARKY_CH_REASONING, or SPARKY_CH_TOOL (abstain) */
    uint32_t exit_layer;      /* early_layer+1 or n_layers (0 if pre-layer-0 abstain) */
    uint32_t top_token;
    float    score;           /* calibrated probability */
    float    raw_p1;
    float    margin;
    float    p_tool;
    float    p_reasoning;
    float    effective_tau;
    float    e_rt[3];
    float    d_rt[3];
    uint64_t latency_us;
    const char *abstain_reason;
} sparky_decision_t;

typedef struct {
    uint64_t draft_reqs;
    uint64_t draft_emits;
    uint64_t early_exits; /* stopped after the early layer */
    uint64_t final_exits; /* ran every layer */
    uint64_t obs_ingested;
    uint64_t train_steps;
    uint64_t calib_refits;
    float    last_train_loss;
} sparky_stats_t;

typedef struct sparky_engine sparky_engine_t;

/* Lifecycle */
sparky_engine_t *sparky_create_random(const sparky_config_t *cfg, uint64_t seed);
sparky_engine_t *sparky_load_buffer(const uint8_t *buf, size_t len);
sparky_engine_t *sparky_load_file(const char *path);
int              sparky_save_buffer(const sparky_engine_t *eng, uint8_t **out_buf, size_t *out_len);
int              sparky_save_file(const sparky_engine_t *eng, const char *path);
void             sparky_destroy(sparky_engine_t *eng);

/* Utility helpers */
uint64_t sparky_bucket_hash(const char *model, const char *provider, const char *thinking_mode);
bool     sparky_is_ambiguous_provider(const char *provider);
void     sparky_resolve_sub_provider(const char *provider, const char *upstream_model, char *out, size_t out_cap);

/* Early-exit draft */
int sparky_draft(
    sparky_engine_t *eng,
    const uint32_t *prompt_tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    bool has_tools,
    float tau_override,
    sparky_decision_t *out
);

int sparky_draft_ex(
    sparky_engine_t *eng,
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
);

/* Online training of the routers and the output-head LoRA, then a calibrator refit */
int sparky_observe(
    sparky_engine_t *eng,
    const uint32_t *prompt_tokens,
    uint32_t n_tokens,
    const char *model,
    const char *provider,
    const char *upstream_model,
    const char *thinking_mode,
    bool has_tools,
    int route_y,
    uint32_t target_tok
);

int sparky_observe_ex(
    sparky_engine_t *eng,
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
);

int sparky_train_online(
    sparky_engine_t *eng,
    uint32_t max_steps,
    float lr,
    bool hard_negatives,
    float *out_mean_loss
);

int sparky_refit_calibrator(sparky_engine_t *eng, float target_acc);

/* Inspection & Stats */
sparky_config_t sparky_get_config(const sparky_engine_t *eng);
sparky_stats_t  sparky_get_stats(const sparky_engine_t *eng);

/* Low-level SIMD math (exposed for unit tests & benchmarks) */
void  sparky_q8_0_quantize(const float *src, sparky_q8_block_t *dst, size_t n);
void  sparky_q4_0_quantize(const float *src, sparky_q4_block_t *dst, size_t n);
float sparky_dot_f32(const float *a, const float *b, uint32_t n);
void  sparky_axpy_f32(float *y, const float *x, float a, uint32_t n);
void  sparky_matvec(const sparky_mat_t *M, const float *x, float *y);
void  sparky_gemm_f32_tile(const sparky_mat_t *M, const float *X, uint32_t x_stride, uint32_t T, float *Y, uint32_t y_stride);
void  sparky_gemm_q8_act_tile(const sparky_mat_t *M, const sparky_q8_block_t *X_q8, uint32_t x_bpr, uint32_t T, float *Y, uint32_t y_stride);
void  sparky_rmsnorm(const float *x, const float *w, float *out, uint32_t d, float eps);
void  sparky_rmsnorm_unit(const float *x, float *out, uint32_t d, float eps);
void  sparky_layernorm(const float *x, const float *w, const float *b, float *out, uint32_t d, float eps);
void  sparky_softmax(const float *logits, float *probs, uint32_t n);

/* Numerical gradient verification helpers (exposed for tests) */
int sparky_test_verify_gradients(sparky_engine_t *eng, float *out_max_rel_err_router, float *out_max_rel_err_lora);

#ifdef __cplusplus
}
#endif

#endif /* SPARKY_H */
