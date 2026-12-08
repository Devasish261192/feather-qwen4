#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gguf_mmap.h"
#include "quants_avx2.h"
#include "tokenizer.h"

static double now_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static void rms_norm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
}

static void rms_norm_gated(float *out, const float *x, const float *gate, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i] * sigmoid_f(gate[i]);
}

static void rope_apply(float *x, int rotary_dim, int pos, float theta) {
    int half = rotary_dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = powf(theta, (float)(2 * i) / (float)rotary_dim);
        float ang = (float)pos / freq;
        float c = cosf(ang), s = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

typedef struct {
    const void *data;
    int type;
    int rows, cols;
} mat_t;

static mat_t mat_from_tensor(const gguf_tensor_t *t) {
    mat_t m = { t->data, (int)t->type, (int)t->ne[1], (int)t->ne[0] };
    return m;
}

static mat_t mat_slice_rows(const gguf_tensor_t *t, int row0, int rows) {
    size_t rbytes = ggml_row_bytes((int)t->type, t->ne[0]);
    mat_t m = { (const uint8_t *)t->data + (size_t)row0 * rbytes, (int)t->type, rows, (int)t->ne[0] };
    return m;
}

static float *load_f32_tensor(const gguf_file_t *g, const char *name) {
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) { fprintf(stderr, "Missing tensor: %s\n", name); exit(1); }
    int64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    float *buf = (float *)malloc((size_t)n * sizeof(float));
    dequant_row(t->data, (int)t->type, n, buf);
    return buf;
}

typedef struct {
    float *norm;
    mat_t down;
    mat_t up;
    mat_t inject;
    int has_inject;
} hc_t;

typedef struct {
    int is_attn;
    hc_t attn_hc;
    hc_t ffn_hc;

    /* DeltaNet */
    mat_t dn_qkv, dn_z, dn_b, dn_a, dn_out;
    float *dn_conv, *dn_alog, *dn_dtbias, *dn_norm;

    /* Attention (QSA) */
    mat_t q, k, v, o;
    float *qn, *kn;
    mat_t idx_q, idx_k;
    float *idx_qn, *idx_kn;

    /* MoE */
    mat_t router;
    const uint8_t *gate_exps, *up_exps, *down_exps;
    int gate_exps_type, up_exps_type, down_exps_type;
    size_t gate_exp_bytes, up_exp_bytes, down_exp_bytes;
    mat_t sh_g, sh_u, sh_d;
    float *sh_gate;

    /* PLE (only on ple_layer) */
    mat_t ple_key, ple_val;
    float *ple_norm_k, *ple_norm_q, *ple_norm_conv, *ple_conv;
} layer_t;

typedef struct {
    int n_layers;
    int vocab;
    int hidden;
    int hc_count, hc_width, hc_rank;
    int q_heads, kv_heads, head_dim, rotary_dim;
    float theta, eps;
    int experts, topk, inter, shared_inter;
    int dn_kheads, dn_vheads, dn_kdim, dn_vdim, dn_convk, dn_conv_dim;
    int idx_qheads, idx_kheads, idx_dim, idx_budget, idx_ratio;
    int ple_layer, ple_dim, ple_convk, ngram_size, heads_per_ngram, ngram_heads, ngram_head_dim;
    int eos_id;
    int kv_cap;

    int64_t ple_multipliers[3];
    int64_t ple_head_offsets[16];
    int64_t ple_head_vocab[16];

    const gguf_tensor_t *embed;
    const gguf_tensor_t *ple_table;
    mat_t lm_head;
    hc_t final_hc;
    layer_t *L;

    /* Runtime states */
    float **K, **V, **IK;
    float **DN_rec, **DN_conv;
    int64_t ple_history[2];
    int ple_history_len;
    float *PLE_conv_state;
} model_t;

static void gr_read(const model_t *m, const hc_t *hc, const float *hyper, int S, float *mixed, float *inject) {
    int H = m->hidden, W = m->hc_width, C = m->hc_count, R = m->hc_rank;
    float *norm = (float *)malloc((size_t)S * W * sizeof(float));
    float *low  = (float *)malloc((size_t)S * R * sizeof(float));
    float *mix  = (float *)malloc((size_t)S * W * sizeof(float));

    for (int s = 0; s < S; s++) {
        for (int b = 0; b < C; b++) {
            rms_norm(norm + (int64_t)s * W + (int64_t)b * H,
                     hyper + (int64_t)s * W + (int64_t)b * H,
                     hc->norm + (int64_t)b * H, H, m->eps);
        }
    }
    matmul_q(low, norm, hc->down.data, hc->down.type, S, W, R);
    for (int64_t z = 0; z < (int64_t)S * R; z++) low[z] = silu_f(low[z] / (float)C);
    matmul_q(mix, low, hc->up.data, hc->up.type, S, R, W);
    for (int s = 0; s < S; s++) {
        for (int d = 0; d < H; d++) {
            float v = 0.0f;
            for (int b = 0; b < C; b++) {
                v += sigmoid_f(mix[(int64_t)s * W + (int64_t)b * H + d]) *
                     norm[(int64_t)s * W + (int64_t)b * H + d];
            }
            mixed[(int64_t)s * H + d] = v / (float)C;
        }
    }
    if (inject && hc->has_inject) {
        matmul_q(inject, norm, hc->inject.data, hc->inject.type, S, W, C);
        for (int64_t z = 0; z < (int64_t)S * C; z++) inject[z] = 2.0f * sigmoid_f(inject[z] / (float)C);
    }
    free(norm); free(low); free(mix);
}

static void gr_apply(const model_t *m, float *hyper, const float *block, const float *inject, int S) {
    int H = m->hidden, C = m->hc_count, W = m->hc_width;
    for (int s = 0; s < S; s++) {
        for (int b = 0; b < C; b++) {
            float a = inject[(int64_t)s * C + b];
            for (int d = 0; d < H; d++) {
                hyper[(int64_t)s * W + (int64_t)b * H + d] += a * block[(int64_t)s * H + d];
            }
        }
    }
}

static int64_t ple_hash_row(const model_t *m, int head, int ngram, int64_t cur, int64_t p1, int64_t p2) {
    uint64_t x = (uint64_t)cur * (uint64_t)m->ple_multipliers[0];
    x ^= (uint64_t)p1 * (uint64_t)m->ple_multipliers[1];
    if (ngram == 3) x ^= (uint64_t)p2 * (uint64_t)m->ple_multipliers[2];
    int64_t sx = (int64_t)x;
    int64_t mod = m->ple_head_vocab[head];
    int64_t r = sx % mod;
    if (r < 0) r += mod;
    return m->ple_head_offsets[head] + r;
}

static void ple_forward(model_t *m, const int *ids, int S, const float *hyper, float *out) {
    const layer_t *l = &m->L[m->ple_layer];
    int H = m->hidden, C = m->hc_count, W = m->hc_width, E = m->ple_dim;
    int state_len = (m->ple_convk - 1) * m->ngram_size;
    size_t ple_row_bytes = ggml_row_bytes((int)m->ple_table->type, m->ngram_head_dim);

    float *emb   = (float *)malloc((size_t)E * sizeof(float));
    float *keys  = (float *)malloc((size_t)W * sizeof(float));
    float *val   = (float *)malloc((size_t)H * sizeof(float));
    float *kn    = (float *)malloc((size_t)W * sizeof(float));
    float *qn    = (float *)malloc((size_t)W * sizeof(float));
    float *gated = (float *)malloc((size_t)W * sizeof(float));
    float *norm  = (float *)malloc((size_t)W * sizeof(float));

    for (int s = 0; s < S; s++) {
        int64_t p1 = m->ple_history_len >= 1 ? m->ple_history[m->ple_history_len - 1] : m->eos_id;
        int64_t p2 = m->ple_history_len >= 2 ? m->ple_history[m->ple_history_len - 2] : m->eos_id;
        for (int h = 0; h < m->ngram_heads; h++) {
            int ng = h < m->heads_per_ngram ? 2 : 3;
            int64_t row = ple_hash_row(m, h, ng, ids[s], p1, p2);
            dequant_row(m->ple_table->data + (size_t)row * ple_row_bytes,
                        (int)m->ple_table->type, m->ngram_head_dim,
                        emb + (int64_t)h * m->ngram_head_dim);
        }
        if (ids[s] == m->eos_id) m->ple_history_len = 0;
        else if (m->ple_history_len == 0) { m->ple_history[0] = ids[s]; m->ple_history_len = 1; }
        else if (m->ple_history_len == 1) { m->ple_history[1] = ids[s]; m->ple_history_len = 2; }
        else { m->ple_history[0] = m->ple_history[1]; m->ple_history[1] = ids[s]; }

        matmul_q(keys, emb, l->ple_key.data, l->ple_key.type, 1, E, W);
        matmul_q(val,  emb, l->ple_val.data, l->ple_val.type, 1, E, H);

        for (int b = 0; b < C; b++) {
            rms_norm(kn + (int64_t)b * H, keys + (int64_t)b * H, l->ple_norm_k + (int64_t)b * H, H, m->eps);
            rms_norm(qn + (int64_t)b * H, hyper + (int64_t)s * W + (int64_t)b * H, l->ple_norm_q + (int64_t)b * H, H, m->eps);
            float dot = vec_dot_f32_avx2(kn + (int64_t)b * H, qn + (int64_t)b * H, H) / sqrtf((float)H);
            float shaped = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
            float g = sigmoid_f(shaped);
            for (int d = 0; d < H; d++) gated[(int64_t)b * H + d] = g * val[d];
            rms_norm(norm + (int64_t)b * H, gated + (int64_t)b * H, l->ple_norm_conv + (int64_t)b * H, H, m->eps);
        }
        for (int d = 0; d < W; d++) {
            float a = l->ple_conv[(int64_t)d * m->ple_convk + m->ple_convk - 1] * norm[d];
            float *rg = m->PLE_conv_state + (int64_t)d * state_len;
            for (int k = 0; k < m->ple_convk - 1; k++) {
                a += l->ple_conv[(int64_t)d * m->ple_convk + k] * rg[k * m->ngram_size];
            }
            out[(int64_t)s * W + d] = gated[d] + silu_f(a);
            for (int k = 0; k < state_len - 1; k++) rg[k] = rg[k + 1];
            rg[state_len - 1] = norm[d];
        }
    }

    free(emb); free(keys); free(val); free(kn); free(qn); free(gated); free(norm);
}

static void deltanet_forward(model_t *m, int layer, const float *x, int S, float *out) {
    const layer_t *l = &m->L[layer];
    int H = m->hidden, VH = m->dn_vheads, KH = m->dn_kheads;
    int KD = m->dn_kdim, VD = m->dn_vdim, CD = m->dn_conv_dim, CK = m->dn_convk;
    int V = VH * VD, K = KH * KD;

    float *qkv  = (float *)malloc((size_t)S * CD * sizeof(float));
    float *z    = (float *)malloc((size_t)S * V * sizeof(float));
    float *bb   = (float *)malloc((size_t)S * VH * sizeof(float));
    float *aa   = (float *)malloc((size_t)S * VH * sizeof(float));
    float *convs = (float *)malloc((size_t)S * CD * sizeof(float));
    float *norm = (float *)malloc((size_t)S * V * sizeof(float));

    matmul_q(qkv, x, l->dn_qkv.data, l->dn_qkv.type, S, H, CD);
    matmul_q(z,   x, l->dn_z.data,   l->dn_z.type,   S, H, V);
    matmul_q(bb,  x, l->dn_b.data,   l->dn_b.type,   S, H, VH);
    matmul_q(aa,  x, l->dn_a.data,   l->dn_a.type,   S, H, VH);

    float *rec  = m->DN_rec[layer];
    float *ring = m->DN_conv[layer];

    #pragma omp parallel
    {
        int d;
        #pragma omp for schedule(static)
        for (d = 0; d < CD; d++) {
            float *hist = ring + (int64_t)d * (CK - 1);
            for (int s = 0; s < S; s++) {
                float cur = qkv[(int64_t)s * CD + d];
                float val = l->dn_conv[(int64_t)d * CK + CK - 1] * cur;
                for (int tap = 0; tap < CK - 1; tap++) val += l->dn_conv[(int64_t)d * CK + tap] * hist[tap];
                convs[(int64_t)s * CD + d] = silu_f(val);
                for (int tap = 0; tap < CK - 2; tap++) hist[tap] = hist[tap + 1];
                hist[CK - 2] = cur;
            }
        }

        int h;
        #pragma omp for schedule(static)
        for (h = 0; h < VH; h++) {
            float qh[256], kh[256], prev[256], delta[256], curr[256];
            int kh_of = h % KH;
            float *state = rec + (int64_t)h * KD * VD;
            for (int s = 0; s < S; s++) {
                const float *qi = convs + (int64_t)s * CD;
                const float *ki = qi + K;
                const float *vi = qi + 2 * K;
                memcpy(qh, qi + (int64_t)kh_of * KD, (size_t)KD * sizeof(float));
                memcpy(kh, ki + (int64_t)kh_of * KD, (size_t)KD * sizeof(float));
                double qsum = 1e-6, ksum = 1e-6;
                for (int d = 0; d < KD; d++) { qsum += (double)qh[d] * qh[d]; ksum += (double)kh[d] * kh[d]; }
                float qsc = 1.0f / sqrtf((float)qsum) / sqrtf((float)KD);
                float ksc = 1.0f / sqrtf((float)ksum);
                for (int d = 0; d < KD; d++) { qh[d] *= qsc; kh[d] *= ksc; }

                const float *vh = vi + (int64_t)h * VD;
                float alpha = expf(l->dn_alog[h] * softplus_f(aa[(int64_t)s * VH + h] + l->dn_dtbias[h]));
                float beta  = sigmoid_f(bb[(int64_t)s * VH + h]);

                for (int v = 0; v < VD; v++) prev[v] = 0.0f;
                for (int d = 0; d < KD; d++) {
                    float *row = state + (int64_t)d * VD;
                    float kd = kh[d];
                    for (int v = 0; v < VD; v++) {
                        row[v] *= alpha;
                        prev[v] += kd * row[v];
                    }
                }
                for (int v = 0; v < VD; v++) {
                    delta[v] = (vh[v] - prev[v]) * beta;
                    curr[v] = 0.0f;
                }
                for (int d = 0; d < KD; d++) {
                    float *row = state + (int64_t)d * VD;
                    float kd = kh[d], qd = qh[d];
                    for (int v = 0; v < VD; v++) {
                        row[v] += kd * delta[v];
                        curr[v] += qd * row[v];
                    }
                }
                rms_norm_gated(norm + (int64_t)s * V + (int64_t)h * VD,
                               curr, z + (int64_t)s * V + (int64_t)h * VD,
                               l->dn_norm, VD, m->eps);
            }
        }
    }

    matmul_q(out, norm, l->dn_out.data, l->dn_out.type, S, V, H);
    free(qkv); free(z); free(bb); free(aa); free(convs); free(norm);
}

typedef struct { float score; int block; } qsa_blk_t;
static int cmp_qsa_blk_desc(const void *a, const void *b) {
    float sa = ((const qsa_blk_t *)a)->score, sb = ((const qsa_blk_t *)b)->score;
    return (sb > sa) - (sb < sa);
}

static void attention_forward(model_t *m, int layer, const float *x, int S, int pos_base, float *out) {
    const layer_t *l = &m->L[layer];
    int H = m->hidden, QH = m->q_heads, KVH = m->kv_heads, D = m->head_dim;
    int IQ = m->idx_qheads, ID = m->idx_dim, R = m->idx_ratio;
    int maxsel = m->idx_budget + R - 1;

    float *qp = (float *)malloc((size_t)S * QH * 2 * D * sizeof(float));
    float *kp = (float *)malloc((size_t)S * KVH * D * sizeof(float));
    float *vp = (float *)malloc((size_t)S * KVH * D * sizeof(float));
    float *iq = (float *)malloc((size_t)S * IQ * ID * sizeof(float));
    float *ik = (float *)malloc((size_t)S * ID * sizeof(float));

    matmul_q(qp, x, l->q.data, l->q.type, S, H, QH * 2 * D);
    matmul_q(kp, x, l->k.data, l->k.type, S, H, KVH * D);
    matmul_q(vp, x, l->v.data, l->v.type, S, H, KVH * D);
    matmul_q(iq, x, l->idx_q.data, l->idx_q.type, S, H, IQ * ID);
    matmul_q(ik, x, l->idx_k.data, l->idx_k.type, S, H, ID);

    float *Kl = m->K[layer], *Vl = m->V[layer], *IKl = m->IK[layer];
    for (int s = 0; s < S; s++) {
        int pos = pos_base + s;
        for (int h = 0; h < KVH; h++) {
            float *kh = kp + ((int64_t)s * KVH + h) * D;
            float *vh = vp + ((int64_t)s * KVH + h) * D;
            rms_norm(kh, kh, l->kn, D, m->eps);
            rope_apply(kh, m->rotary_dim, pos, m->theta);
            memcpy(Kl + ((int64_t)h * m->kv_cap + pos) * D, kh, (size_t)D * sizeof(float));
            memcpy(Vl + ((int64_t)h * m->kv_cap + pos) * D, vh, (size_t)D * sizeof(float));
        }
        memcpy(IKl + (int64_t)pos * ID, ik + (int64_t)s * ID, (size_t)ID * sizeof(float));
    }

    float *heads = (float *)calloc((size_t)S * QH * D, sizeof(float));
    float *pool  = (float *)malloc((size_t)ID * sizeof(float));
    int   *sel   = (int *)malloc((size_t)maxsel * sizeof(int));

    for (int s = 0; s < S; s++) {
        int pos = pos_base + s;
        int visible = pos + 1;
        int blocks = visible / R;
        int tail = blocks * R;
        int take = blocks < m->idx_budget / R ? blocks : m->idx_budget / R;

        for (int h = 0; h < IQ; h++) {
            float *qh = iq + ((int64_t)s * IQ + h) * ID;
            rms_norm(qh, qh, l->idx_qn, ID, m->eps);
            rope_apply(qh, m->rotary_dim, pos, m->theta);
        }

        int nsel = 0;
        if (blocks > 0) {
            qsa_blk_t *rk = (qsa_blk_t *)malloc((size_t)blocks * sizeof(qsa_blk_t));
            for (int b = 0; b < blocks; b++) {
                memset(pool, 0, (size_t)ID * sizeof(float));
                for (int r = 0; r < R; r++) {
                    const float *raw = IKl + (int64_t)(b * R + r) * ID;
                    for (int d = 0; d < ID; d++) pool[d] += raw[d] / (float)R;
                }
                rms_norm(pool, pool, l->idx_kn, ID, m->eps);
                rope_apply(pool, m->rotary_dim, b * R, m->theta);
                float score = 0.0f;
                for (int h = 0; h < IQ; h++) {
                    float a = vec_dot_f32_avx2(iq + ((int64_t)s * IQ + h) * ID, pool, ID);
                    if (a > 0.0f) score += a;
                }
                rk[b].score = score / sqrtf((float)ID);
                rk[b].block = b;
            }
            qsort(rk, (size_t)blocks, sizeof(qsa_blk_t), cmp_qsa_blk_desc);
            for (int z = 0; z < take; z++) {
                for (int r = 0; r < R; r++) sel[nsel++] = rk[z].block * R + r;
            }
            free(rk);
        }
        for (int t = tail; t < visible; t++) sel[nsel++] = t;

        int G = QH / KVH;
        int h;
        #pragma omp parallel for schedule(static)
        for (h = 0; h < QH; h++) {
            int kv = h / G;
            float qh[256];
            const float *qraw = qp + ((int64_t)s * QH + h) * 2 * D;
            memcpy(qh, qraw, (size_t)D * sizeof(float));
            rms_norm(qh, qh, l->qn, D, m->eps);
            rope_apply(qh, m->rotary_dim, pos, m->theta);

            float *sc = (float *)malloc((size_t)nsel * sizeof(float));
            float mx = -1e30f;
            float inv_sqrt_d = 1.0f / sqrtf((float)D);
            for (int j = 0; j < nsel; j++) {
                const float *kh = Kl + ((int64_t)kv * m->kv_cap + sel[j]) * D;
                float a = vec_dot_f32_avx2(qh, kh, D) * inv_sqrt_d;
                sc[j] = a;
                if (a > mx) mx = a;
            }
            float den = 0.0f;
            for (int j = 0; j < nsel; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
            float *oh = heads + ((int64_t)s * QH + h) * D;
            for (int j = 0; j < nsel; j++) {
                float a = sc[j] / den;
                const float *vh = Vl + ((int64_t)kv * m->kv_cap + sel[j]) * D;
                for (int d = 0; d < D; d++) oh[d] += a * vh[d];
            }
            for (int d = 0; d < D; d++) oh[d] *= sigmoid_f(qraw[D + d]);
            free(sc);
        }
    }

    matmul_q(out, heads, l->o.data, l->o.type, S, QH * D, H);
    free(qp); free(kp); free(vp); free(iq); free(ik); free(heads); free(pool); free(sel);
}

static void moe_select_topk(const float *logits, int E, int K, int *idx_out, float *gates_out) {
    float *probs = (float *)malloc((size_t)E * sizeof(float));
    float mx = logits[0];
    for (int e = 1; e < E; e++) if (logits[e] > mx) mx = logits[e];
    for (int e = 0; e < E; e++) probs[e] = expf(logits[e] - mx);

    float val[16];
    for (int z = 0; z < K; z++) {
        int best = -1; float bv = -1.0f;
        for (int e = 0; e < E; e++) {
            int used = 0;
            for (int j = 0; j < z; j++) if (idx_out[j] == e) { used = 1; break; }
            if (!used && probs[e] > bv) { bv = probs[e]; best = e; }
        }
        idx_out[z] = best;
        val[z] = probs[best];
    }
    double top = 0.0;
    for (int z = 0; z < K; z++) top += val[z];
    for (int z = 0; z < K; z++) gates_out[z] = (float)(val[z] / top);
    free(probs);
}

static void moe_forward(model_t *m, int layer, const float *x, int S, float *out) {
    const layer_t *l = &m->L[layer];
    int H = m->hidden, E = m->experts, K = m->topk, I = m->inter, SI = m->shared_inter;

    if (S == 1) {
        float *logits = (float *)malloc((size_t)E * sizeof(float));
        float *sh     = (float *)malloc((size_t)SI * sizeof(float));
        float *eh     = (float *)malloc((size_t)I * sizeof(float));

        matmul_q(logits, x, l->router.data, l->router.type, 1, H, E);
        int idx[16]; float gates[16];
        moe_select_topk(logits, E, K, idx, gates);
        float sh_gate_val = sigmoid_f(vec_dot_f32_avx2(x, l->sh_gate, H));

        size_t sh_g_rb = ggml_row_bytes(l->sh_g.type, H);
        size_t sh_u_rb = ggml_row_bytes(l->sh_u.type, H);
        size_t sh_d_rb = ggml_row_bytes(l->sh_d.type, SI);
        size_t g_rb    = ggml_row_bytes(l->gate_exps_type, H);
        size_t u_rb    = ggml_row_bytes(l->up_exps_type, H);
        size_t d_rb    = ggml_row_bytes(l->down_exps_type, I);

        const uint8_t *sh_gp = (const uint8_t *)l->sh_g.data;
        const uint8_t *sh_up = (const uint8_t *)l->sh_u.data;
        const uint8_t *sh_dp = (const uint8_t *)l->sh_d.data;

        #pragma omp parallel
        {
            int j, d;
            /* Shared expert: fused gate + up + silu */
            #pragma omp for schedule(static)
            for (j = 0; j < SI; j++) {
                float gv = vec_dot_row(sh_gp + (size_t)j * sh_g_rb, l->sh_g.type, x, H);
                float uv = vec_dot_row(sh_up + (size_t)j * sh_u_rb, l->sh_u.type, x, H);
                sh[j] = silu_f(gv) * uv;
            }
            /* Shared expert: down -> initialize out[d] */
            #pragma omp for schedule(static)
            for (d = 0; d < H; d++) {
                out[d] = sh_gate_val * vec_dot_row(sh_dp + (size_t)d * sh_d_rb, l->sh_d.type, sh, SI);
            }
            /* Routed experts: fused gate + up + silu, then down accumulate */
            for (int z = 0; z < K; z++) {
                int e = idx[z];
                float gz = gates[z];
                const uint8_t *gp = (const uint8_t *)l->gate_exps + (size_t)e * l->gate_exp_bytes;
                const uint8_t *up = (const uint8_t *)l->up_exps   + (size_t)e * l->up_exp_bytes;
                const uint8_t *dp = (const uint8_t *)l->down_exps + (size_t)e * l->down_exp_bytes;

                #pragma omp for schedule(static)
                for (j = 0; j < I; j++) {
                    float gv = vec_dot_row(gp + (size_t)j * g_rb, l->gate_exps_type, x, H);
                    float uv = vec_dot_row(up + (size_t)j * u_rb, l->up_exps_type,   x, H);
                    eh[j] = silu_f(gv) * uv;
                }
                #pragma omp for schedule(static)
                for (d = 0; d < H; d++) {
                    out[d] += gz * vec_dot_row(dp + (size_t)d * d_rb, l->down_exps_type, eh, I);
                }
            }
        }

        free(logits); free(sh); free(eh);
        return;
    }

    /* Batched prefill (S > 1): group tokens by expert so each active expert is read once */
    float *all_logits = (float *)malloc((size_t)S * E * sizeof(float));
    float *sg         = (float *)malloc((size_t)S * SI * sizeof(float));
    float *su         = (float *)malloc((size_t)S * SI * sizeof(float));
    float *sh         = (float *)malloc((size_t)S * SI * sizeof(float));
    float *shared     = (float *)malloc((size_t)S * H * sizeof(float));

    matmul_q(all_logits, x, l->router.data, l->router.type, S, H, E);

    /* Shared expert batched across all S tokens */
    matmul_q(sg, x, l->sh_g.data, l->sh_g.type, S, H, SI);
    matmul_q(su, x, l->sh_u.data, l->sh_u.type, S, H, SI);
    for (int64_t j = 0; j < (int64_t)S * SI; j++) sh[j] = silu_f(sg[j]) * su[j];
    matmul_q(shared, sh, l->sh_d.data, l->sh_d.type, S, SI, H);
    for (int s = 0; s < S; s++) {
        float sh_gate_val = sigmoid_f(vec_dot_f32_avx2(x + (int64_t)s * H, l->sh_gate, H));
        float *ys = out + (int64_t)s * H;
        const float *sh_s = shared + (int64_t)s * H;
        for (int d = 0; d < H; d++) ys[d] = sh_gate_val * sh_s[d];
    }

    /* Route all S tokens and count per-expert assignments */
    int   *tok_idx   = (int *)malloc((size_t)S * K * sizeof(int));
    float *tok_gates = (float *)malloc((size_t)S * K * sizeof(float));
    int   *exp_cnt   = (int *)calloc((size_t)E, sizeof(int));
    for (int s = 0; s < S; s++) {
        moe_select_topk(all_logits + (int64_t)s * E, E, K, tok_idx + s * K, tok_gates + s * K);
        for (int z = 0; z < K; z++) exp_cnt[tok_idx[s * K + z]]++;
    }

    int   *exp_off  = (int *)malloc((size_t)E * sizeof(int));
    int   *exp_pos  = (int *)calloc((size_t)E, sizeof(int));
    int    total_assign = S * K;
    int   *bin_tok  = (int *)malloc((size_t)total_assign * sizeof(int));
    float *bin_gate = (float *)malloc((size_t)total_assign * sizeof(float));
    int off = 0;
    for (int e = 0; e < E; e++) { exp_off[e] = off; off += exp_cnt[e]; }
    for (int s = 0; s < S; s++) {
        for (int z = 0; z < K; z++) {
            int e = tok_idx[s * K + z];
            int p = exp_off[e] + exp_pos[e]++;
            bin_tok[p]  = s;
            bin_gate[p] = tok_gates[s * K + z];
        }
    }

    int max_cnt = 1;
    for (int e = 0; e < E; e++) if (exp_cnt[e] > max_cnt) max_cnt = exp_cnt[e];

    float *x_exp = (float *)malloc((size_t)max_cnt * H * sizeof(float));
    float *eg    = (float *)malloc((size_t)max_cnt * I * sizeof(float));
    float *eu    = (float *)malloc((size_t)max_cnt * I * sizeof(float));
    float *eh    = (float *)malloc((size_t)max_cnt * I * sizeof(float));
    float *eo    = (float *)malloc((size_t)max_cnt * H * sizeof(float));

    for (int e = 0; e < E; e++) {
        int cnt = exp_cnt[e];
        if (cnt == 0) continue;
        int base = exp_off[e];
        for (int c = 0; c < cnt; c++) {
            memcpy(x_exp + (int64_t)c * H, x + (int64_t)bin_tok[base + c] * H, (size_t)H * sizeof(float));
        }
        const void *g_ptr = l->gate_exps + (size_t)e * l->gate_exp_bytes;
        const void *u_ptr = l->up_exps   + (size_t)e * l->up_exp_bytes;
        const void *d_ptr = l->down_exps + (size_t)e * l->down_exp_bytes;
        matmul_q(eg, x_exp, g_ptr, l->gate_exps_type, cnt, H, I);
        matmul_q(eu, x_exp, u_ptr, l->up_exps_type,   cnt, H, I);
        for (int64_t j = 0; j < (int64_t)cnt * I; j++) eh[j] = silu_f(eg[j]) * eu[j];
        matmul_q(eo, eh, d_ptr, l->down_exps_type, cnt, I, H);
        for (int c = 0; c < cnt; c++) {
            float *ys = out + (int64_t)bin_tok[base + c] * H;
            const float *eo_c = eo + (int64_t)c * H;
            float gz = bin_gate[base + c];
            for (int d = 0; d < H; d++) ys[d] += gz * eo_c[d];
        }
    }

    free(all_logits); free(sg); free(su); free(sh); free(shared);
    free(tok_idx); free(tok_gates); free(exp_cnt); free(exp_off); free(exp_pos);
    free(bin_tok); free(bin_gate); free(x_exp); free(eg); free(eu); free(eh); free(eo);
}

static void model_forward(model_t *m, const int *ids, int S, int pos_base, float *logits_out) {
    int H = m->hidden, W = m->hc_width, C = m->hc_count;
    float *hyper  = (float *)malloc((size_t)S * W * sizeof(float));
    float *mixed  = (float *)malloc((size_t)S * H * sizeof(float));
    float *inject = (float *)malloc((size_t)S * C * sizeof(float));
    float *block  = (float *)malloc((size_t)S * H * sizeof(float));

    size_t emb_rbytes = ggml_row_bytes((int)m->embed->type, H);
    for (int s = 0; s < S; s++) {
        float *e = hyper + (int64_t)s * W;
        dequant_row(m->embed->data + (size_t)ids[s] * emb_rbytes, (int)m->embed->type, H, e);
        for (int b = 1; b < C; b++) memcpy(e + (int64_t)b * H, e, (size_t)H * sizeof(float));
    }

    for (int i = 0; i < m->n_layers; i++) {
        if (i == m->ple_layer) {
            float *ple = (float *)malloc((size_t)S * W * sizeof(float));
            ple_forward(m, ids, S, hyper, ple);
            for (int64_t z = 0; z < (int64_t)S * W; z++) hyper[z] += ple[z];
            free(ple);
        }
        gr_read(m, &m->L[i].attn_hc, hyper, S, mixed, inject);
        if (m->L[i].is_attn) attention_forward(m, i, mixed, S, pos_base, block);
        else                 deltanet_forward(m, i, mixed, S, block);
        gr_apply(m, hyper, block, inject, S);

        gr_read(m, &m->L[i].ffn_hc, hyper, S, mixed, inject);
        moe_forward(m, i, mixed, S, block);
        gr_apply(m, hyper, block, inject, S);
    }

    gr_read(m, &m->final_hc, hyper, S, mixed, NULL);
    matmul_q(logits_out, mixed + (int64_t)(S - 1) * H, m->lm_head.data, m->lm_head.type, 1, H, m->vocab);

    free(hyper); free(mixed); free(inject); free(block);
}

static int model_init(model_t *m, const gguf_file_t *g, int kv_cap) {
    memset(m, 0, sizeof(*m));
    int64_t total_blks = gguf_kv_i64(g, "qwen4exp.block_count", 41);
    int64_t nextn      = gguf_kv_i64(g, "qwen4exp.nextn_predict_layers", 1);
    m->n_layers   = (int)(total_blks - nextn);
    m->hidden     = (int)gguf_kv_i64(g, "qwen4exp.embedding_length", 2048);
    m->hc_count   = (int)gguf_kv_i64(g, "qwen4exp.hyper_connection.count", 4);
    m->hc_width   = m->hc_count * m->hidden;
    m->hc_rank    = (int)gguf_kv_i64(g, "qwen4exp.hyper_connection.low_rank", 256);
    m->q_heads    = (int)gguf_kv_i64(g, "qwen4exp.attention.head_count", 16);
    m->kv_heads   = (int)gguf_kv_i64(g, "qwen4exp.attention.head_count_kv", 2);
    m->head_dim   = (int)gguf_kv_i64(g, "qwen4exp.attention.key_length", 256);
    m->rotary_dim = (int)gguf_kv_i64(g, "qwen4exp.rope.dimension_count", 64);
    m->theta      = (float)gguf_kv_f64(g, "qwen4exp.rope.freq_base", 10000000.0);
    m->eps        = (float)gguf_kv_f64(g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    m->experts    = (int)gguf_kv_i64(g, "qwen4exp.expert_count", 256);
    m->topk       = (int)gguf_kv_i64(g, "qwen4exp.expert_used_count", 8);
    m->inter      = (int)gguf_kv_i64(g, "qwen4exp.expert_feed_forward_length", 512);
    m->shared_inter = (int)gguf_kv_i64(g, "qwen4exp.expert_shared_feed_forward_length", 512);

    m->dn_kheads  = (int)gguf_kv_i64(g, "qwen4exp.ssm.group_count", 16);
    m->dn_vheads  = (int)gguf_kv_i64(g, "qwen4exp.ssm.time_step_rank", 32);
    m->dn_kdim    = (int)gguf_kv_i64(g, "qwen4exp.ssm.state_size", 128);
    m->dn_vdim    = m->dn_kdim;
    m->dn_convk   = (int)gguf_kv_i64(g, "qwen4exp.ssm.conv_kernel", 4);
    m->dn_conv_dim = 2 * m->dn_kheads * m->dn_kdim + m->dn_vheads * m->dn_vdim;

    m->idx_qheads = (int)gguf_kv_i64(g, "qwen4exp.attention.indexer.head_count", 4);
    m->idx_kheads = 1;
    m->idx_dim    = (int)gguf_kv_i64(g, "qwen4exp.attention.indexer.key_length", 128);
    m->idx_budget = (int)gguf_kv_i64(g, "qwen4exp.attention.indexer.top_k", 2048);

    const gguf_kv_t *pl = gguf_get_kv(g, "qwen4exp.ple.layers");
    m->ple_layer       = (pl && pl->arr && pl->n > 0) ? ((int32_t *)pl->arr)[0] : 1;
    m->ngram_size      = (int)gguf_kv_i64(g, "qwen4exp.ple.ngram_size", 3);
    m->heads_per_ngram = (int)gguf_kv_i64(g, "qwen4exp.ple.heads_per_ngram", 8);
    m->ngram_heads     = m->heads_per_ngram * (m->ngram_size - 1);
    m->ngram_head_dim  = (int)gguf_kv_i64(g, "qwen4exp.embedding_length_per_layer_input", 128);
    m->ple_dim         = m->ngram_heads * m->ngram_head_dim;
    m->ple_convk       = (int)gguf_kv_i64(g, "qwen4exp.ple.conv_kernel", 4);
    m->eos_id          = (int)gguf_kv_i64(g, "qwen4exp.ple.eos_token_id", 248044);
    m->kv_cap          = kv_cap;

    const gguf_kv_t *pm = gguf_get_kv(g, "qwen4exp.ple.layer_multipliers");
    const gguf_kv_t *po = gguf_get_kv(g, "qwen4exp.ple.head_offsets");
    const gguf_kv_t *pv = gguf_get_kv(g, "qwen4exp.ple.head_vocab_sizes");
    if (pm && pm->arr) memcpy(m->ple_multipliers, pm->arr, 3 * sizeof(int64_t));
    if (po && po->arr) memcpy(m->ple_head_offsets, po->arr, 16 * sizeof(int64_t));
    if (pv && pv->arr) memcpy(m->ple_head_vocab, pv->arr, 16 * sizeof(int64_t));

    m->embed     = gguf_find_tensor(g, "token_embd.weight");
    m->ple_table = gguf_find_tensor(g, "per_layer_token_embd.weight");
    const gguf_tensor_t *lm = gguf_find_tensor(g, "output.weight");
    if (!m->embed || !m->ple_table || !lm) { fprintf(stderr, "Missing core tensors\n"); return -1; }
    m->lm_head = mat_from_tensor(lm);
    m->vocab   = (int)lm->ne[1];

    m->final_hc.norm = load_f32_tensor(g, "output_hc_norm.weight");
    m->final_hc.down = mat_from_tensor(gguf_find_tensor(g, "output_hc_down.weight"));
    m->final_hc.up   = mat_from_tensor(gguf_find_tensor(g, "output_hc_up.weight"));
    m->final_hc.has_inject = 0;

    const gguf_kv_t *rec_kv = gguf_get_kv(g, "qwen4exp.attention.recurrent_layers");
    const gguf_kv_t *cr_kv  = gguf_get_kv(g, "qwen4exp.attention.compress_ratios");
    const uint8_t *rec_arr  = rec_kv ? (const uint8_t *)rec_kv->arr : NULL;
    const int32_t *cr_arr   = cr_kv  ? (const int32_t *)cr_kv->arr : NULL;

    m->L = (layer_t *)calloc((size_t)m->n_layers, sizeof(layer_t));
    m->K  = (float **)calloc((size_t)m->n_layers, sizeof(float *));
    m->V  = (float **)calloc((size_t)m->n_layers, sizeof(float *));
    m->IK = (float **)calloc((size_t)m->n_layers, sizeof(float *));
    m->DN_rec  = (float **)calloc((size_t)m->n_layers, sizeof(float *));
    m->DN_conv = (float **)calloc((size_t)m->n_layers, sizeof(float *));

    char nm[128];
    for (int i = 0; i < m->n_layers; i++) {
        layer_t *l = &m->L[i];
        l->is_attn = rec_arr ? !rec_arr[i] : ((i % 4) == 3);
        if (l->is_attn && cr_arr && cr_arr[i] > 0 && m->idx_ratio == 0) m->idx_ratio = cr_arr[i];

        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", i); l->attn_hc.norm = load_f32_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", i);   l->attn_hc.up = mat_from_tensor(gguf_find_tensor(g, nm));
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", i);
        const gguf_tensor_t *hca = gguf_find_tensor(g, nm);
        l->attn_hc.down = mat_slice_rows(hca, 0, m->hc_rank);
        l->attn_hc.inject = mat_slice_rows(hca, m->hc_rank, m->hc_count);
        l->attn_hc.has_inject = 1;

        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", i); l->ffn_hc.norm = load_f32_tensor(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", i);   l->ffn_hc.up = mat_from_tensor(gguf_find_tensor(g, nm));
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", i);
        const gguf_tensor_t *hcf = gguf_find_tensor(g, nm);
        l->ffn_hc.down = mat_slice_rows(hcf, 0, m->hc_rank);
        l->ffn_hc.inject = mat_slice_rows(hcf, m->hc_rank, m->hc_count);
        l->ffn_hc.has_inject = 1;

        if (l->is_attn) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", i); l->q = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", i); l->k = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", i); l->v = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", i); l->o = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", i); l->qn = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", i); l->kn = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_proj.weight", i); l->idx_q = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_proj.weight", i); l->idx_k = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", i); l->idx_qn = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", i); l->idx_kn = load_f32_tensor(g, nm);

            m->K[i]  = (float *)calloc((size_t)m->kv_heads * kv_cap * m->head_dim, sizeof(float));
            m->V[i]  = (float *)calloc((size_t)m->kv_heads * kv_cap * m->head_dim, sizeof(float));
            m->IK[i] = (float *)calloc((size_t)kv_cap * m->idx_dim, sizeof(float));
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", i);
            const gguf_tensor_t *qg = gguf_find_tensor(g, nm);
            l->dn_qkv = mat_slice_rows(qg, 0, m->dn_conv_dim);
            l->dn_z   = mat_slice_rows(qg, m->dn_conv_dim, m->dn_vheads * m->dn_vdim);

            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", i);
            const gguf_tensor_t *ba = gguf_find_tensor(g, nm);
            l->dn_b = mat_slice_rows(ba, 0, m->dn_vheads);
            l->dn_a = mat_slice_rows(ba, m->dn_vheads, m->dn_vheads);

            snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", i);    l->dn_out = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", i); l->dn_conv = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_a", i);             l->dn_alog = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", i);       l->dn_dtbias = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", i);   l->dn_norm = load_f32_tensor(g, nm);

            m->DN_rec[i]  = (float *)calloc((size_t)m->dn_vheads * m->dn_kdim * m->dn_vdim, sizeof(float));
            m->DN_conv[i] = (float *)calloc((size_t)m->dn_conv_dim * (m->dn_convk - 1), sizeof(float));
        }

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", i); l->router = mat_from_tensor(gguf_find_tensor(g, nm));
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", i);
        const gguf_tensor_t *ge = gguf_find_tensor(g, nm);
        l->gate_exps = ge->data; l->gate_exps_type = (int)ge->type;
        l->gate_exp_bytes = (size_t)ge->ne[1] * ggml_row_bytes((int)ge->type, ge->ne[0]);

        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", i);
        const gguf_tensor_t *ue = gguf_find_tensor(g, nm);
        l->up_exps = ue->data; l->up_exps_type = (int)ue->type;
        l->up_exp_bytes = (size_t)ue->ne[1] * ggml_row_bytes((int)ue->type, ue->ne[0]);

        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", i);
        const gguf_tensor_t *de = gguf_find_tensor(g, nm);
        l->down_exps = de->data; l->down_exps_type = (int)de->type;
        l->down_exp_bytes = (size_t)de->ne[1] * ggml_row_bytes((int)de->type, de->ne[0]);

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", i); l->sh_g = mat_from_tensor(gguf_find_tensor(g, nm));
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", i);   l->sh_u = mat_from_tensor(gguf_find_tensor(g, nm));
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", i); l->sh_d = mat_from_tensor(gguf_find_tensor(g, nm));
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", i); l->sh_gate = load_f32_tensor(g, nm);

        if (i == m->ple_layer) {
            snprintf(nm, sizeof(nm), "blk.%d.ple_key.weight", i);       l->ple_key = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.ple_value.weight", i);     l->ple_val = mat_from_tensor(gguf_find_tensor(g, nm));
            snprintf(nm, sizeof(nm), "blk.%d.ple_norm_key.weight", i);  l->ple_norm_k = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ple_norm_query.weight", i);l->ple_norm_q = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ple_norm_conv.weight", i); l->ple_norm_conv = load_f32_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ple_conv1d.weight", i);    l->ple_conv = load_f32_tensor(g, nm);
        }
    }
    if (m->idx_ratio == 0) m->idx_ratio = 4;
    m->PLE_conv_state = (float *)calloc((size_t)m->hc_width * (m->ple_convk - 1) * m->ngram_size, sizeof(float));
    return 0;
}

static int argmax_f32(const float *x, int n) {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    const char *model_path = "D:\\microcad\\models\\Qwen4-35B-A3B-Q4_K_M.gguf";
    const char *prompt = "Hello";
    int max_tokens = 64;
    int threads = 0;
    int raw_mode = 0;
    int think_mode = 0;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--model") || !strcmp(argv[i], "-m")) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((!strcmp(argv[i], "--prompt") || !strcmp(argv[i], "-p")) && i + 1 < argc) {
            prompt = argv[++i];
        } else if ((!strcmp(argv[i], "--max-tokens") || !strcmp(argv[i], "-n")) && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if ((!strcmp(argv[i], "--threads") || !strcmp(argv[i], "-t")) && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--raw")) {
            raw_mode = 1;
        } else if (!strcmp(argv[i], "--think")) {
            think_mode = 1;
        } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            fprintf(stderr, "Usage: qwen4_v2.exe [--model <gguf>] [--prompt <text>] [--max-tokens <n>] [--threads <n>] [--think] [--raw]\n");
            return 0;
        }
    }

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif

    double t0 = now_sec();
    gguf_file_t g;
    if (gguf_open_mmap(&g, model_path) != 0) return 1;

    tok_t tok;
    if (tok_load(&tok, &g) != 0) return 1;

    const char *formatted_prompt = prompt;
    char *prompt_buf = NULL;
    if (!raw_mode) {
        const char *sys_msg = "<|im_start|>system\nBe concise. Answer directly with no filler.<|im_end|>\n";
        const char *asst_pre = think_mode
            ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        size_t need = strlen(sys_msg) + strlen("<|im_start|>user\n") + strlen(prompt) + strlen(asst_pre) + 1;
        prompt_buf = (char *)malloc(need);
        if (prompt_buf) {
            snprintf(prompt_buf, need, "%s<|im_start|>user\n%s%s", sys_msg, prompt, asst_pre);
            formatted_prompt = prompt_buf;
        }
    }

    int prompt_ids[4096];
    int n_prompt = tok_encode(&tok, formatted_prompt, prompt_ids, 4096);
    if (prompt_buf) free(prompt_buf);
    if (n_prompt <= 0) { fprintf(stderr, "Empty prompt tokens\n"); return 1; }

    int kv_cap = n_prompt + max_tokens + 64;
    model_t m;
    if (model_init(&m, &g, kv_cap) != 0) return 1;
    double t_load = now_sec() - t0;

    fprintf(stderr, "[c_v2] model=%s layers=%d hidden=%d experts=%d/%d prompt_tokens=%d load=%.3fs\n",
            model_path, m.n_layers, m.hidden, m.topk, m.experts, n_prompt, t_load);

    float *logits = (float *)malloc((size_t)m.vocab * sizeof(float));

    double t_pf0 = now_sec();
    model_forward(&m, prompt_ids, n_prompt, 0, logits);
    double t_pf = now_sec() - t_pf0;

    int next_tok = argmax_f32(logits, m.vocab);
    int generated = 0;

    double t_dec0 = now_sec();
    for (int step = 0; step < max_tokens; step++) {
        if (next_tok == tok.eos_id || next_tok == m.eos_id || next_tok == tok.pad_id) break;
        tok_decode_print(&tok, next_tok);
        generated++;
        if (step + 1 >= max_tokens) break;
        model_forward(&m, &next_tok, 1, n_prompt + step, logits);
        next_tok = argmax_f32(logits, m.vocab);
    }
    double t_dec = now_sec() - t_dec0;
    printf("\n");

    int dec_steps = generated > 1 ? generated - 1 : 1;
    fprintf(stderr, "[c_v2] load=%.3fs | prefill=%d tok in %.3fs (%.2f tok/s) | decode=%d tok in %.3fs (%.2f tok/s)\n",
            t_load, n_prompt, t_pf, n_prompt / (t_pf > 1e-9 ? t_pf : 1e-9),
            generated, t_dec, (double)dec_steps / (t_dec > 1e-9 ? t_dec : 1e-9));

    free(logits);
    tok_free(&tok);
    gguf_close_mmap(&g);
    return 0;
}
