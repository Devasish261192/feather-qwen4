#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf_mmap.h"

typedef struct {
    char **keys;
    int *vals;
    uint8_t *used;
    size_t cap;
} str_map_t;

static inline uint32_t str_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; }
    return h;
}

static int str_map_init(str_map_t *m, size_t entries) {
    size_t cap = 16;
    while (cap < entries * 2) cap <<= 1;
    m->cap = cap;
    m->keys = (char **)calloc(cap, sizeof(char *));
    m->vals = (int *)malloc(cap * sizeof(int));
    m->used = (uint8_t *)calloc(cap, sizeof(uint8_t));
    return (m->keys && m->vals && m->used) ? 0 : -1;
}

static void str_map_put(str_map_t *m, char *k, int v) {
    size_t h = str_hash(k) & (m->cap - 1);
    while (m->used[h]) {
        if (strcmp(m->keys[h], k) == 0) { m->vals[h] = v; return; }
        h = (h + 1) & (m->cap - 1);
    }
    m->used[h] = 1;
    m->keys[h] = k;
    m->vals[h] = v;
}

static int str_map_get(const str_map_t *m, const char *k) {
    size_t h = str_hash(k) & (m->cap - 1);
    while (m->used[h]) {
        if (strcmp(m->keys[h], k) == 0) return m->vals[h];
        h = (h + 1) & (m->cap - 1);
    }
    return -1;
}

typedef struct {
    int n_vocab;
    char **tokens;
    int32_t *types;
    str_map_t vocab_map;
    str_map_t merge_map;
    char byte_utf8[256][4];
    int16_t unicode_to_byte[512];
    int eos_id;
    int pad_id;
    int *special_ids;
    int n_special;
} tok_t;

static void tok_init_gpt2_bytes(tok_t *t) {
    for (int i = 0; i < 512; i++) t->unicode_to_byte[i] = -1;
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            cp = b;
        } else {
            cp = 256 + extra++;
        }
        t->unicode_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->byte_utf8[b][0] = (char)cp;
            t->byte_utf8[b][1] = '\0';
        } else {
            t->byte_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            t->byte_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            t->byte_utf8[b][2] = '\0';
        }
    }
}

static int tok_load(tok_t *t, const gguf_file_t *g) {
    memset(t, 0, sizeof(*t));
    tok_init_gpt2_bytes(t);

    const gguf_kv_t *kv_tok = gguf_get_kv(g, "tokenizer.ggml.tokens");
    if (!kv_tok || !kv_tok->strs) { fprintf(stderr, "Missing tokenizer.ggml.tokens\n"); return -1; }
    t->n_vocab = (int)kv_tok->n;
    t->tokens = kv_tok->strs;

    const gguf_kv_t *kv_typ = gguf_get_kv(g, "tokenizer.ggml.token_type");
    t->types = kv_typ ? (int32_t *)kv_typ->arr : NULL;

    t->eos_id = (int)gguf_kv_i64(g, "tokenizer.ggml.eos_token_id", 248046);
    t->pad_id = (int)gguf_kv_i64(g, "tokenizer.ggml.padding_token_id", 248044);

    str_map_init(&t->vocab_map, (size_t)t->n_vocab);
    int sp_cap = 128;
    t->special_ids = (int *)malloc((size_t)sp_cap * sizeof(int));
    for (int i = 0; i < t->n_vocab; i++) {
        str_map_put(&t->vocab_map, t->tokens[i], i);
        if (t->types && (t->types[i] == 3 || t->types[i] == 4) && t->tokens[i][0] != '\0') {
            if (t->n_special >= sp_cap) {
                sp_cap *= 2;
                t->special_ids = (int *)realloc(t->special_ids, (size_t)sp_cap * sizeof(int));
            }
            t->special_ids[t->n_special++] = i;
        }
    }

    const gguf_kv_t *kv_mrg = gguf_get_kv(g, "tokenizer.ggml.merges");
    if (kv_mrg && kv_mrg->strs) {
        str_map_init(&t->merge_map, (size_t)kv_mrg->n);
        for (uint64_t i = 0; i < kv_mrg->n; i++) {
            const char *m = kv_mrg->strs[i];
            const char *sp = strchr(m, ' ');
            if (!sp) continue;
            size_t len = strlen(m);
            char *key = (char *)malloc(len + 1);
            memcpy(key, m, len + 1);
            key[sp - m] = '\x1F';
            str_map_put(&t->merge_map, key, (int)i);
        }
    }
    return 0;
}

static int tok_bpe_segment(const tok_t *t, const char *seg, size_t len, int *out, int max_out) {
    if (len == 0) return 0;
    size_t max_syms = len + 1;
    char **syms = (char **)malloc(max_syms * sizeof(char *));
    int n = 0;
    for (size_t i = 0; i < len; i++) {
        const char *u = t->byte_utf8[(uint8_t)seg[i]];
        syms[n++] = _strdup(u);
    }

    char pair_buf[512];
    while (n > 1) {
        int best_rank = 0x7FFFFFFF;
        int best_idx = -1;
        for (int i = 0; i < n - 1; i++) {
            snprintf(pair_buf, sizeof(pair_buf), "%s\x1F%s", syms[i], syms[i + 1]);
            int r = str_map_get(&t->merge_map, pair_buf);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        size_t l1 = strlen(syms[best_idx]);
        size_t l2 = strlen(syms[best_idx + 1]);
        char *merged = (char *)malloc(l1 + l2 + 1);
        memcpy(merged, syms[best_idx], l1);
        memcpy(merged + l1, syms[best_idx + 1], l2 + 1);
        free(syms[best_idx]);
        free(syms[best_idx + 1]);
        syms[best_idx] = merged;
        for (int i = best_idx + 1; i < n - 1; i++) syms[i] = syms[i + 1];
        n--;
    }

    int count = 0;
    for (int i = 0; i < n; i++) {
        int id = str_map_get(&t->vocab_map, syms[i]);
        if (id >= 0 && count < max_out) out[count++] = id;
        free(syms[i]);
    }
    free(syms);
    return count;
}

static int tok_encode(const tok_t *t, const char *text, int *out, int max_out) {
    size_t len = strlen(text);
    size_t pos = 0;
    size_t seg_start = 0;
    int count = 0;

    while (pos < len) {
        int matched_id = -1;
        size_t matched_len = 0;
        for (int s = 0; s < t->n_special; s++) {
            const char *sp = t->tokens[t->special_ids[s]];
            size_t slen = strlen(sp);
            if (slen > matched_len && pos + slen <= len && memcmp(text + pos, sp, slen) == 0) {
                matched_id = t->special_ids[s];
                matched_len = slen;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                count += tok_bpe_segment(t, text + seg_start, pos - seg_start, out + count, max_out - count);
            }
            if (count < max_out) out[count++] = matched_id;
            pos += matched_len;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (len > seg_start) {
        count += tok_bpe_segment(t, text + seg_start, len - seg_start, out + count, max_out - count);
    }
    return count;
}

static void tok_decode_print(const tok_t *t, int id) {
    if (id < 0 || id >= t->n_vocab) return;
    if (t->types && (t->types[id] == 3 || t->types[id] == 4)) {
        printf("%s", t->tokens[id]);
        fflush(stdout);
        return;
    }
    const unsigned char *s = (const unsigned char *)t->tokens[id];
    while (*s) {
        uint32_t cp;
        if (*s < 0x80) {
            cp = *s++;
        } else if ((*s & 0xE0) == 0xC0 && s[1]) {
            cp = ((uint32_t)(s[0] & 0x1F) << 6) | (s[1] & 0x3F);
            s += 2;
        } else if ((*s & 0xF0) == 0xE0 && s[1] && s[2]) {
            cp = ((uint32_t)(s[0] & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
            s += 3;
        } else {
            putchar(*s++);
            continue;
        }
        if (cp < 512 && t->unicode_to_byte[cp] >= 0) {
            putchar((unsigned char)t->unicode_to_byte[cp]);
        } else {
            if (cp < 0x80) putchar((int)cp);
            else if (cp < 0x800) { putchar(0xC0 | (cp >> 6)); putchar(0x80 | (cp & 0x3F)); }
            else { putchar(0xE0 | (cp >> 12)); putchar(0x80 | ((cp >> 6) & 0x3F)); putchar(0x80 | (cp & 0x3F)); }
        }
    }
    fflush(stdout);
}

static void tok_free(tok_t *t) {
    free(t->vocab_map.keys); free(t->vocab_map.vals); free(t->vocab_map.used);
    if (t->merge_map.keys) {
        for (size_t i = 0; i < t->merge_map.cap; i++) {
            if (t->merge_map.used[i]) free(t->merge_map.keys[i]);
        }
        free(t->merge_map.keys); free(t->merge_map.vals); free(t->merge_map.used);
    }
    free(t->special_ids);
}

#endif /* TOKENIZER_H */
