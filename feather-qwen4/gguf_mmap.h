#ifndef GGUF_MMAP_H
#define GGUF_MMAP_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

enum {
    GGML_T_F32  = 0,
    GGML_T_F16  = 1,
    GGML_T_Q4_0 = 2,
    GGML_T_Q4_1 = 3,
    GGML_T_Q5_0 = 6,
    GGML_T_Q5_1 = 7,
    GGML_T_Q8_0 = 8,
    GGML_T_Q8_1 = 9,
    GGML_T_Q2_K = 10,
    GGML_T_Q3_K = 11,
    GGML_T_Q4_K = 12,
    GGML_T_Q5_K = 13,
    GGML_T_Q6_K = 14,
    GGML_T_BF16 = 30
};

enum {
    GGUF_V_U8 = 0, GGUF_V_I8 = 1, GGUF_V_U16 = 2, GGUF_V_I16 = 3,
    GGUF_V_U32 = 4, GGUF_V_I32 = 5, GGUF_V_F32 = 6, GGUF_V_BOOL = 7,
    GGUF_V_STRING = 8, GGUF_V_ARRAY = 9, GGUF_V_U64 = 10, GGUF_V_I64 = 11,
    GGUF_V_F64 = 12
};

typedef struct {
    char *key;
    uint32_t type;
    union { uint64_t u; int64_t i; double f; } v;
    char *s;
    uint32_t atype;
    uint64_t n;
    void *arr;
    char **strs;
} gguf_kv_t;

typedef struct {
    char *name;
    uint32_t type;
    uint32_t n_dims;
    int64_t ne[4];
    uint64_t off;
    const uint8_t *data;
} gguf_tensor_t;

typedef struct {
    const uint8_t *base;
    uint64_t file_size;
    uint64_t data_offset;
#ifdef _WIN32
    HANDLE hFile;
    HANDLE hMap;
#endif
    uint32_t version;
    uint64_t n_kv;
    gguf_kv_t *kv;
    uint64_t n_tensors;
    gguf_tensor_t *tensors;
    int *ht;
    uint64_t ht_cap;
} gguf_file_t;

static uint64_t gguf_fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (uint8_t)*s++; h *= 1099511628211ULL; }
    return h;
}

static size_t gguf_scalar_sz(uint32_t t) {
    switch (t) {
        case GGUF_V_U8: case GGUF_V_I8: case GGUF_V_BOOL: return 1;
        case GGUF_V_U16: case GGUF_V_I16: return 2;
        case GGUF_V_U32: case GGUF_V_I32: case GGUF_V_F32: return 4;
        case GGUF_V_U64: case GGUF_V_I64: case GGUF_V_F64: return 8;
        default: return 0;
    }
}

typedef struct {
    const uint8_t *p;
    uint64_t pos;
    uint64_t size;
} gguf_cursor_t;

static int gguf_read_bytes(gguf_cursor_t *c, void *dst, size_t n) {
    if (c->pos + n > c->size) return -1;
    memcpy(dst, c->p + c->pos, n);
    c->pos += n;
    return 0;
}
static uint32_t gguf_read_u32(gguf_cursor_t *c) { uint32_t v = 0; gguf_read_bytes(c, &v, 4); return v; }
static uint64_t gguf_read_u64(gguf_cursor_t *c) { uint64_t v = 0; gguf_read_bytes(c, &v, 8); return v; }
static char *gguf_read_str(gguf_cursor_t *c) {
    uint64_t n = gguf_read_u64(c);
    if (c->pos + n > c->size) return NULL;
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    memcpy(s, c->p + c->pos, (size_t)n);
    s[n] = '\0';
    c->pos += n;
    return s;
}

static void gguf_decode_scalar(uint32_t t, const uint8_t *p, gguf_kv_t *kv) {
    switch (t) {
        case GGUF_V_U8: case GGUF_V_BOOL: kv->v.u = p[0]; kv->v.i = (int64_t)p[0]; break;
        case GGUF_V_I8:  kv->v.i = (int8_t)p[0]; break;
        case GGUF_V_U16: { uint16_t x; memcpy(&x, p, 2); kv->v.u = x; kv->v.i = x; break; }
        case GGUF_V_I16: { int16_t x; memcpy(&x, p, 2); kv->v.i = x; break; }
        case GGUF_V_U32: { uint32_t x; memcpy(&x, p, 4); kv->v.u = x; kv->v.i = x; break; }
        case GGUF_V_I32: { int32_t x; memcpy(&x, p, 4); kv->v.i = x; break; }
        case GGUF_V_F32: { float x; memcpy(&x, p, 4); kv->v.f = x; break; }
        case GGUF_V_U64: memcpy(&kv->v.u, p, 8); kv->v.i = (int64_t)kv->v.u; break;
        case GGUF_V_I64: memcpy(&kv->v.i, p, 8); kv->v.u = (uint64_t)kv->v.i; break;
        case GGUF_V_F64: memcpy(&kv->v.f, p, 8); break;
    }
}

static int gguf_open_mmap(gguf_file_t *g, const char *path) {
    memset(g, 0, sizeof(*g));
#ifdef _WIN32
    g->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (g->hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "Cannot open file: %s (err=%lu)\n", path, GetLastError());
        return -1;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(g->hFile, &fsz)) {
        CloseHandle(g->hFile);
        return -1;
    }
    g->file_size = (uint64_t)fsz.QuadPart;
    g->hMap = CreateFileMappingA(g->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!g->hMap) {
        fprintf(stderr, "CreateFileMapping failed (err=%lu)\n", GetLastError());
        CloseHandle(g->hFile);
        return -1;
    }
    g->base = (const uint8_t *)MapViewOfFile(g->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!g->base) {
        fprintf(stderr, "MapViewOfFile failed (err=%lu)\n", GetLastError());
        CloseHandle(g->hMap);
        CloseHandle(g->hFile);
        return -1;
    }
#else
    fprintf(stderr, "POSIX mmap not implemented\n");
    return -1;
#endif

    gguf_cursor_t cur = { g->base, 0, g->file_size };
    if (cur.size < 24 || memcmp(cur.p, "GGUF", 4) != 0) {
        fprintf(stderr, "Not a valid GGUF file: %s\n", path);
        return -1;
    }
    cur.pos = 4;
    g->version = gguf_read_u32(&cur);
    g->n_tensors = gguf_read_u64(&cur);
    g->n_kv = gguf_read_u64(&cur);

    g->kv = (gguf_kv_t *)calloc((size_t)g->n_kv, sizeof(gguf_kv_t));
    for (uint64_t i = 0; i < g->n_kv; i++) {
        gguf_kv_t *kv = &g->kv[i];
        kv->key = gguf_read_str(&cur);
        kv->type = gguf_read_u32(&cur);
        if (kv->type == GGUF_V_STRING) {
            kv->s = gguf_read_str(&cur);
        } else if (kv->type == GGUF_V_ARRAY) {
            kv->atype = gguf_read_u32(&cur);
            kv->n = gguf_read_u64(&cur);
            if (kv->atype == GGUF_V_STRING) {
                kv->strs = (char **)malloc((size_t)kv->n * sizeof(char *));
                for (uint64_t j = 0; j < kv->n; j++) kv->strs[j] = gguf_read_str(&cur);
            } else {
                size_t esz = gguf_scalar_sz(kv->atype);
                size_t tot = (size_t)kv->n * esz;
                kv->arr = malloc(tot ? tot : 1);
                gguf_read_bytes(&cur, kv->arr, tot);
            }
        } else {
            size_t ssz = gguf_scalar_sz(kv->type);
            uint8_t tmp[8] = {0};
            gguf_read_bytes(&cur, tmp, ssz);
            gguf_decode_scalar(kv->type, tmp, kv);
        }
    }

    g->tensors = (gguf_tensor_t *)calloc((size_t)g->n_tensors, sizeof(gguf_tensor_t));
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor_t *t = &g->tensors[i];
        t->name = gguf_read_str(&cur);
        t->n_dims = gguf_read_u32(&cur);
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims && d < 4; d++) t->ne[d] = (int64_t)gguf_read_u64(&cur);
        t->type = gguf_read_u32(&cur);
        t->off = gguf_read_u64(&cur);
    }

    uint64_t align = 32;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (strcmp(g->kv[i].key, "general.alignment") == 0) {
            align = g->kv[i].v.u ? g->kv[i].v.u : 32;
            break;
        }
    }
    g->data_offset = (cur.pos + align - 1) & ~(align - 1);

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        g->tensors[i].data = g->base + g->data_offset + g->tensors[i].off;
    }

    uint64_t cap = 16;
    while (cap < g->n_tensors * 2) cap <<= 1;
    g->ht_cap = cap;
    g->ht = (int *)malloc((size_t)cap * sizeof(int));
    for (uint64_t i = 0; i < cap; i++) g->ht[i] = -1;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        uint64_t h = gguf_fnv1a(g->tensors[i].name) & (cap - 1);
        while (g->ht[h] >= 0) h = (h + 1) & (cap - 1);
        g->ht[h] = (int)i;
    }
    return 0;
}

static const gguf_kv_t *gguf_get_kv(const gguf_file_t *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    }
    return NULL;
}

static int64_t gguf_kv_i64(const gguf_file_t *g, const char *key, int64_t def) {
    const gguf_kv_t *kv = gguf_get_kv(g, key);
    return kv ? kv->v.i : def;
}

static double gguf_kv_f64(const gguf_file_t *g, const char *key, double def) {
    const gguf_kv_t *kv = gguf_get_kv(g, key);
    if (!kv) return def;
    if (kv->type == GGUF_V_F32 || kv->type == GGUF_V_F64) return kv->v.f;
    return (double)kv->v.i;
}

static const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *g, const char *name) {
    uint64_t h = gguf_fnv1a(name) & (g->ht_cap - 1);
    for (uint64_t k = 0; k < g->ht_cap; k++) {
        int idx = g->ht[(h + k) & (g->ht_cap - 1)];
        if (idx < 0) return NULL;
        if (strcmp(g->tensors[idx].name, name) == 0) return &g->tensors[idx];
    }
    return NULL;
}

static void gguf_close_mmap(gguf_file_t *g) {
    for (uint64_t i = 0; i < g->n_kv; i++) {
        free(g->kv[i].key);
        free(g->kv[i].s);
        free(g->kv[i].arr);
        if (g->kv[i].strs) {
            for (uint64_t j = 0; j < g->kv[i].n; j++) free(g->kv[i].strs[j]);
            free(g->kv[i].strs);
        }
    }
    free(g->kv);
    for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
    free(g->tensors);
    free(g->ht);
#ifdef _WIN32
    if (g->base) UnmapViewOfFile(g->base);
    if (g->hMap) CloseHandle(g->hMap);
    if (g->hFile && g->hFile != INVALID_HANDLE_VALUE) CloseHandle(g->hFile);
#endif
    memset(g, 0, sizeof(*g));
}

#endif /* GGUF_MMAP_H */
