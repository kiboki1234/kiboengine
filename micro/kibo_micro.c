#include "kibo_micro.h"

#include <math.h>
#include <string.h>

#define MAGIC 0x4F42494B

// Dónde está cada tensor de una capa, en este orden dentro del índice.
enum { Q, QB, K_, KB, V, VB, O, OB, SINKS, NORM1, NORM2, ROUTER, ROUTERB, UP, UPS, UPB, DOWN, DOWNS, DOWNB, PER_LAYER };
enum { EMBED, NORM, HEAD, SHARED };
enum { F32, BF16, U8 };
typedef struct {
    int32_t file, type;
    uint64_t offset;
} Place;

struct Kibo {
    KiboShape s;
    KiboStore store;
    uint64_t bytes, tables;
    size_t room;
    int failed;
    float *x, *y, *q, *mixed, *k, *v, *wide, *mid, *sum, *score, *inv;
    uint8_t* buffer;
};

static size_t up(size_t n) { return (n + 15) / 16 * 16; }

static void need(const KiboShape* s, size_t buffer, size_t part[13]) {
    size_t f = sizeof(float), wide = (size_t)s->heads * s->head, less = (size_t)s->groups * s->head;
    part[0] = sizeof(struct Kibo);
    part[1] = part[2] = part[9] = s->hidden * f;  // x, y, sum
    part[3] = part[4] = wide * f;                 // q, mixed
    part[5] = part[6] = less * f;                 // k, v
    part[7] = 2 * (size_t)s->inner * f;
    part[8] = s->inner * f;
    part[10] = (size_t)(s->heads / s->groups) * s->context * f;
    part[11] = s->head / 2 * f;
    part[12] = buffer;
}

size_t kibo_micro_size(const KiboShape* s, size_t buffer) {
    size_t part[13], total = 0;
    need(s, buffer, part);
    for (int i = 0; i < 13; i++) total += up(part[i]);
    return total;
}

static void get(Kibo* k, int file, uint64_t offset, void* target, size_t size) {
    if (!k->failed && k->store.read(k->store.self, file, offset, target, size)) k->failed = 1;
    if (k->failed) memset(target, 0, size);
    k->bytes += size;
}

int kibo_micro_shape(const KiboStore* store, KiboShape* s) {
    if (store->read(store->self, KIBO_INDEX, 0, s, sizeof *s)) return -1;
    return s->magic == MAGIC && s->version == 1 && s->hidden > 0 && s->hidden % 32 == 0 && s->inner % 32 == 0 &&
                   s->head % 8 == 0 && s->groups > 0 && s->heads % s->groups == 0 && s->top <= 16 ? 0 : -1;
}

Kibo* kibo_micro_open(void* memory, size_t size, size_t buffer, const KiboStore* store) {
    KiboShape s;
    if (((uintptr_t)memory & 15) || kibo_micro_shape(store, &s)) return NULL;
    size_t row = 2 * (size_t)(s.hidden > s.heads * s.head ? s.hidden : s.heads * s.head), part[13];
    if (buffer < row || size < kibo_micro_size(&s, buffer)) return NULL;
    need(&s, buffer, part);
    uint8_t* at = memory;
    Kibo* k = (Kibo*)at;
    memset(k, 0, sizeof *k);
    float** field[] = {&k->x, &k->y, &k->q, &k->mixed, &k->k, &k->v, &k->wide, &k->mid, &k->sum, &k->score, &k->inv};
    at += up(part[0]);
    for (int i = 0; i < 11; i++) {
        *field[i] = (float*)at;
        at += up(part[i + 1]);
    }
    k->buffer = at;
    k->s = s;
    k->store = *store;
    k->room = buffer;
    uint64_t after = sizeof s;
    get(k, KIBO_INDEX, after, k->inv, part[11]);
    k->tables = after + part[11] + s.layers;  // un byte por capa dice si usa ventana; los tensores van detrás
    k->tables = (k->tables + 7) / 8 * 8;
    return k->failed ? NULL : k;
}

uint64_t kibo_micro_read_bytes(const Kibo* k) { return k->bytes; }

static Place place(Kibo* k, int l, int which) {  // l < 0: tensores comunes
    Place p;
    uint64_t i = l < 0 ? (uint64_t)which : SHARED + (uint64_t)l * PER_LAYER + which;
    get(k, KIBO_INDEX, k->tables + i * sizeof p, &p, sizeof p);
    return p;
}

static inline float bf16(uint16_t v) {
    union { uint32_t u; float f; } z = {(uint32_t)v << 16};
    return z.f;
}

static inline float hsum(const float* s) { return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7])); }

// Trozo [first, first + n) de un tensor, en FP32.
static void floats(Kibo* k, Place p, uint64_t first, size_t n, float* out) {
    if (p.type == F32) {
        get(k, p.file, p.offset + first * 4, out, n * 4);
        return;
    }
    uint16_t* half = (uint16_t*)out + n;  // la segunda mitad de la salida sirve de búfer
    get(k, p.file, p.offset + first * 2, half, n * 2);
    for (size_t i = 0; i < n; i++) {
        uint16_t v;
        memcpy(&v, half + i, 2);
        float f = bf16(v);
        memcpy(out + i, &f, 4);
    }
}

static void plus(Kibo* k, Place p, uint64_t first, size_t n, float* y) {  // y += sesgo, por trozos del búfer
    size_t step = k->room / 4;
    for (size_t a = 0; a < n; a += step) {
        size_t m = n - a < step ? n - a : step;
        floats(k, p, first + a, m, (float*)k->buffer);
        for (size_t i = 0; i < m; i++) y[a + i] += ((float*)k->buffer)[i];
    }
}

// Una fila BF16 con 32 sumas parciales, en el orden de kibo_bf16 (n = 1).
static float half_row(const float* x, const uint16_t* w, int cols) {
    float acc[32] = {0}, s[8];
    for (int c = 0; c < cols; c += 32)
        for (int j = 0; j < 32; j++) acc[j] = fmaf(bf16(w[c + j]), x[c + j], acc[j]);
    for (int j = 0; j < 8; j++) s[j] = (acc[j] + acc[j + 8]) + (acc[j + 16] + acc[j + 24]);
    return hsum(s);
}

// y = W x. Lee tantas filas como quepan en el búfer. Con y nulo devuelve la fila mayor.
static int32_t dense(Kibo* k, Place p, const float* x, int rows, int cols, float* y, float* score) {
    size_t row = 2 * (size_t)cols;
    int step = (int)(k->room / row), best = 0;
    float top = -INFINITY;
    for (int r = 0; r < rows; r += step) {
        int n = rows - r < step ? rows - r : step;
        get(k, p.file, p.offset + (uint64_t)r * row, k->buffer, n * row);
        for (int i = 0; i < n; i++) {
            float v = half_row(x, (const uint16_t*)(k->buffer + i * row), cols);
            if (y) y[r + i] = v;
            else if (v > top) top = v, best = r + i;
        }
    }
    if (score) *score = top;
    return best;
}

static const float TWICE[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.0f, -1, -2, -3, -4, -6, -8, -12};

// Una matriz MXFP4 de un experto, por filas. Mismo orden que mxfp4 (n = 1).
static void packed(Kibo* k, Place blocks, Place scales, int expert, const float* x, int rows, int cols, float* y) {
    size_t row = cols / 2, sc = cols / 32;
    int step = (int)(k->room / (row + sc));
    uint64_t skip = (uint64_t)expert * rows;
    for (int r = 0; r < rows; r += step) {
        int n = rows - r < step ? rows - r : step;
        uint8_t* s = k->buffer + n * row;
        get(k, blocks.file, blocks.offset + (skip + r) * row, k->buffer, n * row);
        get(k, scales.file, scales.offset + (skip + r) * sc, s, n * sc);
        for (int i = 0; i < n; i++) {
            const uint8_t* b = k->buffer + i * row;
            float acc[8] = {0};
            for (size_t g = 0; g < sc; g++, b += 16) {
                float half = ldexpf(0.5f, s[i * sc + g] - 127), w[32];
                const float* v = x + g * 32;
                for (int j = 0; j < 16; j++) w[2 * j] = TWICE[b[j] & 15], w[2 * j + 1] = TWICE[b[j] >> 4];
                for (int j = 0; j < 8; j++) {
                    float t = w[j] * v[j];
                    t = fmaf(w[j + 8], v[j + 8], t);
                    t = fmaf(w[j + 16], v[j + 16], t);
                    t = fmaf(w[j + 24], v[j + 24], t);
                    acc[j] = fmaf(t, half, acc[j]);
                }
            }
            y[r + i] = hsum(acc);
        }
    }
}

// El mismo polinomio que exp8 en swarm.cpp.
static float exponential(float x) {
    x = x < 88.0f ? x : 88.0f;
    x = x > -87.0f ? x : -87.0f;
    float n = rintf(x * 1.44269504f);
    float r = fmaf(-n, 0.693359375f, x), p = 1.0f / 720;
    r = fmaf(-n, -2.12194440e-4f, r);
    p = fmaf(p, r, 1.0f / 120);
    p = fmaf(p, r, 1.0f / 24);
    p = fmaf(p, r, 1.0f / 6);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    union { uint32_t u; float f; } e = {(uint32_t)((int)n + 127) << 23};
    return p * e.f;
}

// Suma por mitades de los cuadrados, como np.add.reduce.
static float squares(const float* a, size_t n) {
    if (n > 128) {
        size_t half = n / 2;
        half -= half % 8;
        return squares(a, half) + squares(a + half, n - half);
    }
    float r[8] = {0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++) r[j] = i ? r[j] + a[i + j] * a[i + j] : a[j] * a[j];
    float sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) sum += a[i] * a[i];
    return sum;
}

static void rms(Kibo* k, Place weight, const float* x, float* y) {  // y = x normalizado
    int n = k->s.hidden;
    float mean = squares(x, n) / (float)n + k->s.eps, root = sqrtf(mean);
    size_t step = k->room / 4;
    for (size_t a = 0; a < (size_t)n; a += step) {
        size_t m = n - a < step ? n - a : step;
        floats(k, weight, a, m, (float*)k->buffer);
        for (size_t i = 0; i < m; i++) y[a + i] = x[a + i] / root * ((float*)k->buffer)[i];
    }
}

static void rotate(const Kibo* k, float* x, int heads, int pos) {
    int half = k->s.head / 2;
    for (int j = 0; j < half; j++) {
        float angle = (float)pos * k->inv[j], c = cosf(angle) * k->s.rope_scale, s = sinf(angle) * k->s.rope_scale;
        for (int h = 0; h < heads; h++) {
            float *a = x + h * k->s.head + j, *b = a + half, u = *a, w = *b;
            *a = u * c - w * s;
            *b = w * c + u * s;
        }
    }
}

// Posición en la memoria externa de la clave o el valor de un token.
static uint64_t spot(const Kibo* k, int l, int value, int group, int t) {
    uint64_t d = k->s.head * sizeof(float);
    return ((((uint64_t)l * 2 + value) * k->s.groups + group) * k->s.context + t) * d;
}

static void attention(Kibo* k, int l, const float* x, int pos, int window) {
    const KiboShape* s = &k->s;
    int d = s->head, each = s->heads / s->groups, total = s->heads * d, less = s->groups * d;
    int weight[] = {Q, K_, V}, bias[] = {QB, KB, VB}, size[] = {total, less, less};
    float* to[] = {k->q, k->k, k->v};
    for (int i = 0; i < 3; i++) {
        dense(k, place(k, l, weight[i]), x, size[i], s->hidden, to[i], NULL);
        Place b = place(k, l, bias[i]);
        if (b.file >= 0) plus(k, b, 0, size[i], to[i]);
    }
    rotate(k, k->q, s->heads, pos);
    rotate(k, k->k, s->groups, pos);
    int end = pos + 1, from = window && end > window ? end - window : 0;
    int step = (int)(k->room / (d * sizeof(float)));
    memset(k->mixed, 0, total * sizeof(float));
    Place sinks = place(k, l, SINKS);
    for (int g = 0; g < s->groups; g++) {
        if (k->store.write(k->store.self, KIBO_MEMORY, spot(k, l, 0, g, pos), k->k + g * d, d * sizeof(float)) ||
            k->store.write(k->store.self, KIBO_MEMORY, spot(k, l, 1, g, pos), k->v + g * d, d * sizeof(float)))
            k->failed = 1;
        float* rows = (float*)k->buffer;
        for (int a = from; a < end; a += step) {
            int n = end - a < step ? end - a : step;
            get(k, KIBO_MEMORY, spot(k, l, 0, g, a), rows, n * d * sizeof(float));
            for (int c = 0; c < each; c++) {
                const float* q = k->q + (g * each + c) * d;
                float* score = k->score + (size_t)c * s->context;
                for (int i = 0; i < n; i++) {
                    float t[8] = {0};
                    for (int j = 0; j < d; j += 8)
                        for (int m = 0; m < 8; m++) t[m] = fmaf(q[j + m], rows[i * d + j + m], t[m]);
                    // El motor grande suma los carriles en otro orden dentro de cada bloque de 64 completo de ocho en ocho.
                    int at = a + i - from, block = at / 64 * 64, stop = end - from < block + 64 ? end - from : block + 64;
                    int whole = block + (stop - block) / 8 * 8;
                    score[at] = at < whole ? ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])) : hsum(t);
                }
            }
        }
        int count = end - from;
        for (int c = 0; c < each; c++) {
            float *score = k->score + (size_t)c * s->context, sink, sum[8] = {0};
            float scale = (float)(1 / sqrt((double)d));
            floats(k, sinks, g * each + c, 1, (float*)k->buffer);
            sink = *(float*)k->buffer;
            float peak = sink;
            for (int t = 0; t < count; t++) {
                score[t] *= scale;
                if (score[t] > peak) peak = score[t];
            }
            int t = 0;
            for (; t + 8 <= count; t += 8)
                for (int j = 0; j < 8; j++) sum[j] += score[t + j] = exponential(score[t + j] - peak);
            float all = hsum(sum);
            for (; t < count; t++) all += score[t] = exponential(score[t] - peak);
            all += exponential(sink - peak);
            for (t = 0; t < count; t++) score[t] *= 1.0f / all;
        }
        for (int a = from; a < end; a += step) {
            int n = end - a < step ? end - a : step;
            get(k, KIBO_MEMORY, spot(k, l, 1, g, a), rows, n * d * sizeof(float));
            for (int c = 0; c < each; c++) {
                float *o = k->mixed + (g * each + c) * d, *score = k->score + (size_t)c * s->context + (a - from);
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < d; j++) o[j] = fmaf(score[i], rows[i * d + j], o[j]);
            }
        }
    }
    dense(k, place(k, l, O), k->mixed, s->hidden, total, k->y, NULL);
    Place b = place(k, l, OB);
    if (b.file >= 0) plus(k, b, 0, s->hidden, k->y);
}

static void mixture(Kibo* k, int l, float* x) {  // x: estado normalizado, y se pisa con la salida
    const KiboShape* s = &k->s;
    float* logits = k->mid;
    int chosen[16];
    float share[16], all = 0;
    dense(k, place(k, l, ROUTER), x, s->experts, s->hidden, logits, NULL);
    plus(k, place(k, l, ROUTERB), 0, s->experts, logits);
    for (int i = 0; i < s->top; i++) {
        chosen[i] = 0;
        for (int e = 1; e < s->experts; e++)
            if (logits[e] > logits[chosen[i]]) chosen[i] = e;
        share[i] = logits[chosen[i]];
        logits[chosen[i]] = -INFINITY;
    }
    for (int i = s->top - 1; i >= 0; i--) all += share[i] = expf(share[i] - share[0]);
    for (int i = 1; i < s->top; i++)  // se suman por número de experto, como en el motor grande
        for (int j = i; j && chosen[j] < chosen[j - 1]; j--) {
            int e = chosen[j];
            float w = share[j];
            chosen[j] = chosen[j - 1], share[j] = share[j - 1], chosen[j - 1] = e, share[j - 1] = w;
        }
    memset(k->sum, 0, s->hidden * sizeof(float));
    for (int i = 0; i < s->top; i++) {
        int e = chosen[i];
        packed(k, place(k, l, UP), place(k, l, UPS), e, x, 2 * s->inner, s->hidden, k->wide);
        plus(k, place(k, l, UPB), (uint64_t)e * 2 * s->inner, 2 * s->inner, k->wide);
        for (int j = 0; j < s->inner; j++) {
            float g = k->wide[2 * j], u = k->wide[2 * j + 1];
            g = g < 7.0f ? g : 7.0f;
            u = u < 7.0f ? u : 7.0f;
            u = u > -7.0f ? u : -7.0f;
            k->mid[j] = ((u + 1.0f) * g) / (1.0f + exponential(g * -1.702f));
        }
        packed(k, place(k, l, DOWN), place(k, l, DOWNS), e, k->mid, s->hidden, s->inner, k->wide);
        plus(k, place(k, l, DOWNB), (uint64_t)e * s->hidden, s->hidden, k->wide);
        float w = share[i] / all;
        for (int j = 0; j < s->hidden; j++) k->sum[j] = k->sum[j] + k->wide[j] * w;
    }
}

int32_t kibo_micro_step(Kibo* k, int32_t token, int32_t pos, int want, float* score) {
    const KiboShape* s = &k->s;
    if (token < 0 || token >= s->vocab || pos < 0 || pos >= s->context) return -2;
    k->failed = 0;
    floats(k, place(k, -1, EMBED), (uint64_t)token * s->hidden, s->hidden, k->x);
    for (int l = 0; l < s->layers; l++) {
        int32_t window;
        get(k, KIBO_INDEX, k->tables + (SHARED + (uint64_t)s->layers * PER_LAYER) * sizeof(Place) + l * 4, &window, 4);
        rms(k, place(k, l, NORM1), k->x, k->y);
        attention(k, l, k->y, pos, window);
        for (int j = 0; j < s->hidden; j++) k->x[j] += k->y[j];
        rms(k, place(k, l, NORM2), k->x, k->y);
        mixture(k, l, k->y);
        for (int j = 0; j < s->hidden; j++) k->x[j] += k->sum[j];
        if (k->failed) return -2;
    }
    if (!want) return -1;
    rms(k, place(k, -1, NORM), k->x, k->y);
    int32_t best = dense(k, place(k, -1, HEAD), k->y, s->vocab, s->hidden, NULL, score);
    return k->failed ? -2 : best;
}
