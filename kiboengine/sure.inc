// Multiplicación en enteros con el mismo orden de sumas en el procesador y en la tarjeta. Lo comparten tensor_gpu.c (tarjeta) y swarm.cpp (procesador).
#ifndef KIBO_SURE_INC
#define KIBO_SURE_INC
#ifndef INLINE
#define INLINE static inline __attribute__((always_inline))
#endif
#ifndef KIBO_SURE_TYPES
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long u64;
#endif

enum { Q4_0 = 2, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

INLINE float half_of(unsigned h) {
    const unsigned e = h >> 10 & 31, m = h & 1023;
    union { unsigned u; float f; } z;
    if (!e) {
        const float f = (float)(int)m * 5.9604644775390625e-8f;
        return h >> 15 ? -f : f;
    }
    z.u = (h & 0x8000) << 16 | (e + 112) << 23 | m << 13;
    return z.f;
}

// Lo que cuesta una fila en un bloque de 256 pesos, o de 32 en Q8_0 y Q4_0.
typedef struct { float d, m; unsigned big[2], less[2]; } Head;  // escalas de ocho tramos, un byte cada una

INLINE int units_of(int kind) { return kind == Q6_K ? 105 : kind == Q5_K ? 88 : kind == Q4_K ? 72 : kind == Q8_0 ? 136 : 72; }

// ``p``: el bloque de la fila. ``next``: distancia entre sus unidades de 16 bits.
INLINE void head_of(const u16* p, long long next, int kind, Head* h) {
    h->d = h->m = 0, h->big[0] = h->big[1] = h->less[0] = h->less[1] = 0;
    if (kind == Q4_K || kind == Q5_K) {
        const unsigned a = p[0], b = p[next], c = p[2 * next], e = p[3 * next], f = p[4 * next], g = p[5 * next], i = p[6 * next], j = p[7 * next];
        const unsigned s0 = c | e << 16, s1 = f | g << 16, s2 = i | j << 16;
        h->d = half_of(a), h->m = half_of(b);
        h->big[0] = s0 & 0x3f3f3f3f, h->big[1] = (s2 & 0x0f0f0f0f) | (s0 >> 6 & 0x03030303) << 4;
        h->less[0] = s1 & 0x3f3f3f3f, h->less[1] = (s2 >> 4 & 0x0f0f0f0f) | (s1 >> 6 & 0x03030303) << 4;
    } else if (kind == Q6_K)
        h->d = half_of(p[104 * next]);
}

// Cuatro pesos seguidos desde la columna ``in`` del bloque, un byte con signo cada uno.
INLINE unsigned quad(const u16* p, long long next, int kind, int in) {
#define PAIR(at) ((unsigned)p[(at) * next] | (unsigned)p[((at) + 1) * next] << 16)
    const int spot = in % 32 / 2;
    if (kind == Q8_0) return PAIR(in / 32 * 17 + 1 + spot);
    if (kind == Q4_0) {
        const unsigned v = PAIR(in / 32 * 9 + 1 + spot % 8) >> in % 32 / 16 * 4 & 0x0f0f0f0f;
        return (v ^ 0x08080808) | ((v ^ 0x08080808) & 0x08080808) * 30;  // menos 8, con su signo
    }
    if (kind == Q6_K) {
        const int half = in / 128, k = in % 128 / 32;
        const unsigned v = (PAIR(32 * half + k % 2 * 16 + spot) >> k / 2 * 4 & 0x0f0f0f0f) | (PAIR(64 + 16 * half + spot) >> 2 * k & 0x03030303) << 4;
        return (v ^ 0x20202020) | ((v ^ 0x20202020) & 0x20202020) * 6;  // menos 32
    }
    const int i = in / 64, j = in % 64 / 32, five = kind == Q5_K;
    unsigned v = PAIR((five ? 24 : 8) + 16 * i + spot) >> 4 * j & 0x0f0f0f0f;
    if (five) v |= (PAIR(8 + spot) >> (2 * i + j) & 0x01010101) << 4;
    return v;
#undef PAIR
}

// La escala del tramo que empieza en ``in``, de 32 pesos, o de 16 en Q6_K.
INLINE float scale_of(const u16* p, long long next, int kind, const Head* h, int in) {
    if (kind == Q8_0) return half_of(p[in / 32 * 17 * next]);
    if (kind == Q4_0) return half_of(p[in / 32 * 9 * next]);
    if (kind == Q6_K) return h->d * (float)(int)(signed char)(p[(96 + in / 32) * next] >> in % 32 / 16 * 8 & 255);
    return h->d * (float)(int)(h->big[in / 128] >> in / 32 % 4 * 8 & 255);
}
INLINE float min_of(const Head* h, int in) { return h->m * (float)(int)(h->less[in / 128] >> in / 32 % 4 * 8 & 255) * -1.0f; }

INLINE const u16* start_of(const void* w, int r, int block, int rows, int cols, int kind, int turned) {
    const int units = units_of(kind);
    return (const u16*)w + (turned ? (long long)block * units * rows + r : ((long long)r * (cols / 256) + block) * units);
}

// Una fila por un token. Define el resultado.
static float sure_row(const short* x, const float* unit, const float* sum, const void* w, int r, int rows, int cols, int kind, int turned) {
    const long long next = turned ? rows : 1;
    float y = 0;
    for (int b = 0; b < cols / 256; b++) {
        const u16* p = start_of(w, r, b, rows, cols, kind, turned);
        Head h;
        head_of(p, next, kind, &h);
        for (int in = 0; in < 256; in += 32) {
            const int g = (b * 256 + in) / 32, step = kind == Q6_K ? 16 : 32;
            for (int half = 0; half < 32; half += step) {
                int s = 0;
                for (int k = 0; k < step; k += 4) {
                    const unsigned q = quad(p, next, kind, in + half + k);
                    for (int i = 0; i < 4; i++) s += (int)(signed char)(q >> 8 * i & 255) * x[b * 256 + in + half + k + i];
                }
                y = __builtin_fmaf((float)s, scale_of(p, next, kind, &h, in + half) * unit[g], y);
            }
            if (kind == Q4_K || kind == Q5_K) y = __builtin_fmaf(min_of(&h, in), sum[g], y);
        }
    }
    return y;
}

#ifndef __NVPTX__
#include <math.h>
#include <stdlib.h>
// Pasa un token a enteros de 16 bits por tramos de 32, igual que round32 en la tarjeta y Short::fill en swarm.cpp.
static void sure_quant(const float* x, int cols, short* v, float* unit, float* sum) {
    for (int g = 0; g < cols / 32; g++) {
        float top = 0;
        for (int i = 0; i < 32; i++) { float a = x[g * 32 + i] < 0 ? -x[g * 32 + i] : x[g * 32 + i]; top = a > top ? a : top; }
        const float u = top > 1e-30f ? top / 32767 : 1.0f, inv = 1 / u;
        int all = 0;
        for (int i = 0; i < 32; i++) {
            int q = (int)nearbyintf(x[g * 32 + i] * inv);
            q = q > 32767 ? 32767 : q < -32768 ? -32768 : q;
            v[g * 32 + i] = (short)q;
            all += q;
        }
        unit[g] = u;
        sum[g] = (float)all * u;
    }
}

// x @ W.T en enteros: ``n`` tokens por ``rows`` filas. ``turned``: la matriz viene girada (como la deja kibo_flip).
// Da exactamente los mismos bits que las rutinas kibo_sure de la tarjeta.
#ifndef API  // swarm.cpp trae la suya, que en Windows además la exporta
#define API
#endif
API void kibo_sure(const float* x, int n, const void* w, int rows, int cols, int kind, int turned, float* y) {
    short* v = (short*)malloc((size_t)n * cols * 2);
    float* unit = (float*)malloc((size_t)n * (cols / 32) * 4);
    float* sum = (float*)malloc((size_t)n * (cols / 32) * 4);
    for (int t = 0; t < n; t++) sure_quant(x + (size_t)t * cols, cols, v + (size_t)t * cols, unit + (size_t)t * (cols / 32), sum + (size_t)t * (cols / 32));
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++)
            y[(size_t)t * rows + r] = sure_row(v + (size_t)t * cols, unit + (size_t)t * (cols / 32), sum + (size_t)t * (cols / 32), w, r, rows, cols, kind, turned);
    free(v), free(unit), free(sum);
}
#endif
#endif
