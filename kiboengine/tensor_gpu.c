// Multiplicar matrices con los núcleos tensoriales de la tarjeta (NVIDIA RTX 30 en adelante), en enteros y sin perder exactitud.
// Cada valor de la entrada es un entero de 16 bits, como al escribir. Se parte en dos de 8, que es lo que admite esa parte de la tarjeta:
// x = 256 * alto + bajo. Los pesos tienen entre 4 y 8 bits. Las sumas de cada tramo de 32 son exactas, y solo hay una cuenta con decimales
// por tramo. Por eso el resultado no depende de quién lo calcule: ``sure_row`` hace lo mismo en cualquier procesador.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long u64;
#define INLINE static inline __attribute__((always_inline))
typedef float four __attribute__((vector_size(16), may_alias));
typedef int fours __attribute__((vector_size(16), may_alias));
#ifdef __NVPTX__
#define KERNEL __attribute__((nvptx_kernel))
#define SHARED __attribute__((address_space(3)))
#define FENCE __nvvm_bar_sync(0)
#else
#define SHARED
#endif
#define DEEP 128  // tokens por grupo de hilos
#define HIGH 16   // filas por cada 32 hilos
#define GROUP 256
enum { Q4_0 = 2, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

static SHARED fours box_v[2 * DEEP * 4] __attribute__((aligned(16)));  // dos tramos de 32 columnas
static SHARED four box_u[2 * DEEP / 2] __attribute__((aligned(16)));   // unidad y suma de dos tokens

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

// ----- Un grupo de 256 hilos: 128 filas por 128 tokens -----
// Deja 64 columnas de la entrada en la memoria interna, ya en el orden en que las pide cada hilo.
INLINE void sure_load(int id, const short* x, const float* unit, const float* sum, int cols, int n, int token, int c0) {
    const int at = id % DEEP, part = id / DEEP, t = token + at;
    fours in[4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    float u = 0, s = 0;
    if (t < n) {
        const fours* from = (const fours*)(x + (long long)t * cols + c0 + part * 32);
        const long long g = (long long)t * (cols / 32) + c0 / 32 + part;
#pragma unroll
        for (int i = 0; i < 4; i++) in[i] = from[i];
        u = unit[g], s = sum[g];
    }
    unsigned low[8], top[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {  // dos parejas de 16 bits
        const unsigned a = in[i / 2][i % 2 * 2], b = in[i / 2][i % 2 * 2 + 1];
        low[i] = (a & 255) | (a >> 8 & 0xff00) | (b & 255) << 16 | (b >> 16 & 255) << 24;
        top[i] = (a >> 8 & 255) | (a >> 16 & 0xff00) | (b >> 8 & 255) << 16 | (b & 0xff000000);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        fours v = {(int)low[i], (int)low[i + 4], (int)top[i], (int)top[i + 4]};
        box_v[(part * DEEP + at) * 4 + i] = v;
    }
    SHARED float* to = (SHARED float*)(box_u + part * (DEEP / 2) + at / 2);
    to[at % 2] = u, to[2 + at % 2] = s;
}

typedef struct { int v[4]; } Part;  // filas r y r + 8, tokens t y t + 1

#ifdef __NVPTX__
// 16 filas por 8 tokens por 32 columnas, entre 32 hilos.
INLINE void grid(const unsigned* a, const unsigned* b, int wide, Part* c) {
#define TOUCH(kind)                                                                                                                        \
    __asm__("mma.sync.aligned.m16n8k32.row.col.s32.s8." kind ".s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"       \
            : "=r"(c->v[0]), "=r"(c->v[1]), "=r"(c->v[2]), "=r"(c->v[3])                                                                     \
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c->v[0]), "r"(c->v[1]), "r"(c->v[2]), "r"(c->v[3]))
    if (wide) TOUCH("s8");
    else TOUCH("u8");
}
#endif

// Lo que lleva cada hilo: los pesos de dos filas para 32 columnas. ``a``: [fila][mitad].
INLINE void sure_weights(int lane, const u16* const* p, long long next, int kind, int in, unsigned* a) {
#pragma unroll
    for (int i = 0; i < 4; i++) a[i] = p[i & 1] ? quad(p[i & 1], next, kind, in + i / 2 * 16 + 4 * lane) : 0;  // orden de NVIDIA: a0,a1 misma columna y filas gr, gr+8
}

INLINE void sure_add(const Part* low, const Part* top, const float* f, const four* u, float* y) {
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = __builtin_fmaf((float)(top->v[i] * 256 + low->v[i]), f[i / 2] * (*u)[i % 2], y[i]);
}
INLINE void sure_less(const float* m, const four* u, float* y) {
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = __builtin_fmaf(m[i / 2], (*u)[2 + i % 2], y[i]);
}
INLINE void sure_out(int id, const float* y, float* out, int rows, int n, int row, int token) {
    const int r = row + id / 32 * HIGH + id % 32 / 4, t = token + id % 4 * 2;
#pragma unroll
    for (int m = 0; m < DEEP / 8; m++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (r + i / 2 * 8 < rows && t + 8 * m + i % 2 < n) out[(long long)(t + 8 * m + i % 2) * rows + r + i / 2 * 8] = y[4 * m + i];
}

#ifdef __NVPTX__
INLINE void sure(const short* x, const float* unit, const float* sum, const void* w, float* out, int rows, int cols, int n, const int kind, const int turned) {
    const int id = __nvvm_read_ptx_sreg_tid_x(), block = __nvvm_read_ptx_sreg_ctaid_x(), across = (rows + 127) / 128;
    const int row = block % across * 128, token = block / across * DEEP, lane = id % 4, r = row + id / 32 * HIGH + id % 32 / 4;
    const long long next = turned ? rows : 1;
    float y[DEEP / 2];
#pragma unroll
    for (int i = 0; i < DEEP / 2; i++) y[i] = 0;
    for (int b = 0; b < cols / 256; b++) {
        const u16* p[2];
        Head h[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            p[i] = start_of(w, r + 8 * i < rows ? r + 8 * i : rows - 1, b, rows, cols, kind, turned);  // las filas que sobran no se guardan
            head_of(p[i], next, kind, h + i);
        }
        for (int c = 0; c < 256; c += 64) {
            FENCE;
            sure_load(id, x, unit, sum, cols, n, token, b * 256 + c);
            FENCE;
#pragma unroll
            for (int g = 0; g < 2; g++) {
                const int in = c + 32 * g;
                unsigned a[4];
                float f[4], less[2] = {0, 0};
                sure_weights(lane, p, next, kind, in, a);
#pragma unroll
                for (int i = 0; i < 4; i++) f[i] = i < 2 || kind == Q6_K ? scale_of(p[i % 2], next, kind, h + i % 2, in + i / 2 * 16) : 0;
                if (kind == Q4_K || kind == Q5_K) less[0] = min_of(h, in), less[1] = min_of(h + 1, in);
#pragma unroll
                for (int m = 0; m < DEEP / 8; m++) {
                    if (token + 8 * m >= n) break;  // con pocos tokens, solo lo que hace falta
                    const fours v = box_v[(g * DEEP + 8 * m + id % 32 / 4) * 4 + lane];
                    const four u = box_u[g * (DEEP / 2) + 4 * m + lane];
                    const unsigned s[2] = {(unsigned)v[0], (unsigned)v[1]}, z[2] = {(unsigned)v[2], (unsigned)v[3]};
                    if (kind == Q6_K) {
#pragma unroll
                        for (int half = 0; half < 2; half++) {
                            const unsigned e[4] = {half ? 0 : a[0], half ? 0 : a[1], half ? a[2] : 0, half ? a[3] : 0};
                            Part low = {{0, 0, 0, 0}}, top = {{0, 0, 0, 0}};
                            grid(e, s, 0, &low), grid(e, z, 1, &top);
                            sure_add(&low, &top, f + 2 * half, &u, y + 4 * m);
                        }
                    } else {
                        Part low = {{0, 0, 0, 0}}, top = {{0, 0, 0, 0}};
                        grid(a, s, 0, &low), grid(a, z, 1, &top);
                        sure_add(&low, &top, f, &u, y + 4 * m);
                        if (kind == Q4_K || kind == Q5_K) sure_less(less, &u, y + 4 * m);
                    }
                }
            }
        }
    }
    sure_out(id, y, out, rows, n, row, token);
}
#define SURE(kind)                                                                                                                            \
    KERNEL void kibo_sure##kind(const short* x, const float* unit, const float* sum, const void* w, float* out, int rows, int cols, int n, int turned) { \
        if (turned) sure(x, unit, sum, w, out, rows, cols, n, kind, 1);                                                                    \
        else sure(x, unit, sum, w, out, rows, cols, n, kind, 0);                                                                          \
    }
SURE(2)
SURE(8)
SURE(12)
SURE(13)
SURE(14)
#else
// Los 32 hilos de un ``grid``, uno tras otro.
static void grid_all(unsigned a[32][4], unsigned b[32][2], int wide, Part* c) {
    static signed char w[16][32];
    static short v[8][32];
    for (int l = 0; l < 32; l++) {
        const int gr = l / 4, tg = l % 4;
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++) w[gr + (i % 2) * 8][tg * 4 + (i / 2) * 16 + k] = (signed char)(a[l][i] >> 8 * k & 255);
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 4; k++) {
                const int raw = b[l][i] >> 8 * k & 255;
                v[gr][tg * 4 + i * 16 + k] = wide ? (short)(signed char)raw : (short)raw;
            }
    }
    for (int l = 0; l < 32; l++) {
        const int gr = l / 4, tg = l % 4;
        for (int i = 0; i < 4; i++) {
            int s = 0;
            for (int k = 0; k < 32; k++) s += w[gr + (i / 2) * 8][k] * v[tg * 2 + i % 2][k];
            c[l].v[i] = s;
        }
    }
}
void sure_all(int blocks, const short* x, const float* unit, const float* sum, const void* w, float* out, int rows, int cols, int n, int kind, int turned) {
    const int across = (rows + 127) / 128;
    const long long next = turned ? rows : 1;
    static float y[GROUP][DEEP / 2];
    for (int block = blocks; block--;) {
        const int row = block % across * 128, token = block / across * DEEP;
        for (int i = 0; i < GROUP; i++)
            for (int k = 0; k < DEEP / 2; k++) y[i][k] = 0;
        for (int b = 0; b < cols / 256; b++)
            for (int c = 0; c < 256; c += 64) {
                for (int id = GROUP; id--;) sure_load(id, x, unit, sum, cols, n, token, b * 256 + c);
                for (int warp = 0; warp < 8; warp++)
                    for (int g = 0; g < 2; g++) {
                        static unsigned a[32][4], s[32][2], z[32][2], e[32][4];
                        static float f[32][4], less[32][2];
                        const int in = c + 32 * g;
                        for (int l = 0; l < 32; l++) {
                            const int r = row + warp * HIGH + l / 4;
                            const u16* p[2];
                            Head h[2];
                            for (int i = 0; i < 2; i++) p[i] = start_of(w, r + 8 * i < rows ? r + 8 * i : rows - 1, b, rows, cols, kind, turned), head_of(p[i], next, kind, h + i);
                            sure_weights(l % 4, p, next, kind, in, a[l]);
                            for (int i = 0; i < 4; i++) f[l][i] = i < 2 || kind == Q6_K ? scale_of(p[i % 2], next, kind, h + i % 2, in + i / 2 * 16) : 0;
                            for (int i = 0; i < 2; i++) less[l][i] = min_of(h + i, in);
                        }
                        for (int m = 0; m < DEEP / 8; m++)
                            for (int half = 0; half < (kind == Q6_K ? 2 : 1); half++) {
                                static Part low[32], top[32];
                                for (int l = 0; l < 32; l++) {
                                    const fours v = box_v[(g * DEEP + 8 * m + l / 4) * 4 + l % 4];
                                    s[l][0] = v[0], s[l][1] = v[1], z[l][0] = v[2], z[l][1] = v[3];
                                    for (int i = 0; i < 4; i++) e[l][i] = kind == Q6_K && i / 2 != half ? 0 : a[l][i];
                                }
                                grid_all(e, s, 0, low), grid_all(e, z, 1, top);
                                for (int l = 0; l < 32; l++) {
                                    const four u = box_u[g * (DEEP / 2) + 4 * m + l % 4];
                                    sure_add(low + l, top + l, f[l] + 2 * half, &u, y[warp * 32 + l] + 4 * m);
                                    if (kind == Q4_K || kind == Q5_K) sure_less(less[l], &u, y[warp * 32 + l] + 4 * m);
                                }
                            }
                    }
            }
        for (int id = GROUP; id--;) sure_out(id, y[id], out, rows, n, row, token);
    }
}
void sure_reference(const short* x, const float* unit, const float* sum, const void* w, float* out, int rows, int cols, int n, int kind, int turned) {
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) out[(long long)t * rows + r] = sure_row(x + (long long)t * cols, unit + (long long)t * (cols / 32), sum + (long long)t * (cols / 32), w, r, rows, cols, kind, turned);
}
#endif
