// Producto MXFP4 en la GPU con el mismo orden de operaciones que kibo_mxfp4 con AVX2 (n = 1).
// Repite sus ocho carriles y sus FMA, así que el resultado es idéntico bit a bit.
// Se compila a PTX con scripts/build_swarm_gpu.py. El controlador de NVIDIA lo termina de
// traducir para cada tarjeta: no hace falta instalar CUDA.
typedef unsigned char u8;
typedef unsigned long long u64;

#ifdef __NVPTX__
#define KERNEL __attribute__((nvptx_kernel))
#define ROW (__nvvm_read_ptx_sreg_tid_x() + __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x())
#endif

#define INLINE static inline __attribute__((always_inline))

// Regla de todos los núcleos: primero se pide a la memoria todo lo de un tramo y después se calcula. La tarjeta se para
// cada vez que usa un dato que acaba de pedir. Si la entrada se pide valor a valor entre las cuentas, casi todo es espera.
typedef float four __attribute__((vector_size(16), may_alias));
typedef int fours __attribute__((vector_size(16), may_alias));

// 32 valores seguidos de la entrada, alineada a 16 bytes.
INLINE void take32(const float* x, float* out) {
    four v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = ((const four*)x)[i];
#pragma unroll
    for (int i = 0; i < 32; i++) out[i] = v[i / 4][i % 4];
}

// Lo mismo que half[s] en la CPU: 2 elevado a s - 128.
INLINE float half_scale(unsigned s) {
    union { unsigned u; float f; } z = {s >= 2 ? (s - 1) << 23 : s ? 0x00400000u : 0x00200000u};
    return z.f;
}

static inline __attribute__((always_inline)) float twice(u64 word, int nibble) {
    unsigned v = (unsigned)(word >> (4 * nibble)) & 15;
    int m = (0xC8643210u >> (4 * (v & 7))) & 15;
    return (float)(v & 8 ? -m : m);
}

INLINE float one_row(const float* x, const u64* blocks, const u8* scales, const float* bias, int r, int groups) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const u64* row = blocks + (long long)r * groups * 2;
    const u8* sc = scales + (long long)r * groups;
    for (int g = 0; g < groups; g += 2) {
        int n = g + 1 < groups ? 2 : 1;
        u64 w[4];
        unsigned z[2];
        float v[64];
        w[0] = row[2 * g], w[1] = row[2 * g + 1], z[0] = sc[g];
        take32(x + g * 32, v);
        if (n == 2) {
            w[2] = row[2 * g + 2], w[3] = row[2 * g + 3], z[1] = sc[g + 1];
            take32(x + g * 32 + 32, v + 32);
        } else
            w[2] = w[3] = 0, z[1] = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            if (k >= n) break;
            u64 lo = w[2 * k], hi = w[2 * k + 1];
            float h = half_scale(z[k]);
            const float* u = v + 32 * k;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float s = twice(lo, j) * u[j];
                s = __builtin_fmaf(twice(lo, j + 8), u[j + 8], s);
                s = __builtin_fmaf(twice(hi, j), u[j + 16], s);
                s = __builtin_fmaf(twice(hi, j + 8), u[j + 24], s);
                acc[j] = __builtin_fmaf(s, h, acc[j]);
            }
        }
    }
    float a = acc[0] + acc[4], b = acc[1] + acc[5], c = acc[2] + acc[6], d = acc[3] + acc[7];
    return ((a + c) + (b + d)) + bias[r];
}

static inline __attribute__((always_inline)) float bf16(unsigned short v) {
    union { unsigned u; float f; } z = {(unsigned)v << 16};
    return z.f;
}

// El mismo polinomio que exp8 en swarm.cpp.
static inline __attribute__((always_inline)) float exponential(float x) {
    x = x < 88.0f ? x : 88.0f;
    x = x > -87.0f ? x : -87.0f;
    float k = __builtin_rintf(x * 1.44269504f);
    float r = __builtin_fmaf(-k, 0.693359375f, x);
    r = __builtin_fmaf(-k, -2.12194440e-4f, r);
    float p = 1.0f / 720;
    p = __builtin_fmaf(p, r, 1.0f / 120);
    p = __builtin_fmaf(p, r, 1.0f / 24);
    p = __builtin_fmaf(p, r, 1.0f / 6);
    p = __builtin_fmaf(p, r, 0.5f);
    p = __builtin_fmaf(p, r, 1.0f);
    p = __builtin_fmaf(p, r, 1.0f);
    union { unsigned u; float f; } e = {(unsigned)((int)k + 127) << 23};
    return p * e.f;
}

// Igual que kibo_gate en swarm.cpp.
static inline __attribute__((always_inline)) void gate(int id, const float* wide, float* mid, int count) {
    if (id >= count) return;
    float g = wide[2 * id], u = wide[2 * id + 1];
    g = g < 7.0f ? g : 7.0f;
    u = u < 7.0f ? u : 7.0f;
    u = u > -7.0f ? u : -7.0f;
    mid[id] = ((u + 1.0f) * g) / (1.0f + exponential(g * -1.702f));
}

// Igual que kibo_silu en swarm.cpp.
static inline __attribute__((always_inline)) void silu(int id, const float* gate, const float* up, float* mid, int count) {
    if (id >= count) return;
    float g = gate[id];
    mid[id] = g / (1.0f + exponential(g * -1.0f)) * up[id];
}

// ----- Q4_0 de GGUF: 18 bytes por cada 32 pesos ------------------------------------------------
// Primero la escala FP16. Después, 16 bytes: los nibbles bajos son los pesos 0 a 15 y los altos, 16 a 31.
static inline __attribute__((always_inline)) float half_float(unsigned short v) {
    union { unsigned u; float f; } z = {(unsigned)(v & 0x7fff) << 13}, two112 = {0x77800000u};
    float f = z.f * two112.f;  // exacto, también con valores muy pequeños
    return v & 0x8000 ? -f : f;
}

static inline __attribute__((always_inline)) u64 word_at(const unsigned short* p) {
    return (u64)p[0] | (u64)p[1] << 16 | (u64)p[2] << 32 | (u64)p[3] << 48;
}

static inline __attribute__((always_inline)) float small(u64 word, int shift) { return (float)((int)(word >> shift & 15) - 8); }

// El mismo orden que q4 en swarm.cpp con un token.
static inline __attribute__((always_inline)) float row_q4(const float* x, const unsigned short* w, int r, int groups) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const unsigned short* p = w + (long long)r * groups * 9;
    for (int g = 0; g < groups; g++, p += 9) {
        float h = half_float(p[0]);
        u64 lo = word_at(p + 1), hi = word_at(p + 5);
        const float* v = x + g * 32;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float s = small(lo, 8 * j) * v[j];
            s = __builtin_fmaf(small(hi, 8 * j), v[j + 8], s);
            s = __builtin_fmaf(small(lo, 8 * j + 4), v[j + 16], s);
            s = __builtin_fmaf(small(hi, 8 * j + 4), v[j + 24], s);
            acc[j] = __builtin_fmaf(s, h, acc[j]);
        }
    }
    float a = acc[0] + acc[4], b = acc[1] + acc[5], c = acc[2] + acc[6], d = acc[3] + acc[7];
    return (a + c) + (b + d);
}

// Igual que kibo_gelu en swarm.cpp. Cada token lleva seguidas sus compuertas y sus valores.
static inline __attribute__((always_inline)) void gelu(int id, const float* wide, float* mid, int count, int inner) {
    if (id >= count) return;
    int t = id / inner, c = id % inner;
    float g = wide[(long long)t * 2 * inner + c], u = wide[(long long)t * 2 * inner + inner + c];
    float z = (g * 1.5957691216f) * __builtin_fmaf(g * g, 0.044715f, 1.0f);
    float s = 1.0f / (1.0f + exponential(0.0f - z));
    mid[id] = (g * s) * u;
}

// Compuerta SiLU con la misma forma: cada token lleva seguidas sus compuertas y sus valores.
INLINE void silu2(int id, const float* wide, float* mid, int count, int inner) {
    if (id >= count) return;
    const float* g = wide + (long long)(id / inner) * 2 * inner + id % inner;
    float a = g[0], b = g[inner];
    mid[id] = a / (1.0f + exponential(a * -1.0f)) * b;
}

// ----- Gemma 4, un token: atención, parte densa y puntuaciones ---------------------------------
// Las matrices se guardan giradas: la unidad ``u`` de 16 bits del bloque ``g`` de todas las filas va seguida, así
// los hilos vecinos leen posiciones vecinas. Unidades por bloque: 9 en Q4_0 y 105 en Q6_K.
INLINE void flip(int id, const unsigned short* from, unsigned short* to, int first, int count, int rows, int units) {
    if (id >= count * units) return;
    to[(long long)(id % units) * rows + first + id / units] = from[id];
}

// Producto BF16 de un token con la matriz girada. El mismo orden que kibo_bf16 en swarm.cpp: 32 sumas parciales.
INLINE void tall(int r, const float* x, const unsigned short* w, float* y, int rows, int cols) {
    if (r >= rows) return;
    float acc[32];
#pragma unroll
    for (int j = 0; j < 32; j++) acc[j] = 0;
    for (int c = 0; c < cols; c += 64) {
        unsigned short part[64];
        float v[64];
        int two = c + 32 < cols;
        const unsigned short* p = w + r + (long long)c * rows;
#pragma unroll
        for (int j = 0; j < 32; j++) part[j] = p[(long long)j * rows];
        take32(x + c, v);
        if (two) {
#pragma unroll
            for (int j = 32; j < 64; j++) part[j] = p[(long long)j * rows];
            take32(x + c + 32, v + 32);
        }
#pragma unroll
        for (int j = 0; j < 32; j++) acc[j] = __builtin_fmaf(bf16(part[j]), v[j], acc[j]);
        if (two)
#pragma unroll
            for (int j = 0; j < 32; j++) acc[j] = __builtin_fmaf(bf16(part[j + 32]), v[j + 32], acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = (acc[j] + acc[j + 8]) + (acc[j + 16] + acc[j + 24]);
    float a = acc[0] + acc[4], b = acc[1] + acc[5], c = acc[2] + acc[6], d = acc[3] + acc[7];
    y[r] = (a + c) + (b + d);
}

// ``n`` bloques seguidos: primero se piden todos a la memoria y luego se calcula. Con uno a uno, casi todo era esperar.
#define AHEAD 4
INLINE void words4(const unsigned short* p, long long rows, int n, unsigned c[AHEAD][9]) {
#pragma unroll
    for (int k = 0; k < n; k++)
#pragma unroll
        for (int u = 0; u < 9; u++) c[k][u] = p[(k * 9 + u) * rows];
}

INLINE float blocks4(const float* x, const unsigned short* p, long long rows, int n, float sum) {
    unsigned c[AHEAD][9];
    float v[AHEAD * 32], part[AHEAD];
    words4(p, rows, n, c);
#pragma unroll
    for (int k = 0; k < n; k++) take32(x + 32 * k, v + 32 * k);
#pragma unroll
    for (int k = 0; k < n; k++) {
        float a = 0, b = 0;
#pragma unroll
        for (int u = 0; u < 8; u++) {
            unsigned w = c[k][u + 1];
            a = __builtin_fmaf((float)((int)(w & 15) - 8), v[32 * k + 2 * u], a);
            b = __builtin_fmaf((float)((int)(w >> 4 & 15) - 8), v[32 * k + 2 * u + 16], b);
            a = __builtin_fmaf((float)((int)(w >> 8 & 15) - 8), v[32 * k + 2 * u + 1], a);
            b = __builtin_fmaf((float)((int)(w >> 12 & 15) - 8), v[32 * k + 2 * u + 17], b);
        }
        part[k] = (a + b) * half_float((unsigned short)c[k][0]);
    }
#pragma unroll
    for (int k = 0; k < n; k++) sum += part[k];
    return sum;
}

INLINE void flat4(int r, const float* x, const unsigned short* w, float* y, int rows, int groups) {
    if (r >= rows) return;
    float sum = 0;
    int g = 0;
    for (; g + AHEAD <= groups; g += AHEAD) sum = blocks4(x + g * 32, w + r + g * 9ll * rows, rows, AHEAD, sum);
    for (; g < groups; g++) sum = blocks4(x + g * 32, w + r + g * 9ll * rows, rows, 1, sum);
    y[r] = sum;
}

INLINE void flat6(int r, const float* x, const unsigned short* w, float* y, int rows, int groups) {
    if (r >= rows) return;
    float sum = 0;
#define U(i) ((unsigned)p[(long long)(i) * rows])
    const unsigned short* p = w + r;
    for (int g = 0; g < groups; g++, p += 105ll * rows) {
        float block = 0;
        unsigned scales[8], whole = U(104);
#pragma unroll
        for (int i = 0; i < 8; i++) scales[i] = U(96 + i);
#pragma unroll
        for (int h = 0; h < 4; h++) {  // 16 pesos seguidos de cada uno de los cuatro tramos
            int j = h / 2, k = h % 2 * 8;
            unsigned la[8], lb[8], lc[8];
            four in[16];
#pragma unroll
            for (int i = 0; i < 8; i++) la[i] = U(j * 32 + k + i), lb[i] = U(j * 32 + 16 + k + i), lc[i] = U(64 + j * 16 + k + i);
#pragma unroll
            for (int i = 0; i < 16; i++) in[i] = ((const four*)(x + g * 256 + j * 128 + 2 * k + i / 4 * 32))[i % 4];
#define V(l) in[(l) / 32 * 4 + (l) % 32 / 4][(l) % 4]
            float s[4] = {0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; i++) {
                unsigned a = la[i], b = lb[i], c = lc[i];
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    int t = 8 * e, l = 2 * i + e;
                    s[0] = __builtin_fmaf((float)((int)((a >> t & 15) | (c >> t & 3) << 4) - 32), V(l), s[0]);
                    s[1] = __builtin_fmaf((float)((int)((b >> t & 15) | (c >> (t + 2) & 3) << 4) - 32), V(l + 32), s[1]);
                    s[2] = __builtin_fmaf((float)((int)((a >> (t + 4) & 15) | (c >> (t + 4) & 3) << 4) - 32), V(l + 64), s[2]);
                    s[3] = __builtin_fmaf((float)((int)((b >> (t + 4) & 15) | (c >> (t + 6) & 3) << 4) - 32), V(l + 96), s[3]);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                int n = j * 8 + 2 * q + h % 2;
                block = __builtin_fmaf(s[q], (float)(signed char)(scales[n / 2] >> n % 2 * 8 & 255), block);
            }
        }
        sum = __builtin_fmaf(block, half_float((unsigned short)whole), sum);
    }
#undef U
#undef V
    y[r] = sum;
}

// raw: consultas, claves y valores de un token, por cabezas. Normaliza, gira y guarda la clave y el valor en su sitio.
// Las claves se guardan [grupo][d][sitio] y los valores [grupo][sitio][d]. ``copy`` recibe los nuevos, para la RAM.
INLINE void heads(int id, const float* raw, const float* norms, const float* turn, float* query, float* keys, float* values,
                  float* copy, int count, int groups, int d, int ring, int at, int same, float eps) {
    if (id >= count + 2 * groups) return;
    int key = id >= count, value = id >= count + groups, g = value ? id - count - groups : id - count;
    const float* x = raw + (long long)(value && same ? id - groups : id) * d;
    float s = 0;
    for (int j = 0; j < d; j += 8) {
        float part[8];
#pragma unroll
        for (int k = 0; k < 8; k++) part[k] = x[j + k];
#pragma unroll
        for (int k = 0; k < 8; k++) s = __builtin_fmaf(part[k], part[k], s);
    }
    float f = 1.0f / __builtin_sqrtf(s / d + eps);
    const float* w = norms + key * d;
    float* q = query + (long long)id * d;
    for (int j = 0; j < d / 2; j += 8) {
        float lo[8], hi[8], wl[8], wh[8], c[8], z[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            lo[i] = x[j + i], hi[i] = x[j + d / 2 + i], c[i] = turn[j + i], z[i] = turn[j + d / 2 + i];
            wl[i] = value ? 1.0f : w[j + i], wh[i] = value ? 1.0f : w[j + d / 2 + i];
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float a = lo[i] * f * wl[i], b = hi[i] * f * wh[i];
            int l = j + i, h = j + d / 2 + i;
            if (value) {
                copy[(long long)(groups + g) * d + l] = values[((long long)g * ring + at) * d + l] = a;
                copy[(long long)(groups + g) * d + h] = values[((long long)g * ring + at) * d + h] = b;
                continue;
            }
            float m = a * c[i] - b * z[i], n = b * c[i] + a * z[i];
            if (key) {
                keys[((long long)g * d + l) * ring + at] = copy[(long long)g * d + l] = m;
                keys[((long long)g * d + h) * ring + at] = copy[(long long)g * d + h] = n;
            } else
                q[l] = m, q[h] = n;
        }
    }
}

// Lleva a la tarjeta claves y valores que se calcularon en la CPU. from: [token][clave o valor][grupo][d].
INLINE void keep_kv(int id, const float* from, float* keys, float* values, int groups, int d, int ring, int start, int n) {
    int each = groups * d;
    if (id >= 2 * each * n) return;
    int t = id / (2 * each), at = (start + t) % ring, rest = id % (2 * each), g = rest % each / d, j = rest % d;
    if (rest < each) keys[((long long)g * d + j) * ring + at] = from[id];
    else values[((long long)g * ring + at) * d + j] = from[id];
}

INLINE void score(int id, const float* query, const float* keys, float* out, int count, int groups, int d, int ring, int seen) {
    if (id >= count * seen) return;
    int h = id / seen, t = id % seen;
    const float *q = query + (long long)h * d, *k = keys + (long long)(h / (count / groups)) * d * ring + t;
    float s = 0;
    for (int j = 0; j < d; j += 32) {
        float a[32], b[32];
        take32(q + j, a);
#pragma unroll
        for (int i = 0; i < 32; i++) b[i] = k[(long long)(j + i) * ring];
#pragma unroll
        for (int i = 0; i < 32; i++) s = __builtin_fmaf(a[i], b[i], s);
    }
    out[id] = s;
}

// El máximo de cada tramo de 32. Se aplica varias veces hasta que queda uno por cabeza.
INLINE void peak(int id, const float* from, float* to, int count, int seen) {
    int parts = (seen + 31) / 32;
    if (id >= count * parts) return;
    int h = id / parts, first = id % parts * 32;
    const float* x = from + (long long)h * seen;
    float v[32], top;
#pragma unroll
    for (int i = 0; i < 32; i++) v[i] = x[first + i < seen ? first + i : first];
    top = v[0];
#pragma unroll
    for (int i = 1; i < 32; i++) top = v[i] > top ? v[i] : top;
    to[id] = top;
}

INLINE void soft(int id, float* scores, const float* top, int count, int seen) {
    if (id < count * seen) scores[id] = exponential(scores[id] - top[id / seen]);
}

INLINE void blend(int id, const float* share, const float* values, float* out, int count, int groups, int d, int ring, int seen) {
    if (id >= count * d) return;
    int h = id / d, j = id % d, t = 0;
    const float *p = share + (long long)h * seen, *v = values + (long long)(h / (count / groups)) * ring * d + j;
    float s = 0, all = 0;
    for (; t + 16 <= seen; t += 16) {
        float a[16], b[16];
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = p[t + i], b[i] = v[(long long)(t + i) * d];
#pragma unroll
        for (int i = 0; i < 16; i++) all += a[i], s = __builtin_fmaf(a[i], b[i], s);
    }
    for (; t < seen; t++) all += p[t], s = __builtin_fmaf(p[t], v[(long long)t * d], s);
    out[id] = s / all;
}

// ----- Expertos Q4_0 con la entrada en enteros: los mismos bits que Short, q4_short y kibo_gelu en swarm.cpp -----
INLINE void round32(const float* part, short* v, float* unit) {
    float top = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        float a = part[i] < 0 ? -part[i] : part[i];
        top = a > top ? a : top;
    }
    float u = top > 1e-30f ? top / 32767 : 1.0f, inverse = 1 / u;
    *unit = u;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        int n = (int)__builtin_rintf(part[i] * inverse);
        v[i] = (short)(n > 32767 ? 32767 : n < -32768 ? -32768 : n);
    }
}

INLINE void shrink(int id, const float* x, short* v, float* unit, int groups) {
    if (id >= groups) return;
    float part[32];
#pragma unroll
    for (int i = 0; i < 32; i++) part[i] = x[id * 32 + i];
    round32(part, v + id * 32, unit + id);
}

// Dos bloques: el par va a ``a`` y el impar a ``b``, como en la CPU.
INLINE void pairs4(const short* x, const float* unit, const unsigned short* p, long long rows, int n, float* a, float* b) {
    unsigned c[AHEAD][9];
    fours in[AHEAD * 4];
    float each[AHEAD];
    words4(p, rows, n, c);
#pragma unroll
    for (int k = 0; k < 4 * n; k++) in[k] = ((const fours*)x)[k];
#pragma unroll
    for (int k = 0; k < n; k++) each[k] = unit[k];
#pragma unroll
    for (int k = 0; k < n; k++) {
        float f = half_float((unsigned short)c[k][0]) * each[k];
#pragma unroll
        for (int j = 0; j < 8; j++) {  // la unidad j lleva los pesos 2j, 2j+1, 2j+16 y 2j+17
            unsigned w = c[k][j + 1];
            int u = in[4 * k + j / 4][j % 4], t = in[4 * k + 2 + j / 4][j % 4];  // dos valores de 16 bits en cada uno
            int s = ((int)(w & 15) - 8) * (short)u + ((int)(w >> 8 & 15) - 8) * (u >> 16);
            s += ((int)(w >> 4 & 15) - 8) * (short)t + ((int)(w >> 12 & 15) - 8) * (t >> 16);
            if (k % 2) b[j] = __builtin_fmaf((float)s, f, b[j]);
            else a[j] = __builtin_fmaf((float)s, f, a[j]);
        }
    }
}

INLINE void short4(int r, const short* x, const float* unit, const unsigned short* w, float* y, int rows, int groups) {
    if (r >= rows) return;
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0}, b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int g = 0;
    for (; g + AHEAD <= groups; g += AHEAD) pairs4(x + g * 32, unit + g, w + r + g * 9ll * rows, rows, AHEAD, a, b);
    for (; g < groups; g += 2) pairs4(x + g * 32, unit + g, w + r + g * 9ll * rows, rows, 2, a, b);  // siempre hay un número par
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] += b[j];
    float k = a[0] + a[4], l = a[1] + a[5], m = a[2] + a[6], n = a[3] + a[7];
    y[r] = (k + m) + (l + n);
}

// Varios expertos en un solo encargo. ``skip``: posición de la matriz dentro de cada uno. ``apart``: si cada uno tiene su entrada.
INLINE void crowd(int id, const short* x, const float* unit, float* y, int rows, int groups, int count, int skip, int apart, u64 e0,
                  u64 e1, u64 e2, u64 e3, u64 e4, u64 e5, u64 e6, u64 e7) {
    int k = id / rows;
    if (k >= count) return;
    u64 place = k < 4 ? (k < 2 ? (k ? e1 : e0) : (k == 2 ? e2 : e3)) : (k < 6 ? (k == 4 ? e4 : e5) : (k == 6 ? e6 : e7));
    int from = apart ? k * groups : 0;
    short4(id % rows, x + from * 32, unit + from, (const unsigned short*)(place + (u64)skip), y + (long long)k * rows, rows, groups);
}

// Compuerta y paso a enteros de un tramo de 32 valores: gelu y shrink seguidos.
INLINE void narrow(int id, const float* wide, short* v, float* unit, int inner, int count) {
    int groups = inner / 32;
    if (id >= groups * count) return;
    const float *g = wide + (long long)(id / groups) * 2 * inner + id % groups * 32, *u = g + inner;
    float part[32], up[32];
#pragma unroll
    for (int i = 0; i < 32; i++) part[i] = g[i], up[i] = u[i];
#pragma unroll
    for (int i = 0; i < 32; i++) {
        float z = (part[i] * 1.5957691216f) * __builtin_fmaf(part[i] * part[i], 0.044715f, 1.0f);
        part[i] = (part[i] * (1.0f / (1.0f + exponential(0.0f - z)))) * up[i];
    }
    round32(part, v + id * 32, unit + id);
}

// ----- Expertos GGUF Q4_K (12), Q5_K (13) y Q6_K (14): los mismos bits que k_short y q6_short en swarm.cpp -----
// Unidades de 16 bits por bloque de 256 pesos: 72, 88 y 105. ``u``, ``t``: dos valores de 16 bits en cada entero.
INLINE int four_products(int w0, int w1, int w2, int w3, int u, int t) { return w0 * (short)u + w1 * (u >> 16) + w2 * (short)t + w3 * (t >> 16); }

// Un bloque de Q4_K o Q5_K. ``less``: lo que restan los mínimos, un carril por cada 32 pesos.
INLINE void block_k(const short* x, const float* unit, const float* sum, const unsigned short* p, long long rows, int five, float* a, float* b, float* less) {
    unsigned h[8], bits[16];
    float each[8], all[8];
#pragma unroll
    for (int i = 0; i < 8; i++) h[i] = p[i * rows], each[i] = unit[i], all[i] = sum[i];
#pragma unroll
    for (int i = 0; i < 16; i++) bits[i] = five ? p[(8 + i) * rows] : 0;
    const float d = half_float((unsigned short)h[0]), m = half_float((unsigned short)h[1]);
    const unsigned s0 = h[2] | h[3] << 16, s1 = h[4] | h[5] << 16, s2 = h[6] | h[7] << 16;
    const unsigned v[4] = {s0 & 0x3f3f3f3f, (s2 & 0x0f0f0f0f) | (s0 >> 6 & 0x03030303) << 4, s1 & 0x3f3f3f3f, (s2 >> 4 & 0x0f0f0f0f) | (s1 >> 6 & 0x03030303) << 4};
    const unsigned short* q = p + (five ? 24 : 8) * rows;
#pragma unroll
    for (int i = 0; i < 8; i++) less[i] = __builtin_fmaf((float)(v[2 + i / 4] >> i % 4 * 8 & 255) * m, all[i], less[i]);
#pragma unroll
    for (int i = 0; i < 4; i++) {  // 64 pesos: los nibbles bajos son los 32 primeros
        unsigned w[16];
        fours in[8];
#pragma unroll
        for (int j = 0; j < 16; j++) w[j] = q[(16 * i + j) * rows];
#pragma unroll
        for (int j = 0; j < 8; j++) in[j] = ((const fours*)x)[8 * i + j];
        const float f = (float)(v[i / 2] >> i % 2 * 16 & 255) * each[2 * i] * d, g = (float)(v[i / 2] >> (i % 2 * 16 + 8) & 255) * each[2 * i + 1] * d;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const unsigned c = w[j], e = w[j + 8], k = bits[j] >> 2 * i, l = bits[j + 8] >> 2 * i;
#define LOW(c, k) (int)((c & 15) | (k & 1) << 4), (int)((c >> 8 & 15) | (k >> 8 & 1) << 4)
            const int s = four_products(LOW(c, k), LOW(e, l), in[j / 4][j % 4], in[2 + j / 4][j % 4]);
            const int z = four_products(LOW((c >> 4), (k >> 1)), LOW((e >> 4), (l >> 1)), in[4 + j / 4][j % 4], in[6 + j / 4][j % 4]);
#undef LOW
            a[j] = __builtin_fmaf((float)s, f, a[j]);
            b[j] = __builtin_fmaf((float)z, g, b[j]);
        }
    }
}

INLINE void block_6(const short* x, const float* unit, const unsigned short* p, long long rows, float* a, float* b) {
    unsigned sc[8];
    float each[8];
#pragma unroll
    for (int i = 0; i < 8; i++) sc[i] = p[(96 + i) * rows], each[i] = unit[i];
    const float d = half_float(p[104 * rows]);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        unsigned high[16];
#pragma unroll
        for (int j = 0; j < 16; j++) high[j] = p[(64 + 16 * half + j) * rows];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned w[16];
            fours in[4];
#pragma unroll
            for (int j = 0; j < 16; j++) w[j] = p[(32 * half + k % 2 * 16 + j) * rows];
#pragma unroll
            for (int j = 0; j < 4; j++) in[j] = ((const fours*)x)[16 * half + 4 * k + j];
            const int at = 4 * half + k;
            const float f = (float)(signed char)(sc[at] & 255) * d * each[at], g = (float)(signed char)(sc[at] >> 8) * d * each[at];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const unsigned c = w[j] >> k / 2 * 4, e = high[j] >> 2 * k;
                const int u = in[j / 4][j % 4], v0 = (int)((c & 15) | (e & 3) << 4) - 32, v1 = (int)((c >> 8 & 15) | (e >> 8 & 3) << 4) - 32;
                const float s = (float)(v0 * (short)u + v1 * (u >> 16));
                if (j < 8) a[j] = __builtin_fmaf(s, f, a[j]);
                else b[j - 8] = __builtin_fmaf(s, g, b[j - 8]);
            }
        }
    }
}

// Un bloque de Q8_0: los tramos pares van a ``a`` y los impares a ``b``, como en q8_short.
INLINE void block_8(const short* x, const float* unit, const unsigned short* p, long long rows, float* a, float* b) {
#pragma unroll
    for (int k = 0; k < 8; k++) {
        unsigned w[17];
        fours in[4];
#pragma unroll
        for (int j = 0; j < 17; j++) w[j] = p[(17 * k + j) * rows];
#pragma unroll
        for (int j = 0; j < 4; j++) in[j] = ((const fours*)x)[4 * k + j];
        const float f = half_float((unsigned short)w[0]) * unit[k];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int c = (int)w[1 + j], e = (int)w[9 + j];
            const float s = (float)four_products((signed char)(c & 255), (signed char)(c >> 8), (signed char)(e & 255), (signed char)(e >> 8), in[j / 4][j % 4], in[2 + j / 4][j % 4]);
            if (k % 2) b[j] = __builtin_fmaf(s, f, b[j]);
            else a[j] = __builtin_fmaf(s, f, a[j]);
        }
    }
}

INLINE void short_k(int r, const short* x, const float* unit, const float* sum, const unsigned short* w, float* y, int rows, int blocks, int kind) {
    if (r >= rows) return;
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0}, b[8] = {0, 0, 0, 0, 0, 0, 0, 0}, less[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long units = kind == 14 ? 105 : kind == 13 ? 88 : kind == 8 ? 136 : 72;
    for (int c = 0; c < blocks; c++) {
        const unsigned short* p = w + r + c * units * rows;
        if (kind == 8) block_8(x + c * 256, unit + c * 8, p, rows, a, b);
        else if (kind == 14) block_6(x + c * 256, unit + c * 8, p, rows, a, b);
        else if (kind == 13) block_k(x + c * 256, unit + c * 8, sum + c * 8, p, rows, 1, a, b, less);
        else block_k(x + c * 256, unit + c * 8, sum + c * 8, p, rows, 0, a, b, less);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] = kind == 14 || kind == 8 ? a[j] + b[j] : a[j] + b[j] - less[j];
    float k = a[0] + a[4], l = a[1] + a[5], m = a[2] + a[6], n = a[3] + a[7];
    y[r] = (k + m) + (l + n);
}

// Como ``crowd``. Cada experto tiene ``width`` tramos de 32 en la entrada.
INLINE void crowd_k(int id, const short* x, const float* unit, const float* sum, float* y, int rows, int blocks, int count, int skip, int apart, int kind,
                    u64 e0, u64 e1, u64 e2, u64 e3, u64 e4, u64 e5, u64 e6, u64 e7) {
    int k = id / rows;
    if (k >= count) return;
    u64 place = k < 4 ? (k < 2 ? (k ? e1 : e0) : (k == 2 ? e2 : e3)) : (k < 6 ? (k == 4 ? e4 : e5) : (k == 6 ? e6 : e7));
    int from = apart ? k * blocks * 8 : 0;
    short_k(id % rows, x + from * 32, unit + from, sum + from, (const unsigned short*)(place + (u64)skip), y + (long long)k * rows, rows, blocks, kind);
}

// Compuerta SiLU, paso a enteros y suma de un tramo de 32 valores.
INLINE void narrow_k(int id, const float* wide, short* v, float* unit, float* sum, int inner, int count) {
    int groups = inner / 32, total = 0;
    if (id >= groups * count) return;
    const float *g = wide + (long long)(id / groups) * 2 * inner + id % groups * 32, *u = g + inner;
    float part[32], up[32];
    short all[32];
#pragma unroll
    for (int i = 0; i < 32; i++) part[i] = g[i], up[i] = u[i];
#pragma unroll
    for (int i = 0; i < 32; i++) part[i] = part[i] / (1.0f + exponential(part[i] * -1.0f)) * up[i];
    round32(part, all, unit + id);
#pragma unroll
    for (int i = 0; i < 32; i++) v[id * 32 + i] = all[i], total += all[i];
    sum[id] = (float)total * unit[id];
}

// Lo mismo, sin compuerta: la entrada de una matriz de atención.
INLINE void slender(int id, const float* x, short* v, float* unit, float* sum, int groups) {
    int total = 0;
    if (id >= groups) return;
    float part[32];
    short all[32];
    take32(x + id * 32, part);
    round32(part, all, unit + id);
#pragma unroll
    for (int i = 0; i < 32; i++) v[id * 32 + i] = all[i], total += all[i];
    sum[id] = (float)total * unit[id];
}

// ----- Atención lineal de Qwen3.5/3.6 para uno o muchos tokens: los mismos bits que linear3 en ternary.inc -----
INLINE float lanes8(const float* s) { return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7])); }

// Convolución de cada columna con los tres tokens anteriores, y SiLU. ``raw``: n filas de ``both`` valores.
INLINE void stir(int id, const float* raw, const float* w, const float* past, float* out, int both, int n) {
    if (id >= both * n) return;
    int t = id / both, c = id % both;
    float v[4], k[4], s = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = t - 3 + i < 0 ? past[(long long)(t + i) * both + c] : raw[(long long)(t - 3 + i) * both + c], k[i] = w[(long long)i * both + c];
#pragma unroll
    for (int i = 0; i < 4; i++) s = __builtin_fmaf(k[i], v[i], s);
    out[id] = s / (1.0f + exponential(0.0f - (s > 87.0f ? 87.0f : s < -87.0f ? -87.0f : s)));
}

// Los tres últimos tokens, para la próxima vez.
INLINE void recall(int c, const float* raw, float* past, int both, int n) {
    if (c >= both) return;
    float v[3];
#pragma unroll
    for (int i = 0; i < 3; i++) v[i] = n - 3 + i < 0 ? past[(long long)(n + i) * both + c] : raw[(long long)(n - 3 + i) * both + c];
#pragma unroll
    for (int i = 0; i < 3; i++) past[(long long)i * both + c] = v[i];
}

// Consultas y claves con longitud uno. Un hilo por vector.
INLINE void level(int id, float* mix, int count, int d, int both, int n, float eps) {
    if (id >= count * n) return;
    float *p = mix + (long long)(id / count) * both + id % count * d, a[8], b[8], v[32];
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = b[i] = 0;
    for (int c = 0; c < d; c += 32) {
        take32(p + c, v);
#pragma unroll
        for (int i = 0; i < 32; i++) {
            if (i / 8 % 2) b[i % 8] = __builtin_fmaf(v[i], v[i], b[i % 8]);
            else a[i % 8] = __builtin_fmaf(v[i], v[i], a[i % 8]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] += b[i];
    float f = 1 / __builtin_sqrtf(lanes8(a) + eps);
    for (int c = 0; c < d; c += 32) {
        take32(p + c, v);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            four o = {v[4 * i] * f, v[4 * i + 1] * f, v[4 * i + 2] * f, v[4 * i + 3] * f};
            ((four*)(p + c))[i] = o;
        }
    }
}

// Salida de cada cabeza: norma, pesos y compuerta.
INLINE void seal(int id, const float* x, const float* norm, const float* gate, float* out, int hk, int hv, int d, int grouped, int n, float eps) {
    int wide = hv * d;
    if (id >= wide * n) return;
    int t = id / wide, v = id % wide / d, j = id % d, to = grouped ? v % hk * (hv / hk) + v / hk : v;
    const float* p = x + (long long)t * wide + v * d;
    float s[8], z = gate[id], c = z > 87.0f ? 87.0f : z < -87.0f ? -87.0f : z;
#pragma unroll
    for (int i = 0; i < 8; i++) s[i] = 0;
    for (int k = 0; k < d; k += 32) {
        float a[32];
        take32(p + k, a);
#pragma unroll
        for (int i = 0; i < 32; i++) s[i % 8] = __builtin_fmaf(a[i], a[i], s[i % 8]);
    }
    out[(long long)t * wide + to * d + j] = p[j] * (1 / __builtin_sqrtf(lanes8(s) / d + eps)) * norm[j] * (z / (1.0f + exponential(0.0f - c)));
}

// ----- Modelos densos con pesos de tres valores (TQ1_0) y atención lineal: ternary.py --------------
// Las matrices van giradas por bytes: el byte ``m`` del tramo ``b`` de todas las filas va seguido. Un hilo lee de una vez
// ese byte de cuatro filas. Cada byte lleva cinco pesos, que salen multiplicando por 3 y mirando lo que rebosa.
INLINE void turn3(int id, const u8* from, unsigned* to, int first, int count, int rows, int bytes) {
    if (id >= count / 4 * bytes) return;
    int four = id % (count / 4) * 4, m = id / (count / 4);
    unsigned v = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) v |= (unsigned)from[(long long)(four + i) * bytes + m] << (8 * i);
    to[(long long)m * (rows / 4) + (first + four) / 4] = v;
}

INLINE void walsh32(float* v) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2)
#pragma unroll
        for (int i = 0; i < 32; i++)
            if (!(i & h)) {
                float a = v[i], b = v[i + h];
                v[i] = a + b, v[i + h] = a - b;
            }
}

// La rotación de 1024 valores se hace en dos pasos de 32 por 32. ``part`` recibe la suma de cuadrados de cada hilo.
INLINE void walk1(int id, const float* x, const float* w, const float* signs, float* out, float* part, int cols, int weighed, int before) {
    if (id >= cols / 32) return;
    int at = id / 32 * 1024 + id % 32;
    float v[32], u[32], s = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) v[i] = x[at + 32 * i];
#pragma unroll
    for (int i = 0; i < 32; i++) s = __builtin_fmaf(v[i], v[i], s);
    if (weighed) {
#pragma unroll
        for (int i = 0; i < 32; i++) u[i] = w[at + 32 * i];
#pragma unroll
        for (int i = 0; i < 32; i++) v[i] *= u[i];
    }
    if (before) {
#pragma unroll
        for (int i = 0; i < 32; i++) v[i] *= signs[at + 32 * i];
    }
    walsh32(v);
#pragma unroll
    for (int i = 0; i < 32; i++) out[at + 32 * i] = v[i];
    part[id] = s;
}

INLINE void walk2(int id, const float* in, const float* part, const float* signs, float* out, float* factor, int cols, int weighed, int before, float eps) {
    if (id >= cols / 32) return;
    float v[32], f = 0.03125f;
    take32(in + id * 32, v);
    if (weighed) {
        float all = 0;
        for (int i = 0; i < cols / 32; i += 32) {
            float p[32];
            take32(part + i, p);
#pragma unroll
            for (int j = 0; j < 32; j++) all += p[j];
        }
        float n = 1.0f / __builtin_sqrtf(all / cols + eps);
        f *= n;
        if (!id) *factor = n;
    }
    walsh32(v);
    if (before) {
#pragma unroll
        for (int i = 0; i < 32; i++) out[id * 32 + i] = v[i] * f;
        return;
    }
    float s[32];
    take32(signs + id * 32, s);
#pragma unroll
    for (int i = 0; i < 32; i++) out[id * 32 + i] = v[i] * f * s[i];
}

// Entrada en 8 bits por tramos de 256. Se guarda en el orden en que ``trit4`` la usa.
INLINE void bytes3(int id, const float* x, int* y, float* unit, int* sum, int spans) {
    if (id >= spans * 8) return;
    const float* p = x + id / 8 * 256;
    float top = 0;
    for (int b = 0; b < 256; b += 32) {
        float v[32];
        take32(p + b, v);
#pragma unroll
        for (int i = 0; i < 32; i++) {
            float a = v[i] < 0 ? -v[i] : v[i];
            top = a > top ? a : top;
        }
    }
    float f = top > 0 ? 127 / top : 0;
    int all = 0, own = id % 8;
    for (int b = 0; b < 8; b++) {
        float v[32];
        take32(p + b * 32, v);
#pragma unroll
        for (int i = 0; i < 32; i++) {
            int q = (int)__builtin_rintf(v[i] * f), c = b * 32 + i;
            all += q;
            if (b == own) {
                int to = c < 160 ? c % 32 * 5 + c / 32 : c < 240 ? 160 + (c - 160) % 16 * 5 + (c - 160) / 16 : 240 + (c - 240) % 4 * 4 + (c - 240) / 4;
                y[id / 8 * 256 + to] = q;
            }
        }
    }
    if (!own) unit[id / 8] = top / 127, sum[id / 8] = all;
}

// ``count`` bytes seguidos de cuatro filas, con ``digits`` pesos cada uno.
INLINE void open3(const unsigned* w, long long apart, const int* y, int count, int digits, int* a, int* c) {
    unsigned p[16], q[16];
    fours v[20];
#pragma unroll
    for (int m = 0; m < count; m++) p[m] = w[m * apart];
#pragma unroll
    for (int i = 0; i < count * digits / 4; i++) v[i] = ((const fours*)y)[i];
#pragma unroll
    for (int m = 0; m < count; m++) q[m] = p[m] >> 8 & 0x00ff00ff, p[m] &= 0x00ff00ff;
#pragma unroll
    for (int m = 0; m < count; m++)
#pragma unroll
        for (int n = 0; n < digits; n++) {
            int k = m * digits + n, u = v[k / 4][k % 4];
            p[m] *= 3, q[m] *= 3;
            *a += (int)(p[m] >> 8 & 0x00030003) * u, *c += (int)(q[m] >> 8 & 0x00030003) * u;
            p[m] &= 0x00ff00ff, q[m] &= 0x00ff00ff;
        }
}

// Dos sumas de 16 bits con signo que viajan en un entero.
INLINE void apart3(int v, int* low, int* high) {
    int l = (short)v;
    *low += l, *high += (v - l) >> 16;
}

// Cuatro filas por hilo y una parte de las columnas: así hay trabajo para toda la tarjeta. ``fold3`` junta las partes.
INLINE void trit4(int id, const int* y, const float* unit, const int* sum, const unsigned* w, float* out, int rows, int spans, int each) {
    int four = rows / 4, parts = (spans + each - 1) / each;
    if (id >= four * parts) return;
    int r = id % four, part = id / four, last = (part + 1) * each < spans ? (part + 1) * each : spans;
    float acc[4] = {0, 0, 0, 0};
    for (int b = part * each; b < last; b++) {
        const unsigned* p = w + r + (long long)b * 54 * four;
        const int* v = y + b * 256;
        int s[4] = {0, 0, 0, 0};
        unsigned lo = p[52ll * four], hi = p[53ll * four];
#pragma unroll
        for (int g = 0; g < 3; g++) {
            int a = 0, c = 0;  // 96 pesos como mucho: caben en 16 bits
            open3(p + 16ll * g * four, four, v + 80 * g, 16, 5, &a, &c);
            if (g == 2) open3(p + 48ll * four, four, v + 240, 4, 4, &a, &c);
            apart3(a, &s[0], &s[2]), apart3(c, &s[1], &s[3]);
        }
        float f = unit[b];
        int less = sum[b];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float d = half_float((unsigned short)((lo >> (8 * i) & 255) | (hi >> (8 * i) & 255) << 8));
            acc[i] = __builtin_fmaf((float)(s[i] - less), d * f, acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) out[(long long)part * rows + r * 4 + i] = acc[i];
}

INLINE void fold3(int id, const float* in, float* out, int rows, int parts) {
    if (id >= rows) return;
    float s = 0;
    for (int p = 0; p < parts; p++) s += in[(long long)p * rows + id];
    out[id] = s;
}

INLINE void add3(int id, float* x, const float* y, int count) {
    if (id < count) x[id] += y[id];
}

// Productos pequeños en FP32, por tramos de 128 columnas. La entrada aún no lleva su factor de normalización.
INLINE void slim3(int id, const float* x, const float* w, const float* m, float* out, int rows, int cols) {
    int parts = cols / 128;
    if (id >= rows * parts) return;
    int r = id / parts, at = id % parts * 128;
    float s = 0;
#pragma unroll
    for (int b = 0; b < 4; b++) {
        float a[32], c[32], d[32];
        take32(x + at + b * 32, a), take32(w + at + b * 32, c), take32(m + (long long)r * cols + at + b * 32, d);
#pragma unroll
        for (int i = 0; i < 32; i++) s = __builtin_fmaf(a[i] * c[i], d[i], s);
    }
    out[id] = s;
}

// Convolución con los tres tokens anteriores, que esperan en una rueda de cuatro sitios.
INLINE void conv3(int id, const float* raw, const float* w, float* past, float* out, int both, int pos) {
    if (id >= both) return;
    float s = 0, now = raw[id];
#pragma unroll
    for (int i = 0; i < 3; i++) s = __builtin_fmaf(w[(long long)i * both + id], past[(long long)((pos + 1 + i) % 4) * both + id], s);
    s = __builtin_fmaf(w[3ll * both + id], now, s);
    past[(long long)(pos % 4) * both + id] = now;
    out[id] = s / (1.0f + exponential(0.0f - s));
}

INLINE float sums3(const float* p, int count) {
    float s = 0;
    for (int i = 0; i < count; i++) s += p[i];
    return s;
}

// Un hilo por fila de la matriz de cada cabeza: olvida, aprende y responde.
INLINE void delta3(int id, const float* mix, const float* gates, const float* factor, const float* bias, float* state, float* out, int hk, int hv, int d,
                   int parts, float eps) {
    if (id >= hv * d) return;
    int v = id / d, j = id % d;
    const float *q = mix + v % hk * d, *k = q + hk * d;
    float f = *factor, z = sums3(gates + v * parts, parts) * f + bias[v], b = sums3(gates + (hv + v) * parts, parts) * f;
    // log(1 + e^z), con la misma exponencial. Para z muy negativo, e^z.
    float e = exponential(z < 0 ? z : 0.0f - z), g = e / (2.0f + e), h = g * g, l = 1.0f / 15;
    l = __builtin_fmaf(l, h, 1.0f / 13), l = __builtin_fmaf(l, h, 1.0f / 11), l = __builtin_fmaf(l, h, 1.0f / 9), l = __builtin_fmaf(l, h, 1.0f / 7);
    l = __builtin_fmaf(l, h, 0.2f), l = __builtin_fmaf(l, h, 1.0f / 3), l = __builtin_fmaf(l, h, 1.0f);
    l = 2 * g * l + (z > 0 ? z : 0);
    float fade = exponential(l * bias[hv + v]), beta = 1.0f / (1.0f + exponential(0.0f - b));
    float* row = state + (long long)id * d;
    float rk = 0, rq = 0, kk = 0, qq = 0, qk = 0;
    for (int i = 0; i < d; i += 32) {
        float a[32], c[32], r[32];
        take32(q + i, a), take32(k + i, c), take32(row + i, r);
#pragma unroll
        for (int t = 0; t < 32; t++) {
            rk = __builtin_fmaf(r[t], c[t], rk), rq = __builtin_fmaf(r[t], a[t], rq);
            kk = __builtin_fmaf(c[t], c[t], kk), qq = __builtin_fmaf(a[t], a[t], qq), qk = __builtin_fmaf(a[t], c[t], qk);
        }
    }
    float fk = 1.0f / __builtin_sqrtf(kk + eps), fq = 1.0f / __builtin_sqrtf(qq + eps);
    float more = (mix[(2 * hk + v) * d + j] - fade * rk * fk) * beta;
    for (int i = 0; i < d; i += 32) {
        float c[32], r[32];
        take32(k + i, c), take32(row + i, r);
#pragma unroll
        for (int t = 0; t < 32; t++) r[t] = __builtin_fmaf(r[t], fade, more * fk * c[t]);
#pragma unroll
        for (int t = 0; t < 8; t++) {
            four o = {r[4 * t], r[4 * t + 1], r[4 * t + 2], r[4 * t + 3]};
            ((four*)(row + i))[t] = o;
        }
    }
    out[id] = (fade * rq + more * fk * qk) * fq / __builtin_sqrtf((float)d);
}

INLINE void close3(int id, const float* x, const float* norm, const float* gate, float* out, int hk, int hv, int d, int grouped, float eps) {
    if (id >= hv * d) return;
    int v = id / d, j = id % d, to = grouped ? v % hk * (hv / hk) + v / hk : v;
    float s = 0, z = gate[id];
    for (int i = 0; i < d; i += 32) {
        float a[32];
        take32(x + v * d + i, a);
#pragma unroll
        for (int t = 0; t < 32; t++) s = __builtin_fmaf(a[t], a[t], s);
    }
    out[to * d + j] = x[id] / __builtin_sqrtf(s / d + eps) * norm[j] * (z / (1.0f + exponential(0.0f - z)));
}

// Atención normal: raw trae [consulta, compuerta] por cabeza, las claves y los valores. ``turn``: cosenos y senos.
INLINE void asks3(int id, const float* raw, const float* norms, const float* turn, float* query, float* keys, float* values, int count, int groups,
                  int d, int half, int ring, int at, float eps) {
    if (id >= count + 2 * groups) return;
    int g = id - count;
    const float* x = raw + (id < count ? 2ll * id * d : (2ll * count + g) * d);
    if (g >= groups) {
        float* to = values + ((long long)(g - groups) * ring + at) * d;
        for (int j = 0; j < d; j += 32) {
            float a[32];
            take32(x + j, a);
#pragma unroll
            for (int i = 0; i < 32; i++) to[j + i] = a[i];
        }
        return;
    }
    float s = 0;
    for (int j = 0; j < d; j += 32) {
        float a[32];
        take32(x + j, a);
#pragma unroll
        for (int i = 0; i < 32; i++) s = __builtin_fmaf(a[i], a[i], s);
    }
    float f = 1.0f / __builtin_sqrtf(s / d + eps);
    const float* w = norms + (g >= 0 ? d : 0);
    if (g < 0) f /= __builtin_sqrtf((float)d);
    for (int j = 0; j < d; j++) {
        float v = x[j] * w[j];
        if (j < half) v = v * turn[j] - x[j + half] * w[j + half] * turn[j + half];
        else if (j < 2 * half) v = v * turn[j - half] + x[j - half] * w[j - half] * turn[j];
        if (g < 0) query[(long long)id * d + j] = v * f;
        else keys[((long long)g * d + j) * ring + at] = v * f;
    }
}

INLINE void leave3(int id, const float* x, const float* raw, float* out, int count, int d) {
    if (id >= count * d) return;
    out[id] = x[id] / (1.0f + exponential(0.0f - raw[(2ll * (id / d) + 1) * d + id % d]));
}

// Q3_K girado por unidades de 16 bits: 16 de bits altos, 32 de bits bajos, 6 de escalas y la escala general.
INLINE void flat3(int r, const int* y, const float* unit, const unsigned short* w, float* out, int rows, int spans) {
    if (r >= rows) return;
    float acc = 0;
    for (int b = 0; b < spans; b++) {
        const unsigned short* p = w + r + b * 55ll * rows;
        unsigned z[7];
        int total = 0;
#pragma unroll
        for (int i = 0; i < 7; i++) z[i] = p[(48ll + i) * rows];
#pragma unroll
        for (int g = 0; g < 2; g++) {
            unsigned h[8], q[16];
            fours v[16];
            int s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int u = 0; u < 8; u++) h[u] = p[(long long)(g * 8 + u) * rows], q[u] = p[(16ll + g * 8 + u) * rows], q[u + 8] = p[(32ll + g * 8 + u) * rows];
#pragma unroll
            for (int half = 0; half < 2; half++) {
#pragma unroll
                for (int i = 0; i < 16; i++) v[i] = ((const fours*)(y + b * 256 + half * 128 + i / 4 * 32 + g * 16))[i % 4];
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int u = 0; u < 8; u++) {
                        unsigned t = q[half * 8 + u] >> (2 * j) & 0x0303, k = h[u] >> (half * 4 + j) & 0x0101;
                        t |= k << 2;
                        s[half * 4 + j] += ((int)(t & 7) - 4) * v[j * 4 + u / 2][u % 2 * 2] + ((int)(t >> 8) - 4) * v[j * 4 + u / 2][u % 2 * 2 + 1];
                    }
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int n = 2 * j + g, i = n % 8;
                unsigned low = z[i / 2] >> (i % 2 * 8) >> (n < 8 ? 0 : 4) & 15, high = z[4 + n % 4 / 2] >> (n % 2 * 8) >> (2 * (n / 4)) & 3;
                total += ((int)(low | high << 4) - 32) * s[j];
            }
        }
        acc = __builtin_fmaf((float)total, half_float((unsigned short)z[6]) * unit[b], acc);
    }
    out[r] = acc;
}

// ----- Muchos tokens, por bloques ---------------------------------------------------------------
// Mismo orden de sumas que ``many``: ocho carriles por resultado y sus FMA en orden de columna. Un grupo de 256 hilos
// calcula 64 filas por 32 tokens. Trae cada tramo de 64 columnas a la memoria interna de la tarjeta una sola vez y lo
// reutiliza 2.048 veces, en lugar de volver a pedirlo a la memoria de vídeo. Va por fases separadas por barreras.
#define TILE 256
#define ROWS 64
#define TOKENS 32
#define SPAN 64
#ifdef __NVPTX__
#define SHARED __attribute__((address_space(3)))
#define FENCE __nvvm_bar_sync(0)
#else
#define SHARED
#endif
#define WIDE __attribute__((aligned(16)))
static SHARED float box_x[TOKENS * SPAN] WIDE;
static SHARED float box_w[2 * ROWS * SPAN] WIDE;  // el doble: al juntar carriles pasan por aquí 8.192 sumas

// Cada hilo lleva una fila de la matriz de su cabeza por todos los tokens: olvida, aprende y responde. La fila entera va en los
// registros del hilo: con ``D`` conocido al compilar, los bucles se deshacen y no vuelve a la memoria hasta el final.
// ``small``: olvido y peso de cada cabeza y token. Los mismos bits que linear3.
INLINE void drift_of(int id, const float* mix, const float* small, float* state, float* out, int hk, int hv, int n, const int D) {
    if (id >= hv * D) return;
    const int v = id / D, j = id % D, both = (2 * hk + hv) * D;
    const float unit = 1 / __builtin_sqrtf((float)D);
    four* home = (four*)(state + (long long)id * D);
    float r[128];
#pragma unroll
    for (int i = 0; i < D / 4; i++) {
        four o = home[i];
#pragma unroll
        for (int k = 0; k < 4; k++) r[4 * i + k] = o[k];
    }
    const float *q = mix + v % hk * D, *key = q + hk * D, *value = mix + (2 * hk + v) * D + j, *g = small + 2 * v;
    for (int t = 0; t < n; t++, q += both, key += both, value += both, g += 2 * hv) {
        const float fade = g[0], rate = g[1], now = *value;
        float a[16], s[8];
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = 0;
#pragma unroll
        for (int i = 0; i < D / 16; i++) {
            four c[4];
#pragma unroll
            for (int k = 0; k < 4; k++) c[k] = ((const four*)key)[4 * i + k];
#pragma unroll
            for (int k = 0; k < 16; k++) a[k] = __builtin_fmaf(r[16 * i + k], c[k / 4][k % 4], a[k]);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] = a[i] + a[8 + i];
        const float more = __builtin_fmaf(0.0f - fade, lanes8(s), now) * rate;
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = 0;
#pragma unroll
        for (int i = 0; i < D / 16; i++) {
            four c[4], p[4];
#pragma unroll
            for (int k = 0; k < 4; k++) c[k] = ((const four*)key)[4 * i + k], p[k] = ((const four*)q)[4 * i + k];
#pragma unroll
            for (int k = 0; k < 16; k++) {
                r[16 * i + k] = __builtin_fmaf(r[16 * i + k], fade, more * c[k / 4][k % 4]);
                a[k] = __builtin_fmaf(r[16 * i + k], p[k / 4][k % 4], a[k]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] = a[i] + a[8 + i];
        out[(long long)t * hv * D + id] = lanes8(s) * unit;
    }
#pragma unroll
    for (int i = 0; i < D / 4; i++) {
        four o = {r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]};
        home[i] = o;
    }
}
INLINE void drift(int id, const float* mix, const float* small, float* state, float* out, int hk, int hv, int d, int n) {
    if (d == 128) drift_of(id, mix, small, state, out, hk, hv, n, 128);
    else if (d == 64) drift_of(id, mix, small, state, out, hk, hv, n, 64);
}

// Filas sueltas de ``x``: los tokens que atiende un experto.
INLINE void pick(int id, const float* x, const int* rows, float* out, int n, int cols) {
    if (id >= n * (cols / 4)) return;
    ((four*)out)[id] = ((const four*)(x + (long long)rows[id / (cols / 4)] * cols))[id % (cols / 4)];
}

typedef struct { float a[64]; } Sums;
// Ocho números seguidos de la memoria interna en dos peticiones de cuatro: es lo que más frena estos cálculos.
INLINE void eight(const SHARED float* from, float* to) {
    four a = *(const SHARED four*)from, b = *(const SHARED four*)(from + 4);
#pragma unroll
    for (int i = 0; i < 4; i++) to[i] = a[i], to[4 + i] = b[i];
}
// PACKED más el tipo de GGUF, y 32 más si está girada.
enum { MXFP4, BF16, Q4, TURNED, TALL, HALF, PACKED = 64 };  // TURNED y TALL: Q4 y BF16 con la matriz girada, como la deja kibo_flip

// La memoria interna atiende a la vez a 32 hilos vecinos solo si piden 32 posiciones distintas de una misma fila de
// 128 bytes. Por eso los hilos vecinos comparten carril y se reparten las filas y los tokens, y no al revés.
// Cada hilo trae ocho valores de la entrada de un token y 16 pesos de una fila.
INLINE void tile_load(int id, int kind, const float* x, const void* weights, const u8* scales, int rows, int cols, int n,
                      int row, int token, int c0) {
    int t = token + id % TOKENS, c = c0 + id / TOKENS * 8, at = id / TOKENS * 8 * TOKENS + id % TOKENS;  // por columnas: así se leen seguidos ocho tokens
    int there = t < n && c < cols;
    const four* from = (const four*)(x + (there ? (long long)t * cols + c : 0));
    four v0 = from[0], v1 = from[1];
    int r = row + id % ROWS, part = id / ROWS, d = c0 + part * 16, to = part * 16 * ROWS + id % ROWS;
    float w[16];
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = 0;
    if (r < rows && d < cols) {
        if (kind == MXFP4) {
            long long g = (long long)r * (cols / 32) + d / 32;
            u64 word = ((const u64*)weights)[2 * g + part % 2];
            float h = half_scale(scales[g]);
#pragma unroll
            for (int i = 0; i < 16; i++) w[i] = twice(word, i) * h;
        } else if (kind >= PACKED) {  // GGUF de formatos K: los mismos pesos que any_line en swarm.cpp
            const int code = kind & 31, units = code == 14 ? 105 : code == 13 ? 88 : code == 8 ? 136 : 72, in = d % 256, spot = in % 32 / 2;
            const long long next = kind & 32 ? rows : 1;
            const unsigned short* p = (const unsigned short*)weights + (kind & 32 ? (long long)(d / 256 * units) * rows + r : ((long long)r * (cols / 256) + d / 256) * units);
            unsigned z[8], more[8];
            if (code == 8) {
                const int at = in / 32 * 17;
                const float f = half_float(p[at * next]);
#pragma unroll
                for (int i = 0; i < 8; i++) z[i] = p[(at + 1 + spot + i) * next];
#pragma unroll
                for (int i = 0; i < 16; i++) w[i] = (float)(int)(signed char)(z[i / 2] >> i % 2 * 8 & 255) * f;
            } else if (code == 14) {
                const int half = in / 128, k = in % 128 / 32, sc = (int)(p[(96 + in / 32) * next] >> in % 32 / 16 * 8 & 255);
                const float f = half_float(p[104 * next]) * (float)(signed char)sc;
#pragma unroll
                for (int i = 0; i < 8; i++) z[i] = (unsigned)p[(32 * half + k % 2 * 16 + spot + i) * next] >> k / 2 * 4, more[i] = (unsigned)p[(64 + 16 * half + spot + i) * next] >> 2 * k;
#pragma unroll
                for (int i = 0; i < 16; i++) w[i] = (float)((int)((z[i / 2] >> i % 2 * 8 & 15) | (more[i / 2] >> i % 2 * 8 & 3) << 4) - 32) * f;
            } else {
                const int part32 = in / 32, i64 = part32 / 2, j = part32 % 2, five = code == 13;
                const unsigned s0 = p[2 * next] | (unsigned)p[3 * next] << 16, s1 = p[4 * next] | (unsigned)p[5 * next] << 16, s2 = p[6 * next] | (unsigned)p[7 * next] << 16;
                const unsigned big = part32 < 4 ? s0 & 0x3f3f3f3f : (s2 & 0x0f0f0f0f) | (s0 >> 6 & 0x03030303) << 4;
                const unsigned less = part32 < 4 ? s1 & 0x3f3f3f3f : (s2 >> 4 & 0x0f0f0f0f) | (s1 >> 6 & 0x03030303) << 4;
                const float f = half_float(p[0]) * (float)(big >> part32 % 4 * 8 & 255), m = half_float(p[next]) * (float)(less >> part32 % 4 * 8 & 255);
#pragma unroll
                for (int i = 0; i < 8; i++) z[i] = (unsigned)p[((five ? 24 : 8) + 16 * i64 + spot + i) * next] >> 4 * j, more[i] = five ? (unsigned)p[(8 + spot + i) * next] >> (2 * i64 + j) : 0;
#pragma unroll
                for (int i = 0; i < 16; i++) w[i] = (float)(int)((z[i / 2] >> i % 2 * 8 & 15) | (more[i / 2] >> i % 2 * 8 & 1) << 4) * f - m;
            }
        } else if (kind == TALL) {
            const unsigned short* p = (const unsigned short*)weights + (long long)d * rows + r;
#pragma unroll
            for (int i = 0; i < 16; i++) w[i] = d + i / 8 * 8 < cols ? bf16(p[(long long)i * rows]) : 0.0f;
        } else if (kind == HALF) {
            const unsigned short* p = (const unsigned short*)weights + (long long)r * cols + d;
#pragma unroll
            for (int i = 0; i < 16; i++) w[i] = d + i / 8 * 8 < cols ? half_float(p[i]) : 0.0f;
        } else if (kind == BF16) {
            const u64* p = (const u64*)((const unsigned short*)weights + (long long)r * cols + d);
            u64 lo = p[0], hi = p[1];
            u64 lo2 = d + 8 < cols ? p[2] : 0, hi2 = d + 8 < cols ? p[3] : 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                w[i] = bf16((unsigned short)(lo >> 16 * i)), w[4 + i] = bf16((unsigned short)(hi >> 16 * i));
                w[8 + i] = bf16((unsigned short)(lo2 >> 16 * i)), w[12 + i] = bf16((unsigned short)(hi2 >> 16 * i));
            }
        } else {
            long long next = kind == Q4 ? 1 : rows;
            const unsigned short* p = (const unsigned short*)weights + (kind == Q4 ? ((long long)r * (cols / 32) + d / 32) * 9 : d / 32 * 9ll * rows + r);
            float h = half_float(p[0]);
            unsigned short z[8];
#pragma unroll
            for (int i = 0; i < 8; i++) z[i] = p[(1 + i) * next];
#pragma unroll
            for (int i = 0; i < 16; i++) w[i] = (float)((int)(z[i / 2] >> (i % 2 * 8 + part % 2 * 4) & 15) - 8) * h;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) box_x[at + i * TOKENS] = there ? v0[i] : 0.0f, box_x[at + (4 + i) * TOKENS] = there ? v1[i] : 0.0f;
#pragma unroll
    for (int i = 0; i < 16; i++) box_w[to + i * ROWS] = w[i];
}

// Un carril, ocho filas y ocho tokens por hilo.
INLINE void tile_work(int id, Sums* s) {
    int lane = id / 32, r = id / 4 % 8 * 8, t = id % 4 * 8;
#pragma unroll
    for (int step = 0; step < SPAN / 8; step++) {
        int c = step * 8 + lane;
        float in[8], w[8];
        eight(box_x + c * TOKENS + t, in);
        eight(box_w + c * ROWS + r, w);
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int k = 0; k < 8; k++) s->a[i * 8 + k] = __builtin_fmaf(in[i], w[k], s->a[i * 8 + k]);
    }
}

// Junta los carriles de dos en dos, en el orden de ``sum8``. ``level``: 1, 2 y 4. ``half``: mitad de las 64 sumas.
INLINE void tile_give(int id, const Sums* s, int level, int half) {
    int lane = id / 32, at = lane / (2 * level) * 32 + id % 32;
    if (lane % (2 * level) != level) return;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        int p = i * 128 + at;
        box_w[p] = s->a[half * 32 + i];
    }
}
INLINE void tile_take(int id, Sums* s, int level, int half) {
    int lane = id / 32, at = lane / (2 * level) * 32 + id % 32;
    if (lane % (2 * level)) return;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        int p = i * 128 + at;
        s->a[half * 32 + i] += box_w[p];
    }
}
INLINE void tile_out(int id, const Sums* s, const float* bias, float* y, int rows, int n, int row, int token) {
    if (id >= 32) return;
    int r = row + id / 4 % 8 * 8, t = token + id % 4 * 8;
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int k = 0; k < 8; k++)
            if (t + i < n && r + k < rows) y[(long long)(t + i) * rows + r + k] = s->a[i * 8 + k] + (bias ? bias[r + k] : 0.0f);
}

// ----- Atención de un texto largo ----------------------------------------------------------------
// Lo mismo que ``attend`` en swarm.cpp: preguntas de un grupo contra sus claves. ``window``: cuántas ve cada una, o 0 si todas.
// ``each``: cabezas por grupo. La pregunta ``i`` es del token ``first + i / each`` de la entrada, que empieza en ``start``.
// ``wide``: distancia entre filas de ``scores``, múltiplo de 8.

// Primera clave que ve quien llega hasta ``to``.
INLINE int since(int to, int window) { return window && to > window ? to - window : 0; }

// Un hilo: cuatro preguntas por cuatro claves, con cuatro de sus ocho carriles.
INLINE void match_load(int id, const float* q, const float* keys, int queries, int seen, int d, int q0, int k0, int c0) {
    int a = q0 + id % 32, c = c0 + id / 32 * 8, b = k0 + id % 64, e = c0 + id / 64 * 16;
    int near = a < queries && c < d, far = b < seen && e < d;
    const four* p = (const four*)(q + (near ? (long long)a * d + c : 0));
    const four* k = (const four*)(keys + (far ? (long long)b * d + e : 0));
    four v0 = p[0], v1 = p[1], w0 = k[0], w1 = k[1], none = {0, 0, 0, 0};
    four w2 = far && e + 8 < d ? k[2] : none, w3 = far && e + 8 < d ? k[3] : none;
    int at = id / 32 * 8 * 32 + id % 32, to = id / 64 * 16 * 64 + id % 64;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        box_x[at + i * 32] = near ? v0[i] : 0.0f, box_x[at + (4 + i) * 32] = near ? v1[i] : 0.0f;
        box_w[to + i * 64] = far ? w0[i] : 0.0f, box_w[to + (4 + i) * 64] = far ? w1[i] : 0.0f;
        box_w[to + (8 + i) * 64] = w2[i], box_w[to + (12 + i) * 64] = w3[i];
    }
}
// Las sumas se guardan por pregunta, clave y carril.
INLINE void match_work(int id, Sums* s) {
    int half = id % 2 * 4, q = id / 2 % 8 * 4, k = id / 16 * 4;
#pragma unroll
    for (int step = 0; step < SPAN / 8; step++)
#pragma unroll
        for (int l = 0; l < 4; l++) {
            int c = step * 8 + half + l;
            four a = *(const SHARED four*)(box_x + c * 32 + q), b = *(const SHARED four*)(box_w + c * 64 + k);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) s->a[(i * 4 + j) * 4 + l] = __builtin_fmaf(a[i], b[j], s->a[(i * 4 + j) * 4 + l]);
        }
}
// Los carriles 4 a 7 pasan al hilo que tiene los otros cuatro.
INLINE void match_give(int id, const Sums* s) {
    if (id % 2 == 0) return;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        four v = {s->a[i * 4], s->a[i * 4 + 1], s->a[i * 4 + 2], s->a[i * 4 + 3]};
        *(SHARED four*)(box_w + (i * 128 + id / 2) * 4) = v;
    }
}
INLINE void match_out(int id, const Sums* s, float* scores, int queries, int seen, int wide, int each, int start, int first, int n, int window, int q0, int k0) {
    if (id % 2) return;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int a = q0 + id / 2 % 8 * 4 + i;
        // La CPU reparte de 16 en 16 tokens y suma en otro orden las claves sueltas del final de cada reparto.
        int last = ((first + a / each) / 16 + 1) * 16, top = start + (last < n ? last : n);
        int low = since(start + last - 15, window), even = low + (top - low) / 8 * 8;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int b = k0 + id / 16 * 4 + j;
            if (a >= queries || b >= seen) continue;
            const float* v = s->a + (i * 4 + j) * 4;
            four w = *(const SHARED four*)(box_w + ((i * 4 + j) * 128 + id / 2) * 4);
            scores[(long long)a * wide + b] = b < even ? ((v[0] + v[1]) + (v[2] + v[3])) + ((w[0] + w[1]) + (w[2] + w[3]))
                                                              : ((v[0] + w[0]) + (v[2] + w[2])) + ((v[1] + w[1]) + (v[3] + w[3]));
        }
    }
}

// Un hilo por pregunta y carril: máximo, exponencial y suma.
INLINE void weigh_peak(int id, const float* scores, int queries, int wide, int each, int start, int first, int window, float scale, int q0) {
    int q = q0 + id / 8, to = start + first + q / each + 1, from = since(to, window);
    float best = -1e38f;
    if (q < queries)
        for (int t = from + id % 8; t < to; t += 8) {
            float s = scores[(long long)q * wide + t] * scale;
            if (s > best) best = s;
        }
    box_x[id] = best;
}
INLINE void weigh_sum(int id, float* scores, const float* sinks, int queries, int wide, int each, int start, int first, int window, float scale, int q0) {
    int q = q0 + id / 8, lane = id % 8, to = start + first + q / each + 1, from = since(to, window), end = from + (to - from) / 8 * 8;
    if (q >= queries) return;
    float sink = sinks[q % each], top = sink, sum = 0, rest = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float v = box_x[id / 8 * 8 + i];
        if (v > top) top = v;
    }
    float* row = scores + (long long)q * wide;
    for (int t = from + lane; t < end; t += 8) {
        float v = exponential(row[t] * scale - top);
        row[t] = v;
        sum += v;
    }
    if (end + lane < to) row[end + lane] = rest = exponential(row[end + lane] * scale - top);
    else if (end + lane == to) rest = exponential(sink - top);
    box_w[id] = sum, box_w[TILE + id] = rest;
}
INLINE void weigh_out(int id, float* inverse, int queries, int each, int start, int first, int window, int q0) {
    int q = q0 + id / 8, to = start + first + q / each + 1;
    if (id % 8 || q >= queries) return;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = box_w[id + i];
    float total = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
    for (int i = 0; i <= (to - since(to, window)) % 8; i++) total += box_w[TILE + id + i];
    inverse[q] = 1.0f / total;
}

// Mezcla de los valores. Un hilo: cuatro preguntas por ocho números. El grupo, 128 preguntas por 64 números.
#define ASKS 128
#define STEP 32
typedef struct { float a[32]; } Mix;
INLINE void mingle_load(int id, const float* scores, const float* inverse, const float* values, int queries, int seen, int wide, int d, int q0, int d0, int t0) {
    int t = t0 + id / 8, c = d0 + id % 8 * 8, q = q0 + id % ASKS, u = t0 + id / ASKS * 16;
    int near = t < seen && c < d;
    const four* p = (const four*)(values + (near ? (long long)t * d + c : 0));
    four v0 = p[0], v1 = p[1];
    float part = q < queries ? inverse[q] : 0.0f;
    int at = id / ASKS * 16 * ASKS + id % ASKS;
    four none = {0, 0, 0, 0};
    *(SHARED four*)(box_x + id * 8) = near ? v0 : none, *(SHARED four*)(box_x + id * 8 + 4) = near ? v1 : none;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        four w0 = {0, 0, 0, 0}, w1 = w0;
        if (q < queries && u + 8 * b < wide) {
            const four* w = (const four*)(scores + (long long)q * wide + u + 8 * b);
            w0 = w[0], w1 = w[1];
        }
#pragma unroll
        for (int i = 0; i < 4; i++) box_w[at + (8 * b + i) * ASKS] = w0[i] * part, box_w[at + (8 * b + 4 + i) * ASKS] = w1[i] * part;
    }
}
INLINE void mingle_part(int id, Mix* m, const int* from, const int* to) {
#pragma unroll
    for (int t = 0; t < STEP; t++) {
        float v[8];
        eight(box_x + t * 64 + id % 8 * 8, v);
        four w = *(const SHARED four*)(box_w + t * ASKS + id / 8 * 4);
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float next = __builtin_fmaf(w[k], v[i], m->a[k * 8 + i]);
                m->a[k * 8 + i] = !to || (t >= from[k] && t < to[k]) ? next : m->a[k * 8 + i];
            }
    }
}
INLINE void mingle_work(int id, Mix* m, int each, int start, int first, int window, int q0, int t0) {
    int to[4], from[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int end = start + first + (q0 + id / 8 * 4 + k) / each + 1;
        to[k] = end - t0, from[k] = since(end, window) - t0;
    }
    if (to[0] >= STEP && from[3] <= 0) mingle_part(id, m, 0, 0);  // casi siempre: todas las preguntas ven el tramo entero
    else if (to[3] > 0 && from[0] < STEP) mingle_part(id, m, from, to);
}
INLINE void mingle_out(int id, const Mix* m, float* out, int queries, int d, int q0, int d0) {
    int q = q0 + id / 8 * 4, c = d0 + id % 8 * 8;
    if (c >= d) return;
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (q + k < queries) out[(long long)(q + k) * d + c + i] = m->a[k * 8 + i];
}

// ----- La vista de Gemma: una imagen entera sin salir de la tarjeta -----

// Un hilo por trozo, cabeza y clase (pregunta, clave o valor). Normaliza, gira las dos primeras y ordena por cabezas.
// ``turn``: cosenos y luego senos, [total][2][d / 4]. La primera mitad de cada cabeza gira por su columna y la otra por su fila.
INLINE void split(int id, const float* raw, const float* norms, const float* turn, float* out, int n, int first, int total, int heads, int d, float eps) {
    int kind = id % 3, h = id / 3 % heads, t = id / 3 / heads, few = d / 4;
    if (t >= n) return;
    const float *x = raw + ((long long)t * 3 + kind) * heads * d + h * d, *w = norms + kind * d;
    float* y = out + ((long long)kind * heads + h) * total * d + (long long)(first + t) * d;
    float s = 0;
    for (int j = 0; j < d; j++) s = __builtin_fmaf(x[j], x[j], s);
    float f = 1.0f / __builtin_sqrtf(s / d + eps);
    if (kind == 2) {
        for (int j = 0; j < d; j++) y[j] = x[j] * f;
        return;
    }
    for (int j = 0; j < d; j++) {
        int side = j / (2 * few), at = j % few, late = j / few % 2, pair = late ? j - few : j + few;
        const float* c = turn + ((long long)(first + t) * 2 + side) * few + at;
        float a = x[j] * f * w[j], b = x[pair] * f * w[pair], sine = c[(long long)total * 2 * few];
        y[j] = late ? a * c[0] + b * sine : a * c[0] - b * sine;
    }
}
// ----- La vista de Qwen3.5 y 3.6: normas con media, sesgos y giros de la cabeza entera -----

// y = x con media cero y varianza uno, por ``w`` y más ``b``. Un hilo por trozo.
INLINE void poise(int t, const float* x, const float* w, float* y, int n, int wide, float eps) {
    if (t >= n) return;
    const four *p = (const four*)(x + (long long)t * wide), *g = (const four*)w, *b = (const four*)(w + wide);
    four sum = {0, 0, 0, 0}, *to = (four*)(y + (long long)t * wide);
    for (int j = 0; j < wide / 4; j++) sum += p[j];
    const float mean = (sum[0] + sum[1] + sum[2] + sum[3]) / wide;
    four m = {mean, mean, mean, mean}, all = {0, 0, 0, 0};
    for (int j = 0; j < wide / 4; j++) {
        four v = p[j] - m;
        all += v * v;
    }
    const float f = 1.0f / __builtin_sqrtf((all[0] + all[1] + all[2] + all[3]) / wide + eps);
    for (int j = 0; j < wide / 4; j++) to[j] = (p[j] - m) * f * g[j] + b[j];
}

// Un hilo por trozo, cabeza y clase. ``turn``: cosenos y luego senos, [total][d / 2]: valen para las dos mitades de la cabeza.
INLINE void allot(int id, const float* raw, const float* bias, const float* turn, float* out, int n, int first, int total, int heads, int d) {
    int kind = id % 3, h = id / 3 % heads, t = id / 3 / heads, half = d / 2, at = (kind * heads + h) * d;
    if (t >= n) return;
    const float *x = raw + (long long)t * 3 * heads * d + at, *w = bias + at, *c = turn + (long long)(first + t) * half, *s = c + (long long)total * half;
    float* y = out + ((long long)kind * heads + h) * total * d + (long long)(first + t) * d;
    for (int j = 0; j < half; j++) {
        float a = x[j] + w[j], b = x[half + j] + w[half + j];
        y[j] = kind == 2 ? a : a * c[j] - b * s[j], y[half + j] = kind == 2 ? b : b * c[j] + a * s[j];
    }
}

// GELU sin compuerta, sobre el propio ``x`` y después del sesgo.
INLINE void bulge(int id, float* x, const float* bias, int count, int inner) {
    if (id >= count) return;
    float g = x[id] + bias[id % inner];
    float z = (g * 1.5957691216f) * __builtin_fmaf(g * g, 0.044715f, 1.0f);
    x[id] = g * (1.0f / (1.0f + exponential(0.0f - (z > 87.0f ? 87.0f : z < -87.0f ? -87.0f : z))));
}

INLINE void hoard(int id, float* x, const float* add, const float* bias, int count, int wide) {
    if (id < count) x[id] += add[id] + bias[id % wide];
}

// y = x normalizada por ``w``, más ``add`` si la hay. Un hilo por trozo. ``wide``: múltiplo de 4.
INLINE void settle(int t, const float* x, const float* w, const float* add, float* y, int n, int wide, float eps) {
    if (t >= n) return;
    const four *p = (const four*)(x + (long long)t * wide), *g = (const four*)w, *more = (const four*)(add + (add ? (long long)t * wide : 0));
    four sum = {0, 0, 0, 0}, *to = (four*)(y + (long long)t * wide);
    for (int j = 0; j < wide / 4; j++) {
        four v = p[j];
        sum += v * v;
    }
    float f = 1.0f / __builtin_sqrtf((sum[0] + sum[1] + sum[2] + sum[3]) / wide + eps);
    for (int j = 0; j < wide / 4; j++) {
        four v = p[j] * f * g[j];
        if (add) v += more[j];
        to[j] = v;
    }
}
// De [cabezas][n][d] a [n][cabezas * d]. Un hilo por trozo y cabeza.
INLINE void join(int id, const float* x, float* y, int n, int heads, int d) {
    int h = id % heads, t = id / heads;
    if (t >= n) return;
    for (int j = 0; j < d; j++) y[((long long)t * heads + h) * d + j] = x[((long long)h * n + t) * d + j];
}

#ifdef __NVPTX__
// Trabajo de relleno: no calcula nada útil. Mantiene despierta la tarjeta mientras el modelo espera al disco.
INLINE void tile(int kind, const float* x, const void* weights, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    int id = __nvvm_read_ptx_sreg_tid_x(), block = __nvvm_read_ptx_sreg_ctaid_x(), across = (rows + ROWS - 1) / ROWS;
    int row = block % across * ROWS, token = block / across * TOKENS;
    Sums s;
#pragma unroll
    for (int i = 0; i < 64; i++) s.a[i] = 0;
    for (int c = 0; c < cols; c += SPAN) {
        tile_load(id, kind, x, weights, scales, rows, cols, n, row, token, c);
        FENCE;
        tile_work(id, &s);
        FENCE;
    }
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
        for (int level = 1; level < 8; level *= 2) {
            tile_give(id, &s, level, half);
            FENCE;
            tile_take(id, &s, level, half);
            FENCE;
        }
    tile_out(id, &s, bias, y, rows, n, row, token);
}
KERNEL void kibo_tile0(const float* x, const void* w, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    tile(MXFP4, x, w, scales, bias, y, rows, cols, n);
}
KERNEL void kibo_tile1(const float* x, const void* w, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    tile(BF16, x, w, scales, bias, y, rows, cols, n);
}
KERNEL void kibo_tile2(const float* x, const void* w, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    tile(Q4, x, w, scales, bias, y, rows, cols, n);
}
KERNEL void kibo_tile3(const float* x, const void* w, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    tile(TURNED, x, w, scales, bias, y, rows, cols, n);
}
KERNEL void kibo_tile4(const float* x, const void* w, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    tile(TALL, x, w, scales, bias, y, rows, cols, n);
}
KERNEL void kibo_tile5(const float* x, const void* w, const u8* scales, const float* bias, float* y, int rows, int cols, int n) {
    tile(HALF, x, w, scales, bias, y, rows, cols, n);
}
KERNEL void kibo_poise(const float* x, const float* w, float* y, int n, int wide, float eps) { poise(ROW, x, w, y, n, wide, eps); }
KERNEL void kibo_allot(const float* raw, const float* bias, const float* turn, float* out, int n, int first, int total, int heads, int d) {
    allot(ROW, raw, bias, turn, out, n, first, total, heads, d);
}
KERNEL void kibo_bulge(float* x, const float* bias, int count, int inner) { bulge(ROW, x, bias, count, inner); }
KERNEL void kibo_hoard(float* x, const float* add, const float* bias, int count, int wide) { hoard(ROW, x, add, bias, count, wide); }
KERNEL void kibo_tilek(const float* x, const void* w, float* y, int rows, int cols, int n, int kind) { tile(kind, x, w, 0, 0, y, rows, cols, n); }
KERNEL void kibo_split(const float* raw, const float* norms, const float* turn, float* out, int n, int first, int total, int heads, int d, float eps) {
    split(ROW, raw, norms, turn, out, n, first, total, heads, d, eps);
}
KERNEL void kibo_settle(const float* x, const float* w, const float* add, float* y, int n, int wide, float eps) { settle(ROW, x, w, add, y, n, wide, eps); }
KERNEL void kibo_join(const float* x, float* y, int n, int heads, int d) { join(ROW, x, y, n, heads, d); }
KERNEL void kibo_silu2(const float* wide, float* mid, int count, int inner) { silu2(ROW, wide, mid, count, inner); }
KERNEL void kibo_match(const float* q, const float* keys, float* scores, int queries, int seen, int wide, int d, int each, int start, int first, int n, int window) {
    int id = __nvvm_read_ptx_sreg_tid_x(), block = __nvvm_read_ptx_sreg_ctaid_x(), across = (seen + 63) / 64;
    int k0 = block % across * 64, q0 = block / across * 32;
    Sums s;
#pragma unroll
    for (int i = 0; i < 64; i++) s.a[i] = 0;
    for (int c = 0; c < d; c += SPAN) {
        match_load(id, q, keys, queries, seen, d, q0, k0, c);
        FENCE;
        match_work(id, &s);
        FENCE;
    }
    match_give(id, &s);
    FENCE;
    match_out(id, &s, scores, queries, seen, wide, each, start, first, n, window, q0, k0);
}
KERNEL void kibo_weigh(float* scores, const float* sinks, float* inverse, int queries, int wide, int each, int start, int first, int window, float scale) {
    int id = __nvvm_read_ptx_sreg_tid_x(), q0 = __nvvm_read_ptx_sreg_ctaid_x() * 32;
    weigh_peak(id, scores, queries, wide, each, start, first, window, scale, q0);
    FENCE;
    weigh_sum(id, scores, sinks, queries, wide, each, start, first, window, scale, q0);
    FENCE;
    weigh_out(id, inverse, queries, each, start, first, window, q0);
}
KERNEL void kibo_mingle(const float* scores, const float* inverse, const float* values, float* out, int queries, int seen, int wide, int d, int each, int start, int first, int window) {
    int id = __nvvm_read_ptx_sreg_tid_x(), block = __nvvm_read_ptx_sreg_ctaid_x(), across = (d + 63) / 64;
    int d0 = block % across * 64, q0 = block / across * ASKS;
    Mix m;
#pragma unroll
    for (int i = 0; i < 32; i++) m.a[i] = 0;
    for (int t = 0; t < seen; t += STEP) {
        mingle_load(id, scores, inverse, values, queries, seen, wide, d, q0, d0, t);
        FENCE;
        mingle_work(id, &m, each, start, first, window, q0, t);
        FENCE;
    }
    mingle_out(id, &m, out, queries, d, q0, d0);
}
KERNEL void kibo_vigil(float* y, int rows, int steps) {
    int r = ROW;
    if (r >= rows) return;
    float a = (float)r;
    for (int i = 0; i < steps; i++) {
#pragma unroll
        for (int k = 0; k < 16; k++) a = __builtin_fmaf(a, 1.0001f, 0.5f);
    }
    y[r] = a;
}
KERNEL void kibo_tall(const float* x, const unsigned short* w, float* y, int rows, int cols) { tall(ROW, x, w, y, rows, cols); }
KERNEL void kibo_shrink(const float* x, short* v, float* unit, int groups) { shrink(ROW, x, v, unit, groups); }
KERNEL void kibo_crowd(const short* x, const float* unit, float* y, int rows, int groups, int count, int skip, int apart, u64 e0, u64 e1,
                       u64 e2, u64 e3, u64 e4, u64 e5, u64 e6, u64 e7) {
    crowd(ROW, x, unit, y, rows, groups, count, skip, apart, e0, e1, e2, e3, e4, e5, e6, e7);
}
KERNEL void kibo_narrow(const float* wide, short* v, float* unit, int inner, int count) { narrow(ROW, wide, v, unit, inner, count); }
KERNEL void kibo_crowdk(const short* x, const float* unit, const float* sum, float* y, int rows, int blocks, int count, int skip, int apart, int kind, u64 e0,
                        u64 e1, u64 e2, u64 e3, u64 e4, u64 e5, u64 e6, u64 e7) {
    crowd_k(ROW, x, unit, sum, y, rows, blocks, count, skip, apart, kind, e0, e1, e2, e3, e4, e5, e6, e7);
}
KERNEL void kibo_narrowk(const float* wide, short* v, float* unit, float* sum, int inner, int count) { narrow_k(ROW, wide, v, unit, sum, inner, count); }
KERNEL void kibo_slender(const float* x, short* v, float* unit, float* sum, int groups) { slender(ROW, x, v, unit, sum, groups); }
KERNEL void kibo_stir(const float* raw, const float* w, const float* past, float* out, int both, int n) { stir(ROW, raw, w, past, out, both, n); }
KERNEL void kibo_recall(const float* raw, float* past, int both, int n) { recall(ROW, raw, past, both, n); }
KERNEL void kibo_level(float* mix, int count, int d, int both, int n, float eps) { level(ROW, mix, count, d, both, n, eps); }
KERNEL void kibo_drift(const float* mix, const float* small, float* state, float* out, int hk, int hv, int d, int n) { drift(ROW, mix, small, state, out, hk, hv, d, n); }
KERNEL void kibo_pick(const float* x, const int* rows, float* out, int n, int cols) { pick(ROW, x, rows, out, n, cols); }
KERNEL void kibo_seal(const float* x, const float* norm, const float* gate, float* out, int hk, int hv, int d, int grouped, int n, float eps) {
    seal(ROW, x, norm, gate, out, hk, hv, d, grouped, n, eps);
}
KERNEL void kibo_row(const float* x, const u64* blocks, const u8* scales, const float* bias, float* y, int rows, int groups) {
    int r = ROW;
    if (r < rows) y[r] = one_row(x, blocks, scales, bias, r, groups);
}
KERNEL void kibo_gate(const float* wide, float* mid, int count) { gate(ROW, wide, mid, count); }
KERNEL void kibo_row4(const float* x, const unsigned short* w, float* y, int rows, int groups) {
    int r = ROW;
    if (r < rows) y[r] = row_q4(x, w, r, groups);
}
KERNEL void kibo_gelu(const float* wide, float* mid, int count, int inner) { gelu(ROW, wide, mid, count, inner); }
KERNEL void kibo_flip(const unsigned short* from, unsigned short* to, int first, int count, int rows, int units) {
    flip(ROW, from, to, first, count, rows, units);
}
KERNEL void kibo_flat4(const float* x, const unsigned short* w, float* y, int rows, int groups) { flat4(ROW, x, w, y, rows, groups); }
KERNEL void kibo_flat6(const float* x, const unsigned short* w, float* y, int rows, int groups) { flat6(ROW, x, w, y, rows, groups); }
KERNEL void kibo_heads(const float* raw, const float* norms, const float* turn, float* query, float* keys, float* values, float* copy,
                       int count, int groups, int d, int ring, int at, int same, float eps) {
    heads(ROW, raw, norms, turn, query, keys, values, copy, count, groups, d, ring, at, same, eps);
}
KERNEL void kibo_keep(const float* from, float* keys, float* values, int groups, int d, int ring, int start, int n) {
    keep_kv(ROW, from, keys, values, groups, d, ring, start, n);
}
KERNEL void kibo_score(const float* query, const float* keys, float* out, int count, int groups, int d, int ring, int seen) {
    score(ROW, query, keys, out, count, groups, d, ring, seen);
}
KERNEL void kibo_peak(const float* from, float* to, int count, int seen) { peak(ROW, from, to, count, seen); }
KERNEL void kibo_soft(float* scores, const float* top, int count, int seen) { soft(ROW, scores, top, count, seen); }
KERNEL void kibo_blend(const float* share, const float* values, float* out, int count, int groups, int d, int ring, int seen) {
    blend(ROW, share, values, out, count, groups, d, ring, seen);
}
KERNEL void kibo_turn3(const u8* from, unsigned* to, int first, int count, int rows, int bytes) { turn3(ROW, from, to, first, count, rows, bytes); }
KERNEL void kibo_walk1(const float* x, const float* w, const float* signs, float* out, float* part, int cols, int weighed, int before) {
    walk1(ROW, x, w, signs, out, part, cols, weighed, before);
}
KERNEL void kibo_walk2(const float* in, const float* part, const float* signs, float* out, float* factor, int cols, int weighed, int before, float eps) {
    walk2(ROW, in, part, signs, out, factor, cols, weighed, before, eps);
}
KERNEL void kibo_bytes3(const float* x, int* y, float* unit, int* sum, int spans) { bytes3(ROW, x, y, unit, sum, spans); }
KERNEL void kibo_trit4(const int* y, const float* unit, const int* sum, const unsigned* w, float* out, int rows, int spans, int each) {
    trit4(ROW, y, unit, sum, w, out, rows, spans, each);
}
KERNEL void kibo_fold3(const float* in, float* out, int rows, int parts) { fold3(ROW, in, out, rows, parts); }
KERNEL void kibo_add3(float* x, const float* y, int count) { add3(ROW, x, y, count); }
KERNEL void kibo_slim3(const float* x, const float* w, const float* m, float* out, int rows, int cols) { slim3(ROW, x, w, m, out, rows, cols); }
KERNEL void kibo_conv3(const float* raw, const float* w, float* past, float* out, int both, int pos) { conv3(ROW, raw, w, past, out, both, pos); }
KERNEL void kibo_delta3(const float* mix, const float* gates, const float* factor, const float* bias, float* state, float* out, int hk, int hv, int d, int parts,
                        float eps) {
    delta3(ROW, mix, gates, factor, bias, state, out, hk, hv, d, parts, eps);
}
KERNEL void kibo_close3(const float* x, const float* norm, const float* gate, float* out, int hk, int hv, int d, int grouped, float eps) {
    close3(ROW, x, norm, gate, out, hk, hv, d, grouped, eps);
}
KERNEL void kibo_asks3(const float* raw, const float* norms, const float* turn, float* query, float* keys, float* values, int count, int groups, int d, int half,
                       int ring, int at, float eps) {
    asks3(ROW, raw, norms, turn, query, keys, values, count, groups, d, half, ring, at, eps);
}
KERNEL void kibo_leave3(const float* x, const float* raw, float* out, int count, int d) { leave3(ROW, x, raw, out, count, d); }
KERNEL void kibo_flat3(const int* y, const float* unit, const unsigned short* w, float* out, int rows, int spans) { flat3(ROW, y, unit, w, out, rows, spans); }
KERNEL void kibo_silu(const float* g, const float* up, float* mid, int count) { silu(ROW, g, up, mid, count); }
#else
// Los mismos núcleos en CPU, solo para las pruebas.
void kibo_rows(const float* x, const u64* blocks, const u8* scales, const float* bias, float* y, int rows, int groups) {
    for (int r = 0; r < rows; r++) y[r] = one_row(x, blocks, scales, bias, r, groups);
}
#endif
