// Productos FP32 sobre pesos en su formato original: MXFP4 (expertos) y BF16 (atención y salida).
// Los valores de 4 bits se multiplican sin crear una copia expandida del experto.
#ifdef __aarch64__  // Raspberry Pi, teléfonos y servidores ARM: SIMDe traduce cada operación a NEON, con los mismos bits
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#include <simde/x86/f16c.h>
#include <cstdlib>
#ifndef _MM_FROUND_NO_EXC
#define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
#endif
static inline void* _mm_malloc(size_t size, size_t align) {
    void* p = nullptr;
    return posix_memalign(&p, align, size) ? nullptr : p;
}
static inline void _mm_free(void* p) { free(p); }
#undef _mm_pause
#define _mm_pause() __asm__ __volatile__("yield")
#else
#include <immintrin.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

// 16 bytes -> 32 valores FP4 en FP32, con el doble de su valor. El nibble bajo va primero.
// 0, 1, 2, 3, 4, 6, 8 y 12 solo usan los dos bytes altos del FP32: dos tablas de bytes los montan sin convertir enteros.
static inline void unpack(const uint8_t* p, __m256* out) {
    const __m256i twice = _mm256_setr_epi8(0, 0, 1, 1, 4, 4, 5, 5, 8, 8, 9, 9, 12, 12, 13, 13,
                                           2, 2, 3, 3, 6, 6, 7, 7, 10, 10, 11, 11, 14, 14, 15, 15);
    const __m256i even = _mm256_set1_epi16(0x000f), odd = _mm256_set1_epi16(0x0f00), zero = _mm256_setzero_si256();
    const char m = (char)0x80, t = (char)0xc0;
    const __m256i high = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x41, 0x41, 0, (char)0xbf, t, t, t, t, (char)0xc1, (char)0xc1));
    const __m256i next = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, m, 0, 0x40, m, t, 0, 0x40, 0, m, 0, 0x40, m, t, 0, 0x40));
    __m256i d = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)p)), twice);
    __m256i n = _mm256_or_si256(_mm256_and_si256(d, even), _mm256_and_si256(_mm256_srli_epi16(d, 4), odd));
    __m256i a = _mm256_shuffle_epi8(next, n), b = _mm256_shuffle_epi8(high, n);
    __m256i lo = _mm256_unpacklo_epi8(a, b), hi = _mm256_unpackhi_epi8(a, b);
    out[0] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, lo));
    out[1] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, lo));
    out[2] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, hi));
    out[3] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, hi));
}

// Escala de cada grupo de 32 valores, con la mitad que compensa el doble de ``unpack``.
static const struct Scales {
    float half[256];
    Scales() { for (int i = 0; i < 256; i++) half[i] = std::ldexp(0.5f, i - 127); }
} SCALES;

API int kibo_swarm_version() { return 25; }

static inline __m256 sum8(const __m256* s) {
    __m256 a = _mm256_hadd_ps(_mm256_hadd_ps(s[0], s[1]), _mm256_hadd_ps(s[2], s[3]));
    __m256 b = _mm256_hadd_ps(_mm256_hadd_ps(s[4], s[5]), _mm256_hadd_ps(s[6], s[7]));
    return _mm256_add_ps(_mm256_permute2f128_ps(a, b, 0x20), _mm256_permute2f128_ps(a, b, 0x31));
}

// Cuatro filas ya expandidas por T tokens, sobre un tramo de columnas múltiplo de 8.
template <int T>
static inline void tile(const float* line, ptrdiff_t cols, const float* x, ptrdiff_t first, ptrdiff_t last, __m256* acc) {
    __m256 s[T * 4];
    for (int i = 0; i < T * 4; i++) s[i] = acc[i];
    for (ptrdiff_t c = first; c < last; c += 8)
        for (int t = 0; t < T; t++) {
            __m256 v = _mm256_loadu_ps(x + t * cols + c);
            for (int k = 0; k < 4; k++) s[t * 4 + k] = _mm256_fmadd_ps(v, _mm256_load_ps(line + k * cols + c), s[t * 4 + k]);
        }
    for (int i = 0; i < T * 4; i++) acc[i] = s[i];
}

// y[n, rows] = x[n, cols] @ W[rows, cols]^T + bias para muchos tokens. expand(r, destino) da una fila en FP32.
// Cada resultado usa siempre las mismas ocho sumas parciales: no depende del reparto en bloques.
template <class Expand>
static void many(const float* all, ptrdiff_t count, ptrdiff_t cols, ptrdiff_t rows, ptrdiff_t first, ptrdiff_t last,
                 const float* bias, float* result, Expand expand) {
    // Tandas de tokens que caben en la caché L2: se reutilizan para todas las filas sin volver a la RAM.
    const ptrdiff_t SPAN = 1024, BATCH = 48;
    float* line = (float*)_mm_malloc(4 * cols * sizeof(float), 32);
    __m256* acc = (__m256*)_mm_malloc((BATCH * 4 + 8) * sizeof(__m256), 32);
    for (ptrdiff_t from = 0; from < count; from += BATCH)
    for (ptrdiff_t r = first; r < last; r += 4) {
        const ptrdiff_t n = count - from < BATCH ? count - from : BATCH;
        const float* x = all + from * cols;
        float* y = result + from * rows;
        const ptrdiff_t have = last - r < 4 ? last - r : 4;
        for (ptrdiff_t k = 0; k < 4; k++) {
            if (k < have) expand(r + k, line + k * cols);
            else for (ptrdiff_t c = 0; c < cols; c++) line[k * cols + c] = 0;
        }
        for (ptrdiff_t i = 0; i < n * 4 + 8; i++) acc[i] = _mm256_setzero_ps();
        for (ptrdiff_t a = 0; a < cols; a += SPAN) {
            ptrdiff_t b = a + SPAN < cols ? a + SPAN : cols, i = 0;
            for (; i + 3 <= n; i += 3) tile<3>(line, cols, x + i * cols, a, b, acc + i * 4);
            for (; i < n; i++) tile<1>(line, cols, x + i * cols, a, b, acc + i * 4);
        }
        for (ptrdiff_t i = 0; i < n; i += 2) {
            alignas(32) float out[8];
            _mm256_store_ps(out, sum8(acc + i * 4));
            for (ptrdiff_t j = 0; j < 2 && i + j < n; j++)
                for (ptrdiff_t k = 0; k < have; k++) y[(i + j) * rows + r + k] = out[j * 4 + k] + (bias ? bias[r + k] : 0.0f);
        }
    }
    _mm_free(acc);
    _mm_free(line);
}

// y[n, rows] = x[n, groups*32] @ W[rows, groups*32]^T + bias
static void mxfp4(const float* x, ptrdiff_t n, const uint8_t* blocks, const uint8_t* scales, const float* bias,
                  ptrdiff_t rows, ptrdiff_t groups, float* y, ptrdiff_t first, ptrdiff_t last) {
    const float* half = SCALES.half;
    const ptrdiff_t cols = groups * 32;
    if (n == 1) {
        for (ptrdiff_t r = first; r < last; r++) {
            __m256 acc = _mm256_setzero_ps();
            const uint8_t* row = blocks + r * groups * 16;
            const uint8_t* sc = scales + r * groups;
            for (ptrdiff_t g = 0; g < groups; g++) {
                __m256 w[4];
                if (!(g & 3)) _mm_prefetch((const char*)row + g * 16 + 1024, _MM_HINT_T0);
                unpack(row + g * 16, w);
                const float* v = x + g * 32;
                __m256 s = _mm256_mul_ps(w[0], _mm256_loadu_ps(v));
                s = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(v + 8), s);
                s = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(v + 16), s);
                s = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(v + 24), s);
                acc = _mm256_fmadd_ps(s, _mm256_set1_ps(half[sc[g]]), acc);
            }
            y[r] = hsum(acc) + bias[r];
        }
        return;
    }
    many(x, n, cols, rows, first, last, bias, y, [&](ptrdiff_t r, float* line) {
        const uint8_t* row = blocks + r * groups * 16;
        const uint8_t* sc = scales + r * groups;
        for (ptrdiff_t g = 0; g < groups; g++) {
            __m256 w[4];
            unpack(row + g * 16, w);
            const __m256 h = _mm256_set1_ps(half[sc[g]]);
            for (int k = 0; k < 4; k++) _mm256_store_ps(line + g * 32 + k * 8, _mm256_mul_ps(w[k], h));
        }
    });
}

API void kibo_mxfp4(const float* x, ptrdiff_t n, const uint8_t* blocks, const uint8_t* scales, const float* bias,
                    ptrdiff_t rows, ptrdiff_t groups, float* y) {
    mxfp4(x, n, blocks, scales, bias, rows, groups, y, 0, rows);
}

// exp en FP32: reducción por ln 2 y polinomio de grado 6. Satura fuera de [-87, 88].
static inline __m256 exp8(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-87.0f));
    __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(k, _mm256_set1_ps(-0.693359375f), x);
    r = _mm256_fmadd_ps(k, _mm256_set1_ps(2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720);
    for (float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// SwiGLU recortada de gpt-oss: compuerta en posiciones pares y valor en impares. inner múltiplo de 8.
API void kibo_gate(const float* wide, ptrdiff_t inner, float* mid) {
    const __m256 top = _mm256_set1_ps(7.0f), low = _mm256_set1_ps(-7.0f), one = _mm256_set1_ps(1.0f);
    for (ptrdiff_t i = 0; i < inner; i += 8) {
        __m256 a = _mm256_loadu_ps(wide + 2 * i), b = _mm256_loadu_ps(wide + 2 * i + 8);
        __m256 g = _mm256_shuffle_ps(a, b, 0x88), u = _mm256_shuffle_ps(a, b, 0xDD);
        g = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(g), 0xD8));
        u = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(u), 0xD8));
        g = _mm256_min_ps(g, top);
        u = _mm256_max_ps(_mm256_min_ps(u, top), low);
        __m256 d = _mm256_add_ps(one, exp8(_mm256_mul_ps(g, _mm256_set1_ps(-1.702f))));
        _mm256_storeu_ps(mid + i, _mm256_div_ps(_mm256_mul_ps(_mm256_add_ps(u, one), g), d));
    }
}

static inline __m256 bf16(const uint16_t* p) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p)), 16));
}

// Filas [first, last) de y[n, rows] = x[n, cols] @ W[rows, cols]^T, sin sesgo
API void kibo_bf16(const float* x, ptrdiff_t n, const uint16_t* w, ptrdiff_t rows, ptrdiff_t cols, ptrdiff_t first,
                   ptrdiff_t last, float* y) {
    if (n > 1 && cols % 8 == 0) {
        many(x, n, cols, rows, first, last, nullptr, y, [&](ptrdiff_t r, float* line) {
            for (ptrdiff_t c = 0; c < cols; c += 8) _mm256_store_ps(line + c, bf16(w + r * cols + c));
        });
        return;
    }
    for (ptrdiff_t r = first; r < last; r++) {
        const uint16_t* row = w + r * cols;
        for (ptrdiff_t i = 0; i < n; i++) {
            const float* v = x + i * cols;
            __m256 p = _mm256_setzero_ps(), q = p, s = p, t = p;
            ptrdiff_t c = 0;
            for (; c + 32 <= cols; c += 32) {
                p = _mm256_fmadd_ps(bf16(row + c), _mm256_loadu_ps(v + c), p);
                q = _mm256_fmadd_ps(bf16(row + c + 8), _mm256_loadu_ps(v + c + 8), q);
                s = _mm256_fmadd_ps(bf16(row + c + 16), _mm256_loadu_ps(v + c + 16), s);
                t = _mm256_fmadd_ps(bf16(row + c + 24), _mm256_loadu_ps(v + c + 24), t);
            }
            float sum = hsum(_mm256_add_ps(_mm256_add_ps(p, q), _mm256_add_ps(s, t)));
            for (; c < cols; c++) {
                union { uint32_t u; float f; } z = {(uint32_t)row[c] << 16};
                sum += z.f * v[c];
            }
            y[i * rows + r] = sum;
        }
    }
}

// Formatos GGUF. Q4_0: por cada 32 pesos, una escala FP16 y 32 enteros de 4 bits (0 a 15, menos 8).
static inline float fp16(const uint8_t* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p))); }

static inline __m256 wide8(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)); }

static inline void unpack_q4(const uint8_t* p, __m256* out) {
    const __m128i low = _mm_set1_epi8(15), eight = _mm_set1_epi8(8), d = _mm_loadu_si128((const __m128i*)(p + 2));
    __m128i a = _mm_sub_epi8(_mm_and_si128(d, low), eight), b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(d, 4), low), eight);
    out[0] = wide8(a), out[1] = wide8(_mm_srli_si128(a, 8)), out[2] = wide8(b), out[3] = wide8(_mm_srli_si128(b, 8));
}

// Filas [first, last) de y[n, stride] = x[n, cols] @ W^T con pesos Q4_0. El orden de sumas es el de MXFP4.
static void q4(const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t cols, ptrdiff_t stride, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t groups = cols / 32, size = groups * 18;
    if (n == 1) {
        for (ptrdiff_t r = first; r < last; r++) {
            const uint8_t* row = w + r * size;
            __m256 acc = _mm256_setzero_ps(), v[4];
            for (ptrdiff_t g = 0; g < groups; g++, row += 18) {
                if (!(g & 3)) _mm_prefetch((const char*)row + 1152, _MM_HINT_T0);
                unpack_q4(row, v);
                const float* u = x + g * 32;
                __m256 s = _mm256_mul_ps(v[0], _mm256_loadu_ps(u));
                s = _mm256_fmadd_ps(v[1], _mm256_loadu_ps(u + 8), s);
                s = _mm256_fmadd_ps(v[2], _mm256_loadu_ps(u + 16), s);
                s = _mm256_fmadd_ps(v[3], _mm256_loadu_ps(u + 24), s);
                acc = _mm256_fmadd_ps(s, _mm256_set1_ps(fp16(row)), acc);
            }
            y[r] = hsum(acc);
        }
        return;
    }
    many(x, n, cols, stride, first, last, nullptr, y, [&](ptrdiff_t r, float* line) {
        const uint8_t* row = w + r * size;
        for (ptrdiff_t g = 0; g < groups; g++, row += 18) {
            __m256 v[4];
            unpack_q4(row, v);
            const __m256 h = _mm256_set1_ps(fp16(row));
            for (int k = 0; k < 4; k++) _mm256_store_ps(line + g * 32 + k * 8, _mm256_mul_ps(v[k], h));
        }
    });
}

// Q6_K: 256 pesos en 210 bytes. 128 con los 4 bits bajos, 64 con los 2 altos, 16 escalas y una escala común FP16.
static inline void unpack_q6(const uint8_t* p, int half, __m256i* out) {
    const __m256i low = _mm256_set1_epi8(15), two = _mm256_set1_epi8(3), off = _mm256_set1_epi8(32);
    __m256i a = _mm256_loadu_si256((const __m256i*)(p + half * 64)), b = _mm256_loadu_si256((const __m256i*)(p + half * 64 + 32));
    __m256i h = _mm256_loadu_si256((const __m256i*)(p + 128 + half * 32));
    auto top = [&](int shift) { return _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h, _mm_cvtsi32_si128(shift)), two), 4); };
    out[0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(a, low), top(0)), off);
    out[1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(b, low), top(2)), off);
    out[2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), low), top(4)), off);
    out[3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), low), top(6)), off);
}

static void q6_line(const uint8_t* p, ptrdiff_t cols, float* line) {
    for (ptrdiff_t c = 0; c < cols; c += 256, p += 210) {
        const float d = fp16(p + 208);
        for (int j = 0; j < 2; j++) {
            __m256i v[4];
            unpack_q6(p, j, v);
            alignas(32) int8_t q[128];
            for (int k = 0; k < 4; k++) _mm256_store_si256((__m256i*)(q + 32 * k), v[k]);
            for (int k = 0; k < 16; k++) {
                const __m256 s = _mm256_set1_ps(d * (float)(int8_t)p[192 + j * 8 + k / 2]);
                _mm256_storeu_ps(line + c + j * 128 + k * 8, _mm256_mul_ps(wide8(_mm_loadl_epi64((const __m128i*)(q + 8 * k))), s));
            }
        }
    }
}

static void q6(const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t cols, ptrdiff_t stride, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t size = cols / 256 * 210;
    if (n > 1) {
        many(x, n, cols, stride, first, last, nullptr, y, [&](ptrdiff_t r, float* line) { q6_line(w + r * size, cols, line); });
        return;
    }
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* p = w + r * size;
        __m256 acc = _mm256_setzero_ps();
        for (ptrdiff_t c = 0; c < cols; c += 256, p += 210) {
            const float d = fp16(p + 208);
            _mm_prefetch((const char*)p + 1260, _MM_HINT_T0);
            _mm_prefetch((const char*)p + 1324, _MM_HINT_T0);
            _mm_prefetch((const char*)p + 1388, _MM_HINT_T0);
            for (int j = 0; j < 2; j++) {
                __m256i v[4];
                unpack_q6(p, j, v);
                for (int k = 0; k < 4; k++) {
                    const float* u = x + c + j * 128 + k * 32;
                    const int8_t* scale = (const int8_t*)p + 192 + j * 8 + k * 2;
                    __m128i a = _mm256_castsi256_si128(v[k]), b = _mm256_extracti128_si256(v[k], 1);
                    __m256 s = _mm256_mul_ps(wide8(a), _mm256_loadu_ps(u));
                    s = _mm256_fmadd_ps(wide8(_mm_srli_si128(a, 8)), _mm256_loadu_ps(u + 8), s);
                    acc = _mm256_fmadd_ps(s, _mm256_set1_ps(d * scale[0]), acc);
                    s = _mm256_mul_ps(wide8(b), _mm256_loadu_ps(u + 16));
                    s = _mm256_fmadd_ps(wide8(_mm_srli_si128(b, 8)), _mm256_loadu_ps(u + 24), s);
                    acc = _mm256_fmadd_ps(s, _mm256_set1_ps(d * scale[1]), acc);
                }
            }
        }
        y[r] = hsum(acc);
    }
}

API void kibo_q4(const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, float* y) {
    q4(x, n, w, cols, rows, 0, rows, y);
}

API void kibo_q6(const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, float* y) {
    q6(x, n, w, cols, rows, 0, rows, y);
}

// Q4_K y Q5_K: 256 pesos en 144 o 176 bytes. Dos números comunes en FP16, ocho escalas y ocho mínimos de 6 bits, y
// enteros de 4 o 5 bits sin signo. Cada peso es escala * entero - mínimo, con una pareja por cada 32.
struct SuperK {
    alignas(16) uint8_t scale[8], low[8];
    float d, m;
};
static inline SuperK open_k(const uint8_t* p) {
    SuperK s;
    s.d = fp16(p), s.m = fp16(p + 2);
    uint32_t u[3], v[4];
    std::copy(p + 4, p + 16, (uint8_t*)u);
    v[0] = u[0] & 0x3f3f3f3f, v[1] = (u[2] & 0x0f0f0f0f) | ((u[0] >> 6 & 0x03030303) << 4);
    v[2] = u[1] & 0x3f3f3f3f, v[3] = (u[2] >> 4 & 0x0f0f0f0f) | ((u[1] >> 6 & 0x03030303) << 4);
    std::copy((uint8_t*)v, (uint8_t*)v + 8, s.scale), std::copy((uint8_t*)(v + 2), (uint8_t*)(v + 2) + 8, s.low);
    return s;
}
static inline ptrdiff_t k_bytes(int kind) { return kind == 14 ? 210 : kind == 13 ? 176 : kind == 8 ? 272 : 144; }

// Los 64 enteros del tramo ``i`` (0 a 3), en dos grupos de 32.
template <int BITS>
static inline void open_64(const uint8_t* p, int i, __m256i& a, __m256i& b) {
    const __m256i low = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1);
    const __m256i q = _mm256_loadu_si256((const __m256i*)(p + (BITS == 5 ? 48 : 16) + 32 * i));
    a = _mm256_and_si256(q, low), b = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
    if (BITS == 5) {
        const __m256i h = _mm256_loadu_si256((const __m256i*)(p + 16));
        a = _mm256_or_si256(a, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h, _mm_cvtsi32_si128(2 * i)), one), 4));
        b = _mm256_or_si256(b, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h, _mm_cvtsi32_si128(2 * i + 1)), one), 4));
    }
}

template <int BITS>
static void k_line(const uint8_t* p, ptrdiff_t cols, float* line) {
    for (ptrdiff_t c = 0; c < cols; c += 256, p += BITS == 5 ? 176 : 144) {
        const SuperK s = open_k(p);
        for (int i = 0; i < 4; i++) {
            __m256i q[2];
            open_64<BITS>(p, i, q[0], q[1]);
            for (int j = 0; j < 2; j++) {
                const __m256 scale = _mm256_set1_ps(s.d * (float)s.scale[2 * i + j]), low = _mm256_set1_ps(s.m * (float)s.low[2 * i + j]);
                alignas(32) uint8_t b[32];
                _mm256_store_si256((__m256i*)b, q[j]);
                for (int k = 0; k < 4; k++)
                    _mm256_storeu_ps(line + c + 64 * i + 32 * j + 8 * k, _mm256_sub_ps(_mm256_mul_ps(wide8(_mm_loadl_epi64((const __m128i*)(b + 8 * k))), scale), low));
            }
        }
    }
}
// Q8_0: una escala FP16 y 32 enteros de 8 bits con signo.
static void q8_line(const uint8_t* p, ptrdiff_t cols, float* line) {
    for (ptrdiff_t c = 0; c < cols; c += 32, p += 34) {
        const __m256 scale = _mm256_set1_ps(fp16(p));
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(line + c + 8 * k, _mm256_mul_ps(wide8(_mm_loadl_epi64((const __m128i*)(p + 2 + 8 * k))), scale));
    }
}
static void any_line(int kind, const uint8_t* p, ptrdiff_t cols, float* line) {
    if (kind == 8) q8_line(p, cols, line);
    else if (kind == 14) q6_line(p, cols, line);
    else if (kind == 13) k_line<5>(p, cols, line);
    else k_line<4>(p, cols, line);
}
// Filas [first, last) para varios tokens, en FP32. Vale también con uno.
static void k_many(int kind, const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t cols, ptrdiff_t stride, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t size = cols / 256 * k_bytes(kind);
    many(x, n, cols, stride, first, last, nullptr, y, [&](ptrdiff_t r, float* line) { any_line(kind, w + r * size, cols, line); });
}

// ----- Un token con pesos GGUF: la entrada pasa a enteros de 16 bits ---------------------------
// Cada tramo de 32 valores lleva su propia unidad, así que el error es de una parte en 65.534 de su máximo: menor que el
// de guardar la entrada en BF16. Las sumas de enteros son exactas y la mitad de instrucciones que en FP32.
struct Short {
    int16_t* v = nullptr;  // valores
    float* unit = nullptr; // por tramo
    __m256i* eight = nullptr;  // 8 por la suma de las parejas de cada tramo: los nibbles se guardan más 8
    float* sum = nullptr;  // suma de cada tramo, para los formatos con mínimo
    ptrdiff_t room = 0;
    void release() { _mm_free(v), _mm_free(unit), _mm_free(eight), _mm_free(sum), v = nullptr, unit = sum = nullptr, eight = nullptr, room = 0; }
    void fill(const float* x, ptrdiff_t cols) {
        if (cols > room) {
            release();
            room = cols;
            v = (int16_t*)_mm_malloc(cols * 2 + 64, 32), unit = (float*)_mm_malloc(cols / 8 + 64, 32);
            eight = (__m256i*)_mm_malloc(cols + 64, 32), sum = (float*)_mm_malloc(cols / 8 + 64, 32);
        }
        const __m256 absolute = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        for (ptrdiff_t c = 0, g = 0; c < cols; c += 32, g++) {
            __m256 a[4], peak = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++) a[k] = _mm256_loadu_ps(x + c + 8 * k), peak = _mm256_max_ps(peak, _mm256_and_ps(a[k], absolute));
            alignas(32) float high[8];
            _mm256_store_ps(high, peak);
            float top = 0;
            for (float h : high) top = h > top ? h : top;
            unit[g] = top > 1e-30f ? top / 32767 : 1.0f;
            const __m256 inverse = _mm256_set1_ps(1 / unit[g]);
            __m256i p = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a[0], inverse)), _mm256_cvtps_epi32(_mm256_mul_ps(a[1], inverse)));
            __m256i q = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a[2], inverse)), _mm256_cvtps_epi32(_mm256_mul_ps(a[3], inverse)));
            p = _mm256_permute4x64_epi64(p, 0xD8), q = _mm256_permute4x64_epi64(q, 0xD8);
            _mm256_store_si256((__m256i*)(v + c), p), _mm256_store_si256((__m256i*)(v + c + 16), q);
            const __m256i one = _mm256_set1_epi16(1);
            const __m256i pairs = _mm256_add_epi32(_mm256_madd_epi16(p, one), _mm256_madd_epi16(q, one));
            eight[g] = _mm256_slli_epi32(pairs, 3);
            alignas(32) int32_t each[8];
            _mm256_store_si256((__m256i*)each, pairs);
            int32_t all = 0;
            for (int32_t z : each) all += z;
            sum[g] = (float)all * unit[g];
        }
    }
};

static inline __m256 times(const uint8_t* scale, float unit) {
    return _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128(*(const uint16_t*)scale)), _mm_set_ss(unit)));
}

static void q4_short(const Short& x, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t groups = cols / 32, size = groups * 18;
    const __m256i low = _mm256_set1_epi16(15);
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* row = w + r * size;
        const int16_t* v = x.v;
        __m256 a = _mm256_setzero_ps(), b = a;
        auto one = [&](ptrdiff_t g, const uint8_t* p, const int16_t* u) {
            __m256i d = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p + 2)));
            __m256i s = _mm256_madd_epi16(_mm256_and_si256(d, low), _mm256_load_si256((const __m256i*)u));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_srli_epi16(d, 4), _mm256_load_si256((const __m256i*)(u + 16))));
            return _mm256_cvtepi32_ps(_mm256_sub_epi32(s, _mm256_load_si256(x.eight + g)));
        };
        ptrdiff_t g = 0;
        for (; g + 2 <= groups; g += 2, row += 36, v += 64) {
            _mm_prefetch((const char*)row + 1152, _MM_HINT_T0);
            a = _mm256_fmadd_ps(one(g, row, v), times(row, x.unit[g]), a);
            b = _mm256_fmadd_ps(one(g + 1, row + 18, v + 32), times(row + 18, x.unit[g + 1]), b);
        }
        if (g < groups) a = _mm256_fmadd_ps(one(g, row, v), times(row, x.unit[g]), a);
        y[r] = hsum(_mm256_add_ps(a, b));
    }
}

static void q6_short(const Short& x, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t size = cols / 256 * 210;
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* p = w + r * size;
        __m256 a = _mm256_setzero_ps(), b = a;
        for (ptrdiff_t c = 0; c < cols; c += 256, p += 210) {
            _mm_prefetch((const char*)p + 1260, _MM_HINT_T0);
            _mm_prefetch((const char*)p + 1324, _MM_HINT_T0);
            _mm_prefetch((const char*)p + 1388, _MM_HINT_T0);
            const float d = fp16(p + 208);
            // Las 16 escalas del bloque, de una vez.
            __m128i sc = _mm_loadu_si128((const __m128i*)(p + 192));
            alignas(32) float scale[16];
            _mm256_store_ps(scale, _mm256_mul_ps(wide8(sc), _mm256_set1_ps(d)));
            _mm256_store_ps(scale + 8, _mm256_mul_ps(wide8(_mm_srli_si128(sc, 8)), _mm256_set1_ps(d)));
            for (int j = 0; j < 2; j++) {
                __m256i v[4];
                unpack_q6(p, j, v);
                for (int k = 0; k < 4; k++) {
                    const ptrdiff_t g = (c + j * 128) / 32 + k;
                    const __m256i* u = (const __m256i*)(x.v + g * 32);
                    __m256i s = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(v[k])), _mm256_load_si256(u));
                    __m256i t = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(v[k], 1)), _mm256_load_si256(u + 1));
                    const float* f = scale + j * 8 + k * 2;
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(f[0] * x.unit[g]), a);
                    b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(f[1] * x.unit[g]), b);
                }
            }
        }
        y[r] = hsum(_mm256_add_ps(a, b));
    }
}

template <int BITS>
static void k_short(const Short& x, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t block = BITS == 5 ? 176 : 144, size = cols / 256 * block;
    const __m256i low = _mm256_set1_epi16(15), odd = _mm256_set1_epi16(16);
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* p = w + r * size;
        __m256 a = _mm256_setzero_ps(), b = a, less = a;
        for (ptrdiff_t g = 0; g < cols / 32; g += 8, p += block) {
            for (int k = 0; k < 3; k++) _mm_prefetch((const char*)p + 1152 + 64 * k, _MM_HINT_T0);
            const SuperK s = open_k(p);
            const __m256 units = _mm256_loadu_ps(x.unit + g);
            alignas(32) float scale[8];
            _mm256_store_ps(scale, _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)s.scale))), units), _mm256_set1_ps(s.d)));
            const __m256 lows = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)s.low)));
            less = _mm256_fmadd_ps(_mm256_mul_ps(lows, _mm256_set1_ps(s.m)), _mm256_loadu_ps(x.sum + g), less);
            for (int i = 0; i < 4; i++) {
                const uint8_t* q = p + (BITS == 5 ? 48 : 16) + 32 * i;
                const __m256i* u = (const __m256i*)(x.v + (g + 2 * i) * 32);
                __m256i d = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)q)), e = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q + 16)));
                __m256i d0 = _mm256_and_si256(d, low), e0 = _mm256_and_si256(e, low), d1 = _mm256_srli_epi16(d, 4), e1 = _mm256_srli_epi16(e, 4);
                if (BITS == 5) {
                    // El quinto bit de cada entero, llevado a su sitio: el 16.
                    __m256i h = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p + 16))), f = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p + 32)));
                    const __m128i up = _mm_cvtsi32_si128(4), down = _mm_cvtsi32_si128(2 * i), next = _mm_cvtsi32_si128(2 * i + 1);
                    h = _mm256_sll_epi16(h, up), f = _mm256_sll_epi16(f, up);
                    d0 = _mm256_or_si256(d0, _mm256_and_si256(_mm256_srl_epi16(h, down), odd)), e0 = _mm256_or_si256(e0, _mm256_and_si256(_mm256_srl_epi16(f, down), odd));
                    d1 = _mm256_or_si256(d1, _mm256_and_si256(_mm256_srl_epi16(h, next), odd)), e1 = _mm256_or_si256(e1, _mm256_and_si256(_mm256_srl_epi16(f, next), odd));
                }
                const __m256i m = _mm256_add_epi32(_mm256_madd_epi16(d0, _mm256_load_si256(u)), _mm256_madd_epi16(e0, _mm256_load_si256(u + 1)));
                const __m256i n = _mm256_add_epi32(_mm256_madd_epi16(d1, _mm256_load_si256(u + 2)), _mm256_madd_epi16(e1, _mm256_load_si256(u + 3)));
                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), _mm256_broadcast_ss(scale + 2 * i), a);
                b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(n), _mm256_broadcast_ss(scale + 2 * i + 1), b);
            }
        }
        y[r] = hsum(_mm256_sub_ps(_mm256_add_ps(a, b), less));
    }
}

static void q8_short(const Short& x, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* y) {
    const ptrdiff_t groups = cols / 32, size = groups * 34;
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* p = w + r * size;
        __m256 sum[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (ptrdiff_t g = 0; g < groups; g++, p += 34) {
            _mm_prefetch((const char*)p + 1088, _MM_HINT_T0);
            const __m256i* u = (const __m256i*)(x.v + g * 32);
            __m256i s = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(p + 2))), _mm256_load_si256(u));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(p + 18))), _mm256_load_si256(u + 1)));
            sum[g % 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), times(p, x.unit[g]), sum[g % 2]);
        }
        y[r] = hsum(_mm256_add_ps(sum[0], sum[1]));
    }
}

static void any_short(int kind, const Short& x, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* y) {
    if (kind == 8) q8_short(x, w, cols, first, last, y);
    else if (kind == 14) q6_short(x, w, cols, first, last, y);
    else if (kind == 13) k_short<5>(x, w, cols, first, last, y);
    else if (kind == 12) k_short<4>(x, w, cols, first, last, y);
    else q4_short(x, w, cols, first, last, y);
}

API void kibo_short(const float* x, const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, int kind, float* y) {
    Short s;
    s.fill(x, cols);
    any_short(kind, s, w, cols, 0, rows, y);
    s.release();
}

// Un token en enteros: valores, unidad y suma de cada tramo de 32.
API void kibo_brief_input(const float* x, ptrdiff_t cols, int16_t* v, float* unit, float* sum) {
    Short s;
    s.fill(x, cols);
    std::copy(s.v, s.v + cols, v), std::copy(s.unit, s.unit + cols / 32, unit), std::copy(s.sum, s.sum + cols / 32, sum);
    s.release();
}

// ----- Muchos tokens con la entrada en enteros de 16 bits --------------------------------------
// Los mismos bits que los núcleos tensoriales de la tarjeta (sure.inc, tensor_gpu.c): las sumas de cada tramo de 32 son
// exactas y los tramos se acumulan en orden, uno tras otro. Los tokens van de ocho en ocho, así que cada registro lleva
// el mismo paso de ocho tokens, y el resultado no depende de cuántos haya ni de cómo se repartan.
struct Panels {
    int16_t* v = nullptr;  // por panel: parejas de columnas, y de cada una los ocho tokens
    float *unit = nullptr, *sum = nullptr;  // por panel y tramo, los ocho tokens
    ptrdiff_t room = 0;
    Short one;
    void release() { _mm_free(v), _mm_free(unit), _mm_free(sum), one.release(), v = nullptr, unit = sum = nullptr, room = 0; }
    void fill(const float* x, ptrdiff_t n, ptrdiff_t cols) {
        const ptrdiff_t wide = (n + 7) / 8 * 8, size = wide * cols;
        if (size > room) {
            const Short kept = one;
            one = Short(), release(), one = kept;
            room = size;
            v = (int16_t*)_mm_malloc(size * 2 + 64, 64);
            unit = (float*)_mm_malloc(size / 8 + 64, 64), sum = (float*)_mm_malloc(size / 8 + 64, 64);
        }
        for (ptrdiff_t t = 0; t < wide; t++) {
            int32_t* to = (int32_t*)(v + t / 8 * 8 * cols) + t % 8;
            float *u = unit + t / 8 * (cols / 4) + t % 8, *s = sum + t / 8 * (cols / 4) + t % 8;
            if (t >= n) {
                for (ptrdiff_t c = 0; c < cols / 2; c++) to[c * 8] = 0;
                for (ptrdiff_t g = 0; g < cols / 32; g++) u[g * 8] = s[g * 8] = 0;
                continue;
            }
            one.fill(x + t * cols, cols);
            const int32_t* from = (const int32_t*)one.v;
            for (ptrdiff_t c = 0; c < cols / 2; c++) to[c * 8] = from[c];
            for (ptrdiff_t g = 0; g < cols / 32; g++) u[g * 8] = one.unit[g], s[g * 8] = one.sum[g];
        }
    }
};

// Una fila de pesos en enteros, con la escala de cada tramo (dos en Q6_K) y su mínimo.
static void whole_line(int kind, const uint8_t* p, ptrdiff_t cols, int16_t* line, float* scale, float* less) {
    auto put = [](int16_t* to, __m256i q) {
        _mm256_store_si256((__m256i*)to, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)));
        _mm256_store_si256((__m256i*)(to + 16), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1)));
    };
    if (kind == 8) {
        for (ptrdiff_t c = 0; c < cols; c += 32, p += 34, scale += 2)
            put(line + c, _mm256_loadu_si256((const __m256i*)(p + 2))), scale[0] = fp16(p);
    } else if (kind == 2) {
        const __m128i low = _mm_set1_epi8(15), eight = _mm_set1_epi8(8);
        for (ptrdiff_t c = 0; c < cols; c += 32, p += 18, scale += 2) {
            const __m128i q = _mm_loadu_si128((const __m128i*)(p + 2));
            const __m128i a = _mm_sub_epi8(_mm_and_si128(q, low), eight), b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), low), eight);
            put(line + c, _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1)), scale[0] = fp16(p);
        }
    } else if (kind == 14) {
        for (ptrdiff_t c = 0; c < cols; c += 256, p += 210, scale += 16) {
            const float d = fp16(p + 208);
            for (int j = 0; j < 2; j++) {
                __m256i v[4];
                unpack_q6(p, j, v);
                for (int k = 0; k < 4; k++) put(line + c + 128 * j + 32 * k, v[k]);
            }
            for (int k = 0; k < 16; k++) scale[k] = d * (float)((const int8_t*)p)[192 + k];
        }
    } else {
        for (ptrdiff_t c = 0; c < cols; c += 256, p += kind == 13 ? 176 : 144, scale += 16, less += 8) {
            const SuperK s = open_k(p);
            for (int i = 0; i < 4; i++) {
                __m256i a, b;
                if (kind == 13) open_64<5>(p, i, a, b);
                else open_64<4>(p, i, a, b);
                put(line + c + 64 * i, a), put(line + c + 64 * i + 32, b);
            }
            for (int k = 0; k < 8; k++) scale[2 * k] = s.d * (float)s.scale[k], less[k] = s.m * (float)s.low[k] * -1.0f;
        }
    }
}

// Cuatro filas por P paneles de ocho tokens. STEP: pesos por escala. LESS: si hay mínimo.
template <int P, int STEP, bool LESS>
static void whole_tile(const Panels& x, ptrdiff_t panel, ptrdiff_t cols, const int16_t* line, const float* scale, const float* less, __m256* y) {
    const ptrdiff_t groups = cols / 32;
    const int16_t* v = x.v + panel * 8 * cols;
    const float *unit = x.unit + panel * 8 * groups, *sum = x.sum + panel * 8 * groups;
    for (int i = 0; i < 4 * P; i++) y[i] = _mm256_setzero_ps();
    for (ptrdiff_t g = 0; g < groups; g++) {
        for (int half = 0; half < 32 / STEP; half++) {
            __m256i s[4 * P];
            for (int i = 0; i < 4 * P; i++) s[i] = _mm256_setzero_si256();
            for (ptrdiff_t c = g * 32 + half * STEP; c < g * 32 + half * STEP + STEP; c += 2) {
                __m256i u[P];
                for (int p = 0; p < P; p++) u[p] = _mm256_load_si256((const __m256i*)(v + p * 8 * cols + c * 8));
                for (int r = 0; r < 4; r++) {
                    const __m256i w = _mm256_castps_si256(_mm256_broadcast_ss((const float*)(line + r * cols + c)));
                    for (int p = 0; p < P; p++) s[r * P + p] = _mm256_add_epi32(s[r * P + p], _mm256_madd_epi16(w, u[p]));
                }
            }
            for (int p = 0; p < P; p++) {
                const __m256 each = _mm256_load_ps(unit + (p * groups + g) * 8);
                for (int r = 0; r < 4; r++)
                    y[r * P + p] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[r * P + p]), _mm256_mul_ps(_mm256_set1_ps(scale[r * groups * 2 + 2 * g + half]), each), y[r * P + p]);
            }
        }
        if (LESS)
            for (int p = 0; p < P; p++) {
                const __m256 all = _mm256_load_ps(sum + (p * groups + g) * 8);
                for (int r = 0; r < 4; r++) y[r * P + p] = _mm256_fmadd_ps(_mm256_set1_ps(less[r * groups + g]), all, y[r * P + p]);
            }
    }
}
template <int STEP, bool LESS>
static void whole_rows(int kind, const Panels& x, ptrdiff_t count, const uint8_t* w, ptrdiff_t cols, ptrdiff_t stride, ptrdiff_t first, ptrdiff_t last, float* out) {
    const ptrdiff_t size = kind == 2 ? cols / 32 * 18 : cols / 256 * k_bytes(kind), groups = cols / 32, BATCH = 6;
    int16_t* line = (int16_t*)_mm_malloc(4 * cols * 2, 64);
    float *scale = (float*)_mm_malloc(4 * groups * 8, 64), *less = (float*)_mm_malloc(4 * groups * 4, 64);
    const ptrdiff_t panels = (count + 7) / 8;
    for (ptrdiff_t from = 0; from < panels; from += BATCH)
        for (ptrdiff_t r = first; r < last; r += 4) {
            const ptrdiff_t have = last - r < 4 ? last - r : 4, to = from + BATCH < panels ? from + BATCH : panels;
            for (ptrdiff_t k = 0; k < 4; k++)  // las que faltan repiten la última, y no se guardan
                whole_line(kind, w + (r + (k < have ? k : have - 1)) * size, cols, line + k * cols, scale + k * groups * 2, less + k * groups);
            for (ptrdiff_t p = from; p < to;) {
                __m256 y[8];
                const int P = p + 2 <= to ? 2 : 1;
                if (P == 2) whole_tile<2, STEP, LESS>(x, p, cols, line, scale, less, y);
                else whole_tile<1, STEP, LESS>(x, p, cols, line, scale, less, y);
                for (int q = 0; q < P; q++)
                    for (ptrdiff_t k = 0; k < have; k++) {
                        alignas(32) float each[8];
                        _mm256_store_ps(each, y[k * P + q]);
                        for (ptrdiff_t t = (p + q) * 8; t < (p + q) * 8 + 8 && t < count; t++) out[t * stride + r + k] = each[t % 8];
                    }
                p += P;
            }
        }
    _mm_free(line), _mm_free(scale), _mm_free(less);
}
static void whole_many(int kind, const Panels& x, ptrdiff_t n, const uint8_t* w, ptrdiff_t cols, ptrdiff_t stride, ptrdiff_t first, ptrdiff_t last, float* y) {
    if (kind == 14) whole_rows<16, false>(kind, x, n, w, cols, stride, first, last, y);
    else if (kind == 12 || kind == 13) whole_rows<32, true>(kind, x, n, w, cols, stride, first, last, y);
    else whole_rows<32, false>(kind, x, n, w, cols, stride, first, last, y);
}
API void kibo_whole(const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, int kind, float* y) {
    Panels p;
    p.fill(x, n, cols);
    whole_many(kind, p, n, w, cols, rows, 0, rows, y);
    p.release();
}

API void kibo_many(const float* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, int kind, float* y) {
    k_many(kind, x, n, w, cols, rows, 0, rows, y);
}

API void kibo_lines(const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, int kind, float* out) {
    for (ptrdiff_t r = 0; r < rows; r++) any_line(kind, w + r * (cols / 256 * k_bytes(kind)), cols, out + r * cols);
}

API void kibo_q6_rows(const uint8_t* w, ptrdiff_t rows, ptrdiff_t cols, float* out) {
    for (ptrdiff_t r = 0; r < rows; r++) q6_line(w + r * (cols / 256 * 210), cols, out + r * cols);
}

// GELU (aproximación con tanh) de la compuerta por el valor. Múltiplo de 8.
API void kibo_gelu(const float* gate, const float* up, ptrdiff_t inner, float* mid) {
    const __m256 one = _mm256_set1_ps(1.0f);
    for (ptrdiff_t i = 0; i < inner; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 z = _mm256_mul_ps(_mm256_mul_ps(g, _mm256_set1_ps(1.5957691216f)),
                                 _mm256_fmadd_ps(_mm256_mul_ps(g, g), _mm256_set1_ps(0.044715f), one));
        // 0,5 (1 + tanh(z / 2)) = 1 / (1 + exp(-z)): sin restas, conserva los decimales con compuertas muy negativas
        __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), z))));
        _mm256_storeu_ps(mid + i, _mm256_mul_ps(_mm256_mul_ps(g, s), _mm256_loadu_ps(up + i)));
    }
}

// Resume filas BF16 en un byte por peso: W[r] ~ scale[r] * q[r]. error[r] acota la norma de la diferencia y norm[r]
// la de la fila. Múltiplo de 16. Devuelve 0 si algún peso no es finito.
API int kibo_brief(const uint16_t* w, ptrdiff_t rows, ptrdiff_t cols, int8_t* q, float* scale, float* error, float* norm) {
    const __m256 absolute = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0);
    for (ptrdiff_t r = 0; r < rows; r++) {
        const uint16_t* row = w + r * cols;
        __m256 peak = _mm256_setzero_ps(), total = peak, lost = peak;
        for (ptrdiff_t c = 0; c < cols; c += 8) {
            __m256 v = bf16(row + c);
            peak = _mm256_max_ps(peak, _mm256_and_ps(v, absolute));
            total = _mm256_fmadd_ps(v, v, total);
        }
        alignas(32) float high[8];
        _mm256_store_ps(high, peak);
        float top = 0;
        for (float v : high) top = v > top ? v : top;
        norm[r] = sqrtf(hsum(total)) * 1.0001f;
        if (!(norm[r] < 1e30f)) return 0;
        scale[r] = top > 1e-30f ? top / 127 : 1.0f;
        const __m256 s = _mm256_set1_ps(-scale[r]), inverse = _mm256_set1_ps(1 / scale[r]);
        for (ptrdiff_t c = 0; c < cols; c += 16) {
            __m256 a = bf16(row + c), b = bf16(row + c + 8);
            __m256i i = _mm256_cvtps_epi32(_mm256_mul_ps(a, inverse)), j = _mm256_cvtps_epi32(_mm256_mul_ps(b, inverse));
            a = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(i), a);
            b = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(j), b);
            lost = _mm256_fmadd_ps(a, a, _mm256_fmadd_ps(b, b, lost));
            __m256i pair = _mm256_packs_epi32(i, j);
            pair = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(pair, pair), order);
            _mm_storeu_si128((__m128i*)(q + r * cols + c), _mm256_castsi256_si128(pair));
        }
        error[r] = sqrtf(hsum(lost)) * 1.0001f;
    }
    return 1;
}

// y[r] = suma de x * q[r], con x en enteros de hasta 8191: cabe en 32 bits hasta 16384 columnas.
static void brief_rows(const int16_t* x, const int8_t* q, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, int32_t* y) {
    for (ptrdiff_t r = first; r < last; r++) {
        const int8_t* row = q + r * cols;
        __m256i a = _mm256_setzero_si256(), b = a;
        ptrdiff_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(row + c))),
                                                      _mm256_loadu_si256((const __m256i*)(x + c))));
            b = _mm256_add_epi32(b, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(row + c + 16))),
                                                      _mm256_loadu_si256((const __m256i*)(x + c + 16))));
        }
        if (c < cols)
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(row + c))),
                                                      _mm256_loadu_si256((const __m256i*)(x + c))));
        a = _mm256_add_epi32(a, b);
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        y[r] = _mm_cvtsi128_si32(s);
    }
}

// ---------------------------------------------------------------------------------------------
// Motor: hilos de lectura y de cálculo sin pasar por el intérprete de Python.

typedef std::unique_lock<std::mutex> Guard;

struct File {
#ifdef _WIN32
    HANDLE handle;
#else
    int handle;
#endif
};

enum { WAITING, RUNNING, DONE, CANCELLED };

struct Ticket;

struct Request {
    Ticket* ticket;
    int file, half, state;
    int64_t offset, size;  // offset alineado; size es lo que debe llegar como mínimo
    uint8_t* target;
    int twin = -1;  // el mismo contenido en otro disco
    int64_t twin_offset = 0;
};

// Zona de un archivo que también está en otro disco. Todo alineado a sectores.
struct Extent {
    int file, twin;
    int64_t from, size, to;
};

// Las lecturas de un experto. half 0: primera matriz. half 1: segunda.
struct Ticket {
    std::vector<Request> requests;
    int left[2];
    bool failed, cancelled;
};

struct Job {
    Ticket* ticket;  // nulo si el experto ya estaba completo
    const uint8_t *up_blocks, *up_scales, *down_blocks, *down_scales;
    const float *up_bias, *down_bias, *x;
    float* out;
    int64_t n, inner, hidden, id;
    // 5: GGUF con SiLU, en up_blocks, up_scales y down_blocks; el formato de cada una va en los tres bytes siguientes. 6: con la entrada en enteros.
    // 7: como 5, pero leyendo en enteros: los mismos bits que los núcleos tensoriales de la tarjeta.
    int64_t kind;  // 0: MXFP4 de gpt-oss. 1: BF16 SwiGLU, con compuerta, valor y salida en las tres primeras matrices
                   // 2: Q4_0 de GGUF, con compuerta y valor juntos en la primera matriz y la salida en la segunda
                   // 3: lo mismo, con la entrada en enteros de 16 bits si es un solo token
    const int64_t* pick;  // qué filas de ``x`` le tocan. Nulo: las ``n`` primeras
};

struct Work {
    Job job;
    std::vector<float> wide, mid, input;
    Short brief;
    Panels panels;
    ~Work() { brief.release(), panels.release(); }
    ptrdiff_t next = 0, left = 0, rows = 0;
    int phase = 0;  // 2: preparar la entrada. 0: compuerta y valor. 1: salida

    // Reúne la entrada y reserva lo demás. Lo hace un hilo del motor: con miles de expertos, hacerlo al encargarlos frena a todos.
    void prepare() {
        if (job.pick) {
            input.resize(job.n * job.hidden);
            for (int64_t t = 0; t < job.n; t++) std::copy(job.x + job.pick[t] * job.hidden, job.x + (job.pick[t] + 1) * job.hidden, input.data() + t * job.hidden);
            job.x = input.data();
        }
        wide.resize(job.n * job.inner * 2);
        mid.resize(job.n * job.inner);
        if ((job.kind == 3 || (job.kind & 255) == 6) && job.n == 1) brief.fill(job.x, job.hidden);
        if ((job.kind & 255) == 7) panels.fill(job.x, job.n, job.hidden);
    }
    void begin() { phase = 0, next = 0, rows = left = 2 * job.inner; }
};

struct Dense {
    const float* x;
    const uint16_t* w;
    float* y;
    ptrdiff_t n, rows, cols, next, left;
    const int16_t* small = nullptr;  // con pesos resumidos: entrada, pesos y salida en enteros
    const int8_t* brief = nullptr;
    int32_t* sums = nullptr;
    int kind = 0;  // formato de w: 0 BF16, 2 Q4_0, 14 Q6_K
};

// SiLU(compuerta) * valor, para expertos SwiGLU sin recortes. Múltiplo de 8.
API void kibo_silu(const float* gate, const float* up, ptrdiff_t inner, float* mid) {
    const __m256 one = _mm256_set1_ps(1.0f), minus = _mm256_set1_ps(-1.0f);
    for (ptrdiff_t i = 0; i < inner; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_mul_ps(g, minus))));
        _mm256_storeu_ps(mid + i, _mm256_mul_ps(s, _mm256_loadu_ps(up + i)));
    }
}

// Producto BF16 con el orden de ``many`` para cualquier número de tokens. ``stride`` separa las salidas.
static void bf16_many(const float* x, ptrdiff_t n, const uint16_t* w, ptrdiff_t cols, ptrdiff_t stride, ptrdiff_t first,
                      ptrdiff_t last, float* y) {
    many(x, n, cols, stride, first, last, nullptr, y, [&](ptrdiff_t r, float* line) {
        for (ptrdiff_t c = 0; c < cols; c += 8) _mm256_store_ps(line + c, bf16(w + r * cols + c));
    });
}

API void kibo_dense_rows(const float* x, ptrdiff_t n, const uint16_t* w, ptrdiff_t rows, ptrdiff_t cols, float* y) {
    bf16_many(x, n, w, cols, rows, 0, rows, y);
}

// Atención de una capa. keys y values: [grupos, room, d]. Las consultas: [n, cabezas, d].
struct Attend {
    const float *q, *keys, *values, *sinks;
    float* out;
    int64_t n, heads, groups, d, room;
    int64_t start;   // índice, dentro de keys, del primer token nuevo
    int64_t window;  // 0: ve todo lo anterior
    float scale;
};

struct Many {
    const Attend* a;
    ptrdiff_t next, left, total, step;  // bloques de tokens por grupo
};

// Reparto sin cerrojos para los pasos cortos de un token. En ``word`` van el número de reparto, los trozos y el siguiente.
// Nadie abre otro reparto hasta que ``left`` llega a cero, así que quien toma un trozo siempre ve la tarea correcta.
struct Team {
    std::atomic<uint64_t> word{0};
    std::atomic<int64_t> left{0}, ns{0};
    void (*task)(void*, ptrdiff_t) = nullptr;
    void* arg = nullptr;
    bool ready() const {
        uint64_t w = word.load();
        return (w & 0xffff) < (w >> 16 & 0xffff);
    }
};

// Mantiene despierta una tarjeta de portátil: con encargos sueltos y cortos baja de reloj y tarda hasta diez veces más.
// Le da trabajo de relleno solo mientras se genera (``until``) y nunca con un encargo de verdad pendiente (``busy``).
struct Vigil {
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    int (*sync)();
    int (*current)(void*);
    void *context, *kernel;
    uint64_t place;
    int steps;
    std::atomic<int> busy{0};
    std::atomic<int64_t> until{0};
    std::atomic<bool> closed{false};
    std::thread thread;
};

struct Bench;
static void drop(Bench* b);

struct Engine {
    Team team;
    std::atomic<int> asleep{0};
    Bench* bench = nullptr;
    std::mutex mu;
    std::condition_variable disk, compute, finished;
    std::deque<Request*> queue[2];
    std::vector<File> files;
    std::vector<Extent> extents;  // ordenadas por archivo y posición
    int64_t twin_bytes = 0;
    int64_t pace[2] = {0, 0};  // nanosegundos por lectura de cada disco, en promedio reciente
    int twin_reads = 0;
    std::atomic<bool> twin_off{false};  // el segundo disco falló o frena: sigue solo el primero
    std::vector<std::thread> threads;
    std::deque<Work*> works;
    std::vector<Work*> spare;  // ya usados, con su memoria: pedirla otra vez para cada experto cuesta más que llenarla
    std::deque<int64_t> ready;  // id, o ~id si falló
    std::vector<Dense*> dense;
    Many* many = nullptr;
    bool closed = false;
    std::atomic<uint32_t> pulse{0};  // cambia cuando hay trabajo nuevo
    int64_t bytes = 0, read_ns = 0, compute_ns = 0, fail_after = -1;
};

static int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void watch(Vigil* v) {
    int rows = 4096, bad = v->current(v->context);
    void* all[] = {&v->place, &rows, &v->steps};
    while (!v->closed && !bad) {
        if (now() > v->until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } else if (v->busy > 0) {
            for (int i = 0; i < 64; i++) _mm_pause();
        } else {
            bad = v->launch(v->kernel, rows / 128, 1, 1, 128, 1, 1, 0, nullptr, all, nullptr);
            if (!bad) bad = v->sync();
        }
    }
}

API Vigil* kibo_vigil_open(void* launch, void* sync, void* current, void* context, void* kernel, int64_t place, int steps) {
    Vigil* v = new Vigil();
    v->launch = (decltype(v->launch))launch, v->sync = (decltype(v->sync))sync, v->current = (decltype(v->current))current;
    v->context = context, v->kernel = kernel, v->place = (uint64_t)place, v->steps = steps;
    v->thread = std::thread(watch, v);
    return v;
}
API void kibo_vigil_busy(Vigil* v, int change) { v->busy += change; }
API void kibo_vigil_touch(Vigil* v, int64_t ms) { v->until = now() + ms * 1000000; }
API void kibo_vigil_close(Vigil* v) {
    v->closed = true;
    v->thread.join();
    delete v;
}

// ``patience``: milisegundos antes de anular la lectura. 0: sin límite.
static bool read_at(const File& f, int64_t offset, int64_t size, uint8_t* target, void* event, int patience = 0) {
    int64_t need = size, room = (size + 4095) / 4096 * 4096;
#ifdef _WIN32
    OVERLAPPED o = {};
    o.Offset = (DWORD)offset;
    o.OffsetHigh = (DWORD)(offset >> 32);
    o.hEvent = (HANDLE)event;
    DWORD got = 0;
    if (!ReadFile(f.handle, target, (DWORD)room, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) return false;
    if (patience && WaitForSingleObject(o.hEvent, patience) == WAIT_TIMEOUT) {
        CancelIoEx(f.handle, &o);
        GetOverlappedResult(f.handle, &o, &got, TRUE);  // hasta aquí el disco aún podría escribir en la memoria
        return false;
    }
    return GetOverlappedResult(f.handle, &o, &got, TRUE) && (int64_t)got >= need;
#else
    (void)patience;
    int64_t done = 0;
    while (done < need) {
        ssize_t got = pread(f.handle, target + done, room - done, offset + done);
        if (got <= 0) return false;
        done += got;
    }
    return true;
#endif
}

// Siguiente lectura para un disco. El segundo solo puede atender lo que tiene copiado, así que el primero
// empieza por lo que solo tiene él. No hay reparto previo: cada trozo lo toma el disco que queda libre.
static Request* next_read(Engine* e, bool second) {
    if (second && e->twin_off) return nullptr;
    for (auto& q : e->queue) {
        auto chosen = q.end();
        for (auto it = q.begin(); it != q.end(); ++it) {
            bool both = (*it)->twin >= 0;
            if (both == second) {
                chosen = it;
                break;
            }
            if (!second && chosen == q.end()) chosen = it;
            if (!second && (e->extents.empty() || e->twin_off)) break;
        }
        if (chosen != q.end()) {
            Request* r = *chosen;
            q.erase(chosen);
            return r;
        }
    }
    return nullptr;
}

static void reader(Engine* e, bool second) {
    void* event = nullptr;
#ifdef _WIN32
    event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif
    Guard g(e->mu);
    while (true) {
        Request* r = nullptr;
        e->disk.wait(g, [&] { return e->closed || (r = next_read(e, second)); });
        if (e->closed) break;
        if (r->state != WAITING) continue;  // ya tomada con más prioridad
        r->state = RUNNING;
        File f = e->files[r->file], copy = second ? e->files[r->twin] : f;
        bool forced = e->fail_after >= 0 && e->fail_after-- == 0;
        g.unlock();
        int64_t t = now();
        bool ok = !forced && read_at(copy, second ? r->twin_offset : r->offset, r->size, r->target, event, second ? 1500 : 0);
        bool own = second && ok;
        if (second && !ok && !forced) ok = read_at(f, r->offset, r->size, r->target, event);  // la copia ya no está: vale el original
        t = now() - t;
        g.lock();
        e->read_ns += t;
        e->bytes += r->size;
        if (ok) e->pace[second] += (t - e->pace[second]) / 16;
        if (second) {
            // Un segundo disco que no responde, o que tarda diez veces más, no ayuda: hace esperar.
            if (!own && !forced) e->twin_off = true;
            if (++e->twin_reads > 200 && e->pace[1] > 10 * e->pace[0] && e->pace[1] > 20000000) e->twin_off = true;
            if (e->twin_off) e->disk.notify_all();
        }
        if (own) e->twin_bytes += r->size;
        r->state = DONE;
        if (!ok) r->ticket->failed = true;
        if (--r->ticket->left[r->half] == 0) {
            e->pulse++;
            e->compute.notify_all();
        }
        if (!r->ticket->left[r->half]) e->finished.notify_all();
    }
#ifdef _WIN32
    CloseHandle((HANDLE)event);
#endif
}

// Ocho productos escalares de una consulta con ocho claves seguidas.
static inline __m256 dot8(const float* q, const float* k, ptrdiff_t d) {
    __m256 s[8];
    for (int i = 0; i < 8; i++) s[i] = _mm256_setzero_ps();
    for (ptrdiff_t c = 0; c < d; c += 8) {
        __m256 v = _mm256_loadu_ps(q + c);
        for (int i = 0; i < 8; i++) s[i] = _mm256_fmadd_ps(v, _mm256_loadu_ps(k + i * d + c), s[i]);
    }
    return sum8(s);
}

// De parecidos a proporciones, con el sumidero como uno más.
static void soften(float* row, ptrdiff_t from, ptrdiff_t to, float sink, float scale) {
    alignas(32) float tail[8];
    float peak = sink;
    for (ptrdiff_t t = from; t < to; t++) {
        row[t] *= scale;
        if (row[t] > peak) peak = row[t];
    }
    const __m256 high = _mm256_set1_ps(peak);
    __m256 sum = _mm256_setzero_ps();
    ptrdiff_t t = from;
    for (; t + 8 <= to; t += 8) {
        __m256 v = exp8(_mm256_sub_ps(_mm256_loadu_ps(row + t), high));
        _mm256_storeu_ps(row + t, v);
        sum = _mm256_add_ps(sum, v);
    }
    float total = hsum(sum);
    for (ptrdiff_t i = 0; i < 8; i++) tail[i] = t + i < to ? row[t + i] - peak : -87.0f;
    tail[to - t] = sink - peak;  // to - t < 8
    _mm256_store_ps(tail, exp8(_mm256_load_ps(tail)));
    for (ptrdiff_t i = 0; i <= to - t; i++) total += tail[i];
    for (ptrdiff_t i = 0; t + i < to; i++) row[t + i] = tail[i];
    const __m256 inverse = _mm256_set1_ps(1.0f / total);
    for (t = from; t + 8 <= to; t += 8) _mm256_storeu_ps(row + t, _mm256_mul_ps(_mm256_loadu_ps(row + t), inverse));
    for (; t < to; t++) row[t] *= 1.0f / total;
}

// Tokens [first, last) de un grupo. Recorre las claves por bloques que caben en la caché L1.
static void attend(const Attend& a, ptrdiff_t group, ptrdiff_t first, ptrdiff_t last) {
    const ptrdiff_t each = a.heads / a.groups, d = a.d, BLOCK = 64;
    const float *K = a.keys + group * a.room * d, *V = a.values + group * a.room * d;
    ptrdiff_t top = a.start + last;                                                      // primera clave que nadie ve
    ptrdiff_t low = a.window && a.start + first + 1 > a.window ? a.start + first + 1 - a.window : 0;
    ptrdiff_t wide = (top - low + 7) / 8 * 8, count = (last - first) * each;
    float* score = (float*)_mm_malloc(count * wide * sizeof(float), 32);
    auto range = [&](ptrdiff_t i, ptrdiff_t& from, ptrdiff_t& to) {
        to = a.start + i + 1;
        from = a.window && to > a.window ? to - a.window : 0;
    };
    auto query = [&](ptrdiff_t c) { return a.q + ((first + c / each) * a.heads + group * each + c % each) * d; };
    for (ptrdiff_t b = low; b < top; b += BLOCK)
        for (ptrdiff_t c = 0; c < count; c++) {
            ptrdiff_t from, to;
            range(first + c / each, from, to);
            const float* q = query(c);
            float* row = score + c * wide - low;
            ptrdiff_t end = b + BLOCK < top ? b + BLOCK : top, t = b;
            if (b >= to || end <= from) continue;
            for (; t + 8 <= end; t += 8) _mm256_storeu_ps(row + t, dot8(q, K + t * d, d));
            for (; t < end; t++) {
                __m256 s = _mm256_setzero_ps();
                for (ptrdiff_t j = 0; j < d; j += 8)
                    s = _mm256_fmadd_ps(_mm256_loadu_ps(q + j), _mm256_loadu_ps(K + t * d + j), s);
                row[t] = hsum(s);
            }
        }
    for (ptrdiff_t c = 0; c < count; c++) {
        ptrdiff_t from, to;
        range(first + c / each, from, to);
        soften(score + c * wide - low, from, to, a.sinks[group * each + c % each], a.scale);
    }
    for (ptrdiff_t c = 0; c < count; c++) {
        float* o = a.out + ((first + c / each) * a.heads + group * each + c % each) * d;
        for (ptrdiff_t j = 0; j < d; j++) o[j] = 0;
    }
    for (ptrdiff_t b = low; b < top; b += BLOCK)
        for (ptrdiff_t c = 0; c < count; c++) {
            ptrdiff_t from, to;
            range(first + c / each, from, to);
            if (from < b) from = b;
            if (to > b + BLOCK) to = b + BLOCK;
            const float* row = score + c * wide - low;
            float* o = a.out + ((first + c / each) * a.heads + group * each + c % each) * d;
            for (ptrdiff_t j = 0; from < to && j < d; j += 8) {
                __m256 s = _mm256_loadu_ps(o + j);
                for (ptrdiff_t t = from; t < to; t++)
                    s = _mm256_fmadd_ps(_mm256_set1_ps(row[t]), _mm256_loadu_ps(V + t * d + j), s);
                _mm256_storeu_ps(o + j, s);
            }
        }
    _mm_free(score);
}

// Calcula un trozo de los productos compartidos o de la atención. Devuelve si había alguno.
static bool shared_piece(Engine* e, Guard& g) {
    for (Dense* d : e->dense)
        if (d->next < d->rows) {
            ptrdiff_t a = d->next, step = d->rows / 32 + 1 < 64 ? 64 : d->rows / 32 + 1;
            ptrdiff_t b = a + step < d->rows ? a + step : d->rows;
            d->next = b;
            g.unlock();
            if (d->brief) brief_rows(d->small, d->brief, d->cols, a, b, d->sums);
            else if (d->kind == 2) q4(d->x, d->n, (const uint8_t*)d->w, d->cols, d->rows, a, b, d->y);
            else if (d->kind == 8 || d->kind == 12 || d->kind == 13) k_many(d->kind, d->x, d->n, (const uint8_t*)d->w, d->cols, d->rows, a, b, d->y);
            else if (d->kind == 14) q6(d->x, d->n, (const uint8_t*)d->w, d->cols, d->rows, a, b, d->y);
            else kibo_bf16(d->x, d->n, d->w, d->rows, d->cols, a, b, d->y);
            g.lock();
            if ((d->left -= b - a) == 0) e->finished.notify_all();
            return true;
        }
    if (Many* m = e->many; m && m->next < m->total) {
        ptrdiff_t i = m->next++, blocks = m->total / m->a->groups, first = i % blocks * m->step;
        g.unlock();
        attend(*m->a, i / blocks, first, first + m->step < m->a->n ? first + m->step : m->a->n);
        g.lock();
        if (--m->left == 0) e->finished.notify_all();
        return true;
    }
    return false;
}

static bool team_piece(Engine* e) {
    Team& t = e->team;
    uint64_t w = t.word.load(std::memory_order_acquire);
    do {
        if ((w & 0xffff) >= (w >> 16 & 0xffff)) return false;
    } while (!t.word.compare_exchange_weak(w, w + 1, std::memory_order_acq_rel, std::memory_order_acquire));
    int64_t start = now();
    t.task(t.arg, w & 0xffff);
    t.ns.fetch_add(now() - start, std::memory_order_relaxed);
    t.left.fetch_sub(1, std::memory_order_acq_rel);
    return true;
}

// Quien llama también calcula. ``total`` es menor que 65.536.
static void together(Engine* e, ptrdiff_t total, void (*task)(void*, ptrdiff_t), void* arg) {
    Team& t = e->team;
    if (total <= 0) return;
    t.task = task, t.arg = arg;
    t.left.store(total);
    t.word.store(((t.word.load() >> 32) + 1) << 32 | (uint64_t)total << 16);
    if (e->asleep.load()) {
        Guard g(e->mu);
        e->compute.notify_all();
    }
    while (team_piece(e)) {}
    for (int spins = 0; t.left.load(std::memory_order_acquire); spins++) {
        _mm_pause();
        if (spins > 20000) std::this_thread::yield();
    }
}

// ``helper``: participa en los repartos de un token. Uno se queda fuera porque su puesto lo ocupa quien llama.
static void worker(Engine* e, bool helper) {
    Guard g(e->mu);
    bool looked = false;
    while (true) {
        if (e->closed) return;
        if (shared_piece(e, g)) {
            looked = false;
            continue;
        }
        Work* w = nullptr;
        for (Work* c : e->works)
            if (c->next < c->rows && (c->phase == 2 || !c->job.ticket || !c->job.ticket->left[c->phase])) {
                w = c;
                break;
            }
        if (!w) {
            // Entre dos pasos de un token pasan microsegundos: mirar un momento evita dormir y despertar cada vez.
            // Después se vuelve a buscar con el cerrojo puesto, y solo entonces se duerme: ningún aviso se pierde.
            if (!looked) {
                looked = true;
                const uint32_t seen = e->pulse.load(std::memory_order_relaxed);
                int64_t until = now() + 200000;
                g.unlock();
                while (e->pulse.load(std::memory_order_acquire) == seen && now() < until) {
                    if (helper && team_piece(e)) {
                        while (team_piece(e)) {}
                        until = now() + 200000;
                    }
                    for (int i = 0; i < 16; i++) _mm_pause();
                }
                g.lock();
                continue;
            }
            looked = false;
            e->asleep++;
            if (!helper || !e->team.ready()) e->compute.wait(g);
            e->asleep--;
            continue;
        }
        looked = false;
        const Job& j = w->job;
        bool failed = j.ticket && j.ticket->failed;
        ptrdiff_t a = w->next, step = failed ? w->rows : 360, b = a + step < w->rows ? a + step : w->rows;
        w->next = b;
        int phase = w->phase;
        g.unlock();
        int64_t t = now();
        const int form = (int)(j.kind & 255);
        if (phase == 2) {
            if (!failed) w->prepare();
        } else if (!failed && form >= 5) {
            const int gate = j.kind >> 8 & 255, up = j.kind >> 16 & 255, down = j.kind >> 24 & 255;
            const bool brief = form == 6 && j.n == 1;
            auto part = [&](int kind, const float* x, const uint8_t* m, ptrdiff_t cols, ptrdiff_t from, ptrdiff_t to, float* y) {
                if (form == 7) whole_many(kind, w->panels, j.n, m, cols, w->rows, from, to, y);
                else if (brief) any_short(kind, w->brief, m, cols, from, to, y);
                else k_many(kind, x, j.n, m, cols, w->rows, from, to, y);
            };
            if (phase == 1) part(down, w->mid.data(), j.down_blocks, j.inner, a, b, j.out);
            if (phase == 0 && a < j.inner) part(gate, j.x, j.up_blocks, j.hidden, a, b < j.inner ? b : j.inner, w->wide.data());
            if (phase == 0 && b > j.inner) part(up, j.x, j.up_scales, j.hidden, a > j.inner ? a - j.inner : 0, b - j.inner, w->wide.data() + j.inner);
        } else if (!failed && j.kind == 1) {
            if (phase == 1)
                bf16_many(w->mid.data(), j.n, (const uint16_t*)j.down_blocks, j.inner, w->rows, a, b, j.out);
            if (phase == 0 && a < j.inner)
                bf16_many(j.x, j.n, (const uint16_t*)j.up_blocks, j.hidden, w->rows, a, b < j.inner ? b : j.inner, w->wide.data());
            if (phase == 0 && b > j.inner)
                bf16_many(j.x, j.n, (const uint16_t*)j.up_scales, j.hidden, w->rows, a > j.inner ? a - j.inner : 0, b - j.inner,
                          w->wide.data() + j.inner);
        } else if (!failed && j.kind == 3 && j.n == 1) {
            if (phase == 0) q4_short(w->brief, j.up_blocks, j.hidden, a, b, w->wide.data());
            else q4_short(w->brief, j.up_scales, j.inner, a, b, j.out);
        } else if (!failed && j.kind >= 2) {
            if (phase == 0) q4(j.x, j.n, j.up_blocks, j.hidden, w->rows, a, b, w->wide.data());
            else q4(w->mid.data(), j.n, j.up_scales, j.inner, w->rows, a, b, j.out);
        } else if (!failed) {
            if (phase == 0)
                mxfp4(j.x, j.n, j.up_blocks, j.up_scales, j.up_bias, w->rows, j.hidden / 32, w->wide.data(), a, b);
            else
                mxfp4(w->mid.data(), j.n, j.down_blocks, j.down_scales, j.down_bias, w->rows, j.inner / 32, j.out, a, b);
        }
        t = now() - t;
        g.lock();
        e->compute_ns += t;
        if ((w->left -= b - a) > 0) continue;
        if (phase == 2 && !failed) {
            w->begin();
            e->pulse++;
            e->compute.notify_all();
            continue;
        }
        if (phase == 0 && !(j.ticket && j.ticket->failed)) {
            g.unlock();
            for (ptrdiff_t i = 0; i < j.n; i++) {
                const float* wide = w->wide.data() + i * 2 * j.inner;
                if (j.kind == 1 || form >= 5) kibo_silu(wide, wide + j.inner, j.inner, w->mid.data() + i * j.inner);
                else if (j.kind >= 2) kibo_gelu(wide, wide + j.inner, j.inner, w->mid.data() + i * j.inner);
                else kibo_gate(wide, j.inner, w->mid.data() + i * j.inner);
            }
            if ((j.kind == 3 || form == 6) && j.n == 1) w->brief.fill(w->mid.data(), j.inner);
            if (form == 7) w->panels.fill(w->mid.data(), j.n, j.inner);
            g.lock();
            w->phase = 1;
            w->next = 0;
            w->rows = w->left = j.hidden;
            e->pulse++;
            e->compute.notify_all();
            continue;
        }
        for (auto it = e->works.begin(); it != e->works.end(); ++it)
            if (*it == w) {
                e->works.erase(it);
                break;
            }
        e->ready.push_back(j.ticket && j.ticket->failed ? ~j.id : j.id);
        if (e->spare.size() < 16 && w->input.capacity() + w->wide.capacity() < (1 << 20)) e->spare.push_back(w);  // como mucho, unos 100 MB entre todos
        else delete w;
        e->finished.notify_all();
    }
}

API Engine* kibo_open(int readers, int workers) {
    Engine* e = new Engine();
    for (int i = 0; i < readers; i++) e->threads.emplace_back(reader, e, false);
    for (int i = 0; i < workers; i++) e->threads.emplace_back(worker, e, i > 0);
    return e;
}

// Devuelve el número del archivo, o -1.
#ifdef _WIN32
API int kibo_file(Engine* e, const wchar_t* path) {
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
#else
API int kibo_file(Engine* e, const char* path) {
    int h = open(path, O_RDONLY | O_CLOEXEC);
    if (h < 0) return -1;
#endif
    Guard g(e->mu);
    e->files.push_back(File{h});
    return (int)e->files.size() - 1;
}

API Ticket* kibo_read(Engine* e, int count, const int* file, const int* half, const int64_t* offset, const int64_t* size,
                      uint8_t* const* target, int priority) {
    Ticket* t = new Ticket();
    t->left[0] = t->left[1] = 0;
    t->failed = t->cancelled = false;
    t->requests.resize(count);
    Guard g(e->mu);
    for (int i = 0; i < count; i++) {
        t->requests[i] = Request{t, file[i], half[i], WAITING, offset[i], size[i], target[i]};
        t->left[half[i]]++;
        e->queue[priority].push_back(&t->requests[i]);
    }
    e->disk.notify_all();
    return t;
}

// Lee ``parts`` matrices seguidas en trozos. Las dos primeras forman la primera mitad del experto, salvo si solo hay dos.
API Ticket* kibo_load(Engine* e, int parts, const int* file, const int64_t* offset, const int64_t* size, const int64_t* target,
                      int64_t chunk, int priority) {
    Ticket* t = new Ticket();
    t->left[0] = t->left[1] = 0;
    t->failed = t->cancelled = false;
    for (int j = 0; j < parts; j++) {
        int64_t skip = offset[j] % 4096, need = skip + size[j];
        for (int64_t a = 0; a < need; a += chunk) {
            int half = parts == 2 ? j : j < 2 ? 0 : 1;
            t->requests.push_back(Request{t, file[j], half, WAITING, offset[j] - skip + a, need - a < chunk ? need - a : chunk, (uint8_t*)target[j] + a});
            t->left[half]++;
        }
    }
    Guard g(e->mu);
    for (Request& r : t->requests) {
        auto it = std::upper_bound(e->extents.begin(), e->extents.end(), r, [](const Request& a, const Extent& b) {
            return a.file < b.file || (a.file == b.file && a.offset < b.from);
        });
        if (it == e->extents.begin()) continue;
        --it;
        if (it->file == r.file && r.offset + r.size <= it->from + it->size) r.twin = it->twin, r.twin_offset = it->to + (r.offset - it->from);
    }
    for (Request& r : t->requests) e->queue[priority].push_back(&r);
    e->disk.notify_all();
    return t;
}

// 0: en curso. 1: completa. 2: falló. 3: anulada.
static int state_of(const Ticket* t) {
    if (t->left[0] || t->left[1]) return 0;
    return t->cancelled ? 3 : t->failed ? 2 : 1;
}

// Registra zonas de ``file`` que también están en ``twin``, un archivo de otro disco, y le asigna sus propios lectores.
API void kibo_twin(Engine* e, int readers, int count, const int* file, const int* twin, const int64_t* from, const int64_t* size,
                   const int64_t* to) {
    Guard g(e->mu);
    if (e->extents.empty())
        for (int i = 0; i < readers; i++) e->threads.emplace_back(reader, e, true);
    for (int i = 0; i < count; i++) e->extents.push_back(Extent{file[i], twin[i], from[i], size[i], to[i]});
    std::sort(e->extents.begin(), e->extents.end(),
              [](const Extent& a, const Extent& b) { return a.file < b.file || (a.file == b.file && a.from < b.from); });
}

API int kibo_twin_off(Engine* e) { return e->twin_off; }
API int64_t kibo_twin_bytes(Engine* e) {
    Guard g(e->mu);
    return e->twin_bytes;
}

API int kibo_state(Engine* e, Ticket* t) {
    Guard g(e->mu);
    return state_of(t);
}

API int kibo_wait(Engine* e, Ticket* t) {
    Guard g(e->mu);
    e->finished.wait(g, [&] { return state_of(t) != 0; });
    return state_of(t);
}

// Pasa a la cola urgente lo que aún no ha empezado.
API void kibo_raise(Engine* e, Ticket* t) {
    Guard g(e->mu);
    auto& slow = e->queue[1];
    for (auto it = slow.begin(); it != slow.end();)
        if ((*it)->ticket == t) {
            e->queue[0].push_back(*it);
            it = slow.erase(it);
        } else
            ++it;
    e->disk.notify_all();
}

// Anula los trozos que no han empezado. Devuelve si anuló alguno.
API int kibo_cancel(Engine* e, Ticket* t) {
    Guard g(e->mu);
    for (auto& q : e->queue)
        for (auto it = q.begin(); it != q.end();)
            if ((*it)->ticket == t) {
                (*it)->state = CANCELLED;
                t->left[(*it)->half]--;
                t->cancelled = true;
                it = q.erase(it);
            } else
                ++it;
    if (t->cancelled) e->finished.notify_all();
    return t->cancelled;
}

// Solo cuando kibo_state ya no es 0 y ningún cálculo la usa.
API void kibo_forget(Engine* e, Ticket* t) {
    Guard g(e->mu);
    delete t;
}

API void kibo_add(float* out, ptrdiff_t h, const int64_t* tokens, const float* weight, const float* result, ptrdiff_t n);

API void kibo_start(Engine* e, const Job* job) {
    Work* w = nullptr;
    {
        Guard g(e->mu);
        if (!e->spare.empty()) w = e->spare.back(), e->spare.pop_back();
    }
    if (!w) w = new Work();
    w->job = *job;
    if (job->pick) w->phase = 2, w->next = 0, w->rows = w->left = 1;
    else w->prepare(), w->begin();
    Guard g(e->mu);
    e->works.push_back(w);
    e->pulse++;
    e->compute.notify_all();
}

// Espera a que termine algún experto y devuelve los terminados. Un fallo llega como ~id.
API int kibo_collect(Engine* e, int64_t* ids, int room) {
    Guard g(e->mu);
    e->finished.wait(g, [&] { return !e->ready.empty(); });
    int n = 0;
    while (n < room && !e->ready.empty()) {
        ids[n++] = e->ready.front();
        e->ready.pop_front();
    }
    return n;
}

// Filas de varias matrices repartidas en trozos de unos 128 KB.
struct Pieces {
    struct One {
        const Short* x;
        const uint8_t* w;
        ptrdiff_t cols, a, b;
        float* y;
        int kind;
    };
    std::vector<One> all;
    void add(const Short* x, const uint8_t* w, ptrdiff_t cols, ptrdiff_t rows, float* y, int kind) {
        ptrdiff_t bytes = kind >= 8 ? cols / 256 * k_bytes(kind) : cols / 32 * 18, step = 131072 / bytes < 8 ? 8 : 131072 / bytes;
        if (step < rows / 2000) step = rows / 2000;
        for (ptrdiff_t a = 0; a < rows; a += step) all.push_back(One{x, w, cols, a, a + step < rows ? a + step : rows, y, kind});
    }
    static void piece(void* arg, ptrdiff_t i) {
        const One& o = ((Pieces*)arg)->all[i];
        any_short(o.kind, *o.x, o.w, o.cols, o.a, o.b, o.y);
    }
    void run(Engine* e) {
        together(e, (ptrdiff_t)all.size(), piece, this);
        all.clear();
    }
};

// ----- Una capa de Gemma 4 para un solo token ------------------------------------------------
// Todo menos decidir qué expertos hay que leer, que ocurre entre las dos mitades.
struct Layer {
    float* x;  // estado del token: entra y sale
    const uint8_t *q, *k, *v, *o, *gate, *up, *down;  // Q4_0; v nulo si coincide con k
    const float *attn_norm, *q_norm, *k_norm, *post_attention, *ffn_norm, *post1, *pre2, *post2, *post, *router, *next, *each;
    float *keys, *values;
    const float *cos, *sin, *sinks;
    float *mix, *guess;  // salidas: entrada de los expertos y preferencias del selector siguiente
    int64_t* ids;        // salida: expertos elegidos, de menor a mayor
    float* weight;       // salida: su peso en la suma
    int64_t h, heads, groups, d, room, at, window, dense, inner, experts, top;
    float eps, scale;
    uint64_t g_ask, g_o, g_gate, g_down, g_norms, g_keys, g_values;  // lo mismo en la tarjeta
    int64_t ring, pos;  // sitios de su memoria y posición del token
    struct Board* board;  // nulo: todo en la CPU
    // Con ``form`` distinto de cero la capa es la corriente: sin parte densa ni normalizaciones añadidas, con SiLU y tres matrices
    // por experto. En ella ffn_norm normaliza la entrada de los expertos y next_norm la del selector siguiente.
    int64_t form, ask_form;   // formatos de compuerta, valor y salida, y de q, k, v y o: un byte cada uno
    const float* next_norm;
    const uint8_t* const* third;  // la matriz de valor de cada experto
    // Un experto fijo, que atiende a todas las palabras y vive en la tarjeta: su peso sale de ``share``. Nulo: no hay, o no está allí.
    const float* share;
    uint64_t g_fixed;
    int64_t fixed_form;
};

// Una tarjeta NVIDIA preparada por gemma_gpu.py: funciones del controlador, núcleos y zonas de trabajo.
struct Board {
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    int (*upload)(uint64_t, const void*, size_t);
    int (*download)(void*, uint64_t, size_t);
    int (*query)(void*);
    int (*current)(void*);
    void* context;
    void *flip, *flat4, *flat6, *gelu, *heads, *keep, *score, *peak, *soft, *blend, *shrink, *crowd, *narrow, *fill;
    uint64_t x, raw, turn, asks, scores, top, second, mixed, back, wide, mid, out, table, logits;
    uint64_t ints, units, wides, mints, munits;  // expertos que viven en la tarjeta
    int64_t rows, ns, broken;
    Vigil* vigil;  // nulo: la tarjeta se deja dormir
    void *crowdk, *narrowk;  // expertos GGUF de formatos K: quant_gpu.py
    uint64_t msums;
    void work(int change) { if (vigil) vigil->busy += change; }

    // Los argumentos van tal cual: direcciones de 64 bits, enteros o decimales de 32.
    template <class... A>
    void run(void* kernel, int64_t threads, A... a) {
        if (broken) return;
        void* all[] = {(void*)&a...};
        broken = launch(kernel, (unsigned)((threads + 127) / 128), 1, 1, 128, 1, 1, 0, nullptr, all, nullptr);
    }
    void send(uint64_t to, const float* from, ptrdiff_t n) {
        if (!broken) broken = upload(to, from, n * 4);
    }
    // Espera a todo lo pedido. Devuelve si salió bien.
    bool fetch(float* to, uint64_t from, ptrdiff_t n) {
        if (!broken) broken = download(to, from, n * 4);
        return !broken;
    }
};

struct Bench {
    struct Item {
        Short in, mid;
        std::vector<float> wide, half, out;
        const uint8_t *up, *down;
        Ticket* ticket;
        ptrdiff_t inner;
        int phase;
    };
    std::vector<Item> items;
    std::vector<float> a, q, k, v, o, half, logits, sent;
    Short brief, second;
    Pieces pieces;
    int64_t ns[6] = {};  // atención, elección, espera del disco, cálculo, espera de la tarjeta y suma
};

static void drop(Bench* b) {
    if (!b) return;
    for (auto& i : b->items) i.in.release(), i.mid.release();
    b->brief.release(), b->second.release();
    delete b;
}

static Bench& bench(Engine* e) {
    if (!e->bench) e->bench = new Bench();
    return *e->bench;
}

// out = x / raíz(media de x² + eps) * w. Múltiplo de 8.
static void rms(const float* x, ptrdiff_t n, float eps, const float* w, float* out) {
    __m256 s = _mm256_setzero_ps();
    for (ptrdiff_t i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i), s);
    const __m256 f = _mm256_set1_ps(1 / std::sqrt(hsum(s) / n + eps));
    for (ptrdiff_t i = 0; i < n; i += 8) {
        __m256 y = _mm256_mul_ps(_mm256_loadu_ps(x + i), f);
        _mm256_storeu_ps(out + i, w ? _mm256_mul_ps(y, _mm256_loadu_ps(w + i)) : y);
    }
}

static void spin(float* x, ptrdiff_t d, const float* cos, const float* sin) {
    for (ptrdiff_t i = 0; i < d / 2; i++) {
        float a = x[i], b = x[i + d / 2];
        x[i] = a * cos[i] - b * sin[i];
        x[i + d / 2] = b * cos[i] + a * sin[i];
    }
}

struct Route {
    const float *x, *w;
    float* y;
    ptrdiff_t h;
    static void piece(void* arg, ptrdiff_t i) {
        const Route& r = *(const Route*)arg;
        const float* w = r.w + i * r.h;
        __m256 s = _mm256_setzero_ps(), t = s;
        ptrdiff_t j = 0;
        for (; j + 16 <= r.h; j += 16) {
            s = _mm256_fmadd_ps(_mm256_loadu_ps(r.x + j), _mm256_loadu_ps(w + j), s);
            t = _mm256_fmadd_ps(_mm256_loadu_ps(r.x + j + 8), _mm256_loadu_ps(w + j + 8), t);
        }
        for (; j < r.h; j += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(r.x + j), _mm256_loadu_ps(w + j), s);
        r.y[i] = hsum(_mm256_add_ps(s, t));
    }
};

// Atención en la tarjeta. Deja la salida en b.v y las claves y los valores nuevos en la RAM. Si falla no cambia nada.
static bool board_attention(const Layer& l, Bench& b) {
    Board& g = *l.board;
    const int h = (int)l.h, d = (int)l.d, heads = (int)l.heads, groups = (int)l.groups, wide = heads * d, narrow = groups * d;
    const int ring = (int)l.ring, at = (int)(l.pos % l.ring), seen = l.pos + 1 < l.ring ? (int)l.pos + 1 : ring, same = l.v ? 0 : 1;
    const int rows = wide + narrow * (l.v ? 2 : 1), each = h / 32, back = wide / 32;
    g.work(1);  // hasta que kibo_layer_end recoja lo último
    if (g.broken || (g.broken = g.current(g.context))) return false;
    const int64_t start = now();
    b.half.resize(d), b.v.resize(h + 2 * narrow);
    std::copy(l.cos, l.cos + d / 2, b.half.data()), std::copy(l.sin, l.sin + d / 2, b.half.data() + d / 2);
    g.send(g.x, b.a.data(), h);
    g.send(g.turn, b.half.data(), d);
    g.run(g.flat4, rows, g.x, l.g_ask, g.raw, rows, each);
    g.run(g.heads, heads + 2 * groups, g.raw, l.g_norms, g.turn, g.asks, l.g_keys, l.g_values, g.back + 4ull * h, heads, groups, d, ring, at,
          same, l.eps);
    g.run(g.score, (int64_t)heads * seen, g.asks, l.g_keys, g.scores, heads, groups, d, ring, seen);
    uint64_t from = g.scores, to = g.top;
    for (int left = seen;; from = to, to = to == g.top ? g.second : g.top) {
        int parts = (left + 31) / 32;
        g.run(g.peak, heads * parts, from, to, heads, left);
        if ((left = parts) == 1) break;
    }
    g.run(g.soft, (int64_t)heads * seen, g.scores, to, heads, seen);
    g.run(g.blend, wide, g.scores, l.g_values, g.mixed, heads, groups, d, ring, seen);
    g.run(g.flat4, h, g.mixed, l.g_o, g.back, h, back);
    if (!g.fetch(b.v.data(), g.back, h + 2 * narrow)) return false;
    for (int i = 0; i < groups; i++) {
        const float* from = b.v.data() + h + i * d;
        std::copy(from, from + d, l.keys + (i * l.room + l.at) * d);
        std::copy(from + narrow, from + narrow + d, l.values + (i * l.room + l.at) * d);
    }
    g.ns += now() - start;
    return true;
}

// Los pronósticos de Lookahead, en cache.py. ``best`` y ``bins`` reciben los candidatos que faltan, con su confianza primero.
// Devuelve cuántos son. ``want``: los que conviene pedir ya, con -1 detrás del último.
API int kibo_guess(const float* logits, int n, int top, const uint8_t* here, int bands, const double* seen, const double* right, double limit, int64_t* best,
                   int64_t* bins, int64_t* want) {
    const int width = 2 * top < n ? 2 * top : n;
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + width, order.end(), [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
    const float cut = (logits[order[top - 1]] + logits[order[top < width ? top : width - 1]]) / 2;
    int count = 0, asked = 0;
    for (int i = 0; i < width; i++) {
        const int e = order[i];
        if (here && here[e]) continue;
        const float place = (logits[e] - cut) * 2 + (float)(bands / 2);
        const int bin = place <= 0 ? 0 : place >= (float)(bands - 1) ? bands - 1 : (int)place;
        best[count] = e, bins[count++] = bin;
        if (right[bin] / seen[bin] > limit) want[asked++] = e;
    }
    want[asked] = -1;
    return count;
}
API void kibo_learn(const int64_t* best, const int64_t* bins, int count, const int64_t* chosen, int top, double* seen, double* right) {
    for (int i = 0; i < count; i++) {
        seen[bins[i]] += 1;
        for (int j = 0; j < top; j++)
            if (chosen[j] == best[i]) {
                right[bins[i]] += 1;
                break;
            }
    }
}

// Cuánto pesa el experto fijo en una palabra.
API float kibo_share(const float* x, const float* w, ptrdiff_t h) {
    float y;
    Route r{x, w, &y, h};
    Route::piece(&r, 0);
    return 1 / (1 + std::exp(-y));
}

// Preferencias del selector para varios tokens. Con uno solo da lo mismo que ``route``.
struct Routes {
    Route r;
    ptrdiff_t n, rows;
    static void piece(void* arg, ptrdiff_t part) {
        const Routes& p = *(const Routes*)arg;
        for (ptrdiff_t i = 0; i < p.rows; i++)  // cada fila se trae de la RAM una vez para los ocho tokens
            for (ptrdiff_t t = part * 8; t < p.n && t < part * 8 + 8; t++) {
                Route one{p.r.x + t * p.r.h, p.r.w, p.r.y + t * p.rows, p.r.h};
                Route::piece(&one, i);
            }
    }
};
API void kibo_routes(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t h, const float* w, ptrdiff_t rows, float* y) {
    Routes p{{x, w, y, h}, n, rows};
    together(e, (n + 7) / 8, Routes::piece, &p);
}

// Los ``top`` expertos preferidos de cada token, de menor a mayor, y su parte de la suma.
struct Picks {
    const float* logits;
    ptrdiff_t n, experts, top;
    int64_t* ids;
    float* share;
    static void piece(void* arg, ptrdiff_t part) {
        const Picks& p = *(const Picks*)arg;
        std::vector<int> order(p.experts);
        for (ptrdiff_t t = part * 16; t < p.n && t < part * 16 + 16; t++) {
            const float* y = p.logits + t * p.experts;
            int64_t* ids = p.ids + t * p.top;
            for (int i = 0; i < p.experts; i++) order[i] = i;
            std::partial_sort(order.begin(), order.begin() + p.top, order.end(), [&](int a, int b) { return y[a] > y[b] || (y[a] == y[b] && a < b); });
            const float peak = y[order[0]];
            std::sort(order.begin(), order.begin() + p.top);
            float total = 0;
            for (ptrdiff_t i = 0; i < p.top; i++) ids[i] = order[i], total += p.share[t * p.top + i] = std::exp(y[order[i]] - peak);
            for (ptrdiff_t i = 0; i < p.top; i++) p.share[t * p.top + i] /= total;
        }
    }
};
API void kibo_picks(Engine* e, const float* logits, ptrdiff_t n, ptrdiff_t experts, ptrdiff_t top, int64_t* ids, float* share) {
    Picks p{logits, n, experts, top, ids, share};
    together(e, (n + 15) / 16, Picks::piece, &p);
}

// Suma la atención, que viene en b.a, y elige los expertos.
static void route(Engine* e, const Layer& l, Bench& b) {
    const ptrdiff_t h = l.h;
    for (ptrdiff_t i = 0; i < h; i++) l.x[i] += b.a[i];
    if (Board* g = l.board; g && !g->broken && !l.form) {  // la parte densa se calcula allí mientras tanto
        rms(l.x, h, l.eps, l.ffn_norm, b.a.data());
        const int groups = (int)h / 32, dense = (int)l.dense, down = dense / 32;
        g->send(g->x, b.a.data(), h);
        g->run(g->flat4, 2 * dense, g->x, l.g_gate, g->wide, 2 * dense, groups);
        g->run(g->gelu, dense, g->wide, g->mid, dense, dense);
        g->run(g->flat4, h, g->mid, l.g_down, g->out, (int)h, down);
        if (!g->broken) g->query(nullptr);  // para que empiece ya
    }
    rms(l.x, h, l.eps, l.form ? l.ffn_norm : nullptr, b.a.data());
    Route r{b.a.data(), l.router, b.logits.data(), h};
    together(e, l.experts, Route::piece, &r);
    if (l.next) {
        if (l.form) rms(l.x, h, l.eps, l.next_norm, b.a.data());
        r.w = l.next, r.y = l.guess;
        together(e, l.experts, Route::piece, &r);
    }
    float peak = b.logits[0], total = 0, kept = 0;
    for (float y : b.logits) peak = y > peak ? y : peak;
    for (float& y : b.logits) total += y = std::exp(y - peak);
    for (ptrdiff_t i = 0; i < l.top; i++) {
        ptrdiff_t best = -1;
        for (ptrdiff_t j = 0; j < l.experts; j++) {
            bool used = false;
            for (ptrdiff_t k = 0; k < i; k++) used |= l.ids[k] == j;
            if (!used && (best < 0 || b.logits[j] > b.logits[best])) best = j;
        }
        l.ids[i] = best;
        kept += b.logits[best] / total;
    }
    std::sort(l.ids, l.ids + l.top);
    for (ptrdiff_t i = 0; i < l.top; i++) l.weight[i] = b.logits[l.ids[i]] / total / kept * (l.each ? l.each[l.ids[i]] : 1.0f);
    rms(l.x, h, l.eps, l.form ? l.ffn_norm : l.pre2, l.mix);
}

// Elección de expertos con la atención ya hecha por quien llama.
API void kibo_layer_choose(Engine* e, const Layer* p, const float* attention) {
    Bench& b = bench(e);
    b.a.assign(attention, attention + p->h), b.logits.resize(p->experts);
    route(e, *p, b);
}

// Atención y elección de expertos.
API void kibo_layer_begin(Engine* e, const Layer* p) {
    const Layer& l = *p;
    Bench& b = bench(e);
    const ptrdiff_t h = l.h, d = l.d, wide = l.heads * d, narrow = l.groups * d;
    b.a.resize(h), b.q.resize(wide), b.o.resize(wide), b.k.resize(narrow), b.v.resize(narrow), b.logits.resize(l.experts);
    rms(l.x, h, l.eps, l.attn_norm, b.a.data());
    const int64_t start = now();
    auto choose = [&] {
        const int64_t t = now();
        route(e, l, b);
        b.ns[0] += t - start, b.ns[1] += now() - t;
    };
    if (l.board && !l.form && board_attention(l, b)) {
        rms(b.v.data(), h, l.eps, l.post_attention, b.a.data());
        choose();
        return;
    }
    auto kind = [&](int i) { return l.form ? (int)(l.ask_form >> 8 * i & 255) : 2; };
    b.brief.fill(b.a.data(), h);
    b.pieces.add(&b.brief, l.q, h, wide, b.q.data(), kind(0));
    b.pieces.add(&b.brief, l.k, h, narrow, b.k.data(), kind(1));
    if (l.v) b.pieces.add(&b.brief, l.v, h, narrow, b.v.data(), kind(2));
    b.pieces.run(e);
    for (ptrdiff_t i = 0; i < l.heads; i++) {
        float* q = b.q.data() + i * d;
        rms(q, d, l.eps, l.q_norm, q);
        spin(q, d, l.cos, l.sin);
    }
    for (ptrdiff_t i = 0; i < l.groups; i++) {
        float *key = l.keys + (i * l.room + l.at) * d, *value = l.values + (i * l.room + l.at) * d;
        if (l.form) std::copy(b.v.data() + i * d, b.v.data() + i * d + d, value);
        else rms((l.v ? b.v : b.k).data() + i * d, d, l.eps, nullptr, value);
        rms(b.k.data() + i * d, d, l.eps, l.k_norm, key);
        spin(key, d, l.cos, l.sin);
    }
    Attend a{b.q.data(), l.keys, l.values, l.sinks, b.o.data(), 1, l.heads, l.groups, d, l.room, l.at, l.window, l.form ? 1 / std::sqrt((float)d) : 1.0f};
    together(e, l.groups, [](void* arg, ptrdiff_t i) { attend(*(const Attend*)arg, i, 0, 1); }, &a);
    b.brief.fill(b.o.data(), wide);
    b.pieces.add(&b.brief, l.o, wide, h, b.a.data(), kind(3));
    b.pieces.run(e);
    if (!l.form) rms(b.a.data(), h, l.eps, l.post_attention, b.a.data());
    choose();
}

// Expertos guardados en la tarjeta. Sus salidas quedan detrás de la de la parte densa.
API void kibo_board_experts(Engine* e, const Layer* p, int count, const uint64_t* places) {
    const Layer& l = *p;
    Bench& b = bench(e);
    Board& g = *l.board;
    const int h = (int)l.h, inner = (int)l.inner, up = 2 * inner, first = h / 32, second = inner / 32;
    b.second.fill(l.mix, h);
    if (l.form) {  // la entrada va en un solo envío: valores, unidades y sumas
        g.work(1);
        if (!g.broken) g.broken = g.current(g.context);
        const int kind = (int)(l.form & 255), last = (int)(l.form >> 16 & 255), blocks = h / 256, thin = inner / 256;
        b.sent.resize(h / 2 + 2 * first);
        std::copy(b.second.v, b.second.v + h, (int16_t*)b.sent.data());
        std::copy(b.second.unit, b.second.unit + first, b.sent.data() + h / 2);
        std::copy(b.second.sum, b.second.sum + first, b.sent.data() + h / 2 + first);
        g.send(g.ints, b.sent.data(), (ptrdiff_t)b.sent.size());
        const uint64_t units = g.ints + 2ull * h, sums = units + 4ull * first;
        uint64_t w[8] = {};
        std::copy(places, places + (count < 8 ? count : 8), w);
        const int skip = up * blocks * (int)k_bytes(kind);
        if (count) {
        g.run(g.crowdk, (int64_t)up * count, g.ints, units, sums, g.wides, up, blocks, count, 0, 0, kind, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        g.run(g.narrowk, second * count, g.wides, g.mints, g.munits, g.msums, inner, count);
        g.run(g.crowdk, (int64_t)h * count, g.mints, g.munits, g.msums, g.out + 4ull * h, h, thin, count, skip, 1, last, w[0], w[1], w[2], w[3], w[4],
              w[5], w[6], w[7]);
        }
        if (l.g_fixed) {  // el experto fijo deja su salida delante de las demás
            const int form = (int)(l.fixed_form >> 8 & 255), after = (int)(l.fixed_form >> 24 & 255);
            const uint64_t none = 0, v = g.mid, u = v + 2ull * inner, s = u + 4ull * second;
            g.run(g.crowdk, up, g.ints, units, sums, g.wide, up, blocks, 1, 0, 0, form, l.g_fixed, none, none, none, none, none, none, none);
            g.run(g.narrowk, second, g.wide, v, u, s, inner, 1);
            g.run(g.crowdk, h, v, u, s, g.out, h, thin, 1, up * blocks * (int)k_bytes(form), 0, after, l.g_fixed, none, none, none, none, none, none, none);
        }
        if (!g.broken) g.query(nullptr);
        return;
    }
    if (!g.broken) g.broken = g.upload(g.ints, b.second.v, h * 2);
    g.send(g.units, b.second.unit, first);
    uint64_t w[8] = {};
    std::copy(places, places + (count < 8 ? count : 8), w);
    const int skip = 18 * up * first;
    g.run(g.crowd, (int64_t)up * count, g.ints, g.units, g.wides, up, first, count, 0, 0, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    g.run(g.narrow, second * count, g.wides, g.mints, g.munits, inner, count);
    g.run(g.crowd, (int64_t)h * count, g.mints, g.munits, g.out + 4ull * h, h, second, count, skip, 1, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
          w[7]);
    if (!g.broken) g.query(nullptr);
}

// Espera a lo encargado y no lo usa. Devuelve el error, si hubo.
API int kibo_board_drop(Board* g, float* junk) {
    g->fetch(junk, g->out, 1);
    g->work(-1);
    return (int)g->broken;
}

API void kibo_layer_times(Engine* e, int64_t* out) { std::copy(bench(e).ns, bench(e).ns + 6, out); }

// Parte densa y expertos, en un solo reparto. Los que siguen llegando del disco se calculan en cuanto llegan.
// ``away`` expertos están en la tarjeta. ``order[i]`` dice de dónde sale el i-ésimo: de la CPU, o ~j si es el j-ésimo de la tarjeta.
// Con ``mixed``, la suma de los expertos ya viene hecha. Devuelve 0 si falló una lectura y -1 si la
// tarjeta falló con expertos suyos pendientes, en los dos casos sin tocar el estado.
API int kibo_layer_end(Engine* e, const Layer* p, int count, Ticket* const* tickets, const uint8_t* const* up,
                       const uint8_t* const* down, const float* mixed, const int* order, int remote) {
    const Layer& l = *p;
    Bench& b = bench(e);
    const ptrdiff_t h = l.h;
    b.a.resize(h);  // la primera mitad de la capa puede haberse hecho fuera del núcleo
    if ((ptrdiff_t)b.items.size() < count + 1) b.items.resize(count + 1);
    bool away = l.board && !l.board->broken;
    if (!away && !l.form) rms(l.x, h, l.eps, l.ffn_norm, b.a.data()), b.brief.fill(b.a.data(), h);
    if (count) b.second.fill(l.mix, h);
    for (int i = 0; i <= count; i++) {
        Bench::Item& t = b.items[i];
        t.inner = i ? l.inner : l.dense, t.phase = !i && (away || l.form) ? 2 : 0;
        t.ticket = i ? tickets[i - 1] : nullptr, t.up = i ? up[i - 1] : nullptr, t.down = i ? down[i - 1] : l.down;
        t.wide.resize(2 * t.inner), t.half.resize(t.inner), t.out.resize(h);
    }
    std::vector<int> chosen;
    auto compute = [&](int left) {
    while (left) {
        chosen.clear();
        {
            const int64_t t = now();
            Guard g(e->mu);
            bool failed = false;
            e->finished.wait(g, [&] {
                chosen.clear();
                for (int i = 0; i <= count; i++) {
                    const Bench::Item& t = b.items[i];
                    failed |= t.ticket && t.ticket->failed;
                    if (t.phase < 2 && (!t.ticket || !t.ticket->left[t.phase])) chosen.push_back(i);
                }
                return failed || !chosen.empty();
            });
            b.ns[2] += now() - t;
            if (failed) {
                if (l.board && (!l.form || remote || l.g_fixed)) l.board->work(-1);
                return 0;
            }
        }
        const int64_t t0 = now();
        for (int i : chosen) {
            Bench::Item& t = b.items[i];
            if (t.phase) b.pieces.add(&t.mid, t.down, t.inner, h, t.out.data(), l.form ? (int)(l.form >> 16 & 255) : 2);
            else if (l.form) {
                b.pieces.add(&b.second, t.up, h, t.inner, t.wide.data(), (int)(l.form & 255));
                b.pieces.add(&b.second, l.third[i - 1], h, t.inner, t.wide.data() + t.inner, (int)(l.form >> 8 & 255));
            }
            else if (i) b.pieces.add(&b.second, t.up, h, 2 * t.inner, t.wide.data(), 2);
            else {
                b.pieces.add(&b.brief, l.gate, h, t.inner, t.wide.data(), 2);
                b.pieces.add(&b.brief, l.up, h, t.inner, t.wide.data() + t.inner, 2);
            }
        }
        b.pieces.run(e);
        for (int i : chosen) {
            Bench::Item& t = b.items[i];
            if (t.phase++) {
                left--;
                continue;
            }
            if (l.form) kibo_silu(t.wide.data(), t.wide.data() + t.inner, t.inner, t.half.data());
            else kibo_gelu(t.wide.data(), t.wide.data() + t.inner, t.inner, t.half.data());
            t.mid.fill(t.half.data(), t.inner);
        }
        b.ns[3] += now() - t0;
    }
    return 1;
    };
    if (!compute(count + (away || l.form ? 0 : 1))) return 0;
    const int64_t t1 = now();
    b.sent.resize((remote + 1) * h);
    const bool came = away && (remote || !l.form || l.g_fixed) && l.board->fetch(b.sent.data(), l.board->out, (remote + 1) * h);
    const int64_t t2 = now();
    b.ns[4] += t2 - t1;
    if (l.board && (!l.form || remote || l.g_fixed)) l.board->work(-1);
    if (l.board && (remote || (l.form && l.g_fixed)) && !came) return -1;
    if (came) std::copy(b.sent.begin(), b.sent.begin() + h, b.items[0].out.begin());
    if (away && !came && !l.form) {  // la tarjeta falló: esa parte se hace aquí
        rms(l.x, h, l.eps, l.ffn_norm, b.a.data());
        b.brief.fill(b.a.data(), h);
        b.items[0].phase = 0;
        compute(1);
    }
    if (!mixed) {
        std::fill(b.a.begin(), b.a.end(), 0.0f);
        const int64_t zero = 0;
        for (int i = 0; i < count + remote; i++) {
            const int from = order ? order[i] : i;
            kibo_add(b.a.data(), h, &zero, l.weight + i, from < 0 ? b.sent.data() + (~from + 1) * h : b.items[from + 1].out.data(), 1);
        }
        mixed = b.a.data();
    }
    if (l.form) {
        float part = 0;
        const int64_t zero = 0;
        for (ptrdiff_t i = 0; i < h; i++) l.x[i] += mixed[i];
        if (came && l.g_fixed) part = kibo_share(l.mix, l.share, h), kibo_add(l.x, h, &zero, &part, b.sent.data(), 1);
        b.ns[5] += now() - t2;
        return 1;
    }
    std::vector<float>& out = b.items[0].out;
    rms(mixed, h, l.eps, l.post2, b.a.data());
    rms(out.data(), h, l.eps, l.post1, out.data());
    for (ptrdiff_t i = 0; i < h; i++) out[i] += b.a[i];
    rms(out.data(), h, l.eps, l.post, out.data());
    for (ptrdiff_t i = 0; i < h; i++) l.x[i] = (l.x[i] + out[i]) * l.scale;
    b.ns[5] += now() - t2;
    return 1;
}

// Puntuaciones de todas las palabras en la tarjeta. Devuelve 0 si falla.
API int kibo_board_scores(Board* g, const float* x, float* y, ptrdiff_t h) {
    if (g->broken || (g->broken = g->current(g->context))) return 0;
    const int rows = (int)g->rows, groups = (int)h / 256;
    g->work(1);
    g->send(g->x, x, h);
    g->run(g->flat6, rows, g->x, g->table, g->logits, rows, groups);
    const bool good = g->fetch(y, g->logits, rows);
    g->work(-1);
    return good;
}

// Varios productos de la misma entrada en un solo reparto. Quien llama también calcula: así no espera a que despierte otro.
API void kibo_products(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t cols, int count, const uint16_t* const* w,
                       const ptrdiff_t* rows, float* const* y, int kind) {
    Dense all[4];
    static thread_local Short brief;
    if (n == 1 && kind) {
        brief.fill(x, cols);
        Pieces p;
        for (int i = 0; i < count; i++) p.add(&brief, (const uint8_t*)w[i], cols, rows[i], y[i], kind);
        p.run(e);
        return;
    }
    Guard g(e->mu);
    for (int i = 0; i < count; i++) {
        all[i].x = x, all[i].w = w[i], all[i].y = y[i], all[i].n = n, all[i].cols = cols, all[i].kind = kind;
        all[i].next = 0, all[i].rows = all[i].left = rows[i];
        e->dense.push_back(&all[i]);
    }
    e->pulse++;
    e->compute.notify_all();
    while (shared_piece(e, g)) {}
    e->finished.wait(g, [&] {
        for (int i = 0; i < count; i++) if (all[i].left) return false;
        return true;
    });
    e->dense.clear();
}

API void kibo_dense_group(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t cols, int count, const uint16_t* const* w,
                          const ptrdiff_t* rows, float* const* y) {
    kibo_products(e, x, n, cols, count, w, rows, y, 0);
}

API void kibo_dense(Engine* e, const float* x, ptrdiff_t n, const uint16_t* w, ptrdiff_t rows, ptrdiff_t cols, float* y) {
    kibo_dense_group(e, x, n, cols, 1, &w, &rows, &y);
}

// Producto aproximado con pesos resumidos, para descartar filas sin leer la matriz original.
API void kibo_brief_dense(Engine* e, const int16_t* x, const int8_t* q, ptrdiff_t rows, ptrdiff_t cols, int32_t* y) {
    Dense d;
    d.small = x, d.brief = q, d.sums = y, d.cols = cols, d.next = 0, d.rows = d.left = rows;
    Guard g(e->mu);
    e->dense.push_back(&d);
    e->pulse++;
    e->compute.notify_all();
    while (shared_piece(e, g)) {}
    e->finished.wait(g, [&] { return d.left == 0; });
    e->dense.clear();
}

API void kibo_attend(Engine* e, const Attend* a) {
    ptrdiff_t step = 16, total = (a->n + step - 1) / step * a->groups;
    Many m{a, 0, total, total, step};
    Guard g(e->mu);
    e->many = &m;
    e->pulse++;
    if (total > 1) e->compute.notify_all();
    while (shared_piece(e, g)) {}
    e->finished.wait(g, [&] { return m.left == 0; });
    e->many = nullptr;
}

// ----- Operaciones sencillas de muchos tokens, repartidas y sin copias intermedias -----
struct Plain {
    const float *x, *w, *cos, *sin;
    float* out;
    ptrdiff_t n, heads, d, step, wide;
    float eps;
};

// out = x / raíz(media de x² + eps) * w, por filas de ``d`` números. ``wide``: números de ``w``, 1 o ``d``.
static void norm_rows(void* arg, ptrdiff_t part) {
    const Plain& p = *(const Plain*)arg;
    ptrdiff_t last = (part + 1) * p.step < p.n ? (part + 1) * p.step : p.n;
    for (ptrdiff_t r = part * p.step; r < last; r++) {
        const float* x = p.x + r * p.d;
        float* o = p.out + r * p.d;
        __m256 s[4];
        for (auto& v : s) v = _mm256_setzero_ps();
        ptrdiff_t j = 0;
        for (; j + 32 <= p.d; j += 32)
            for (int k = 0; k < 4; k++) {
                __m256 v = _mm256_loadu_ps(x + j + 8 * k);
                s[k] = _mm256_fmadd_ps(v, v, s[k]);
            }
        float total = hsum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
        for (; j < p.d; j++) total += x[j] * x[j];
        const float root = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(total / (float)p.d + p.eps)));
        const __m256 all = _mm256_set1_ps(root), one = _mm256_set1_ps(p.w[0]);
        for (j = 0; j + 8 <= p.d; j += 8) {
            __m256 w = p.wide == 1 ? one : _mm256_loadu_ps(p.w + j);
            _mm256_storeu_ps(o + j, _mm256_mul_ps(_mm256_div_ps(_mm256_loadu_ps(x + j), all), w));
        }
        for (; j < p.d; j++) o[j] = x[j] / root * p.w[p.wide == 1 ? 0 : j];
    }
}
API void kibo_norm(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t d, const float* w, ptrdiff_t wide, float eps, float* out) {
    Plain p{x, w, nullptr, nullptr, out, n, 1, d, 1, wide, eps};
    p.step = n > 256 ? (n + 255) / 256 : 1;
    together(e, (n + p.step - 1) / p.step, norm_rows, &p);
}

// Gira cada cabeza según la posición de su token. x: [n, heads, d]. cos y sin: [n, d / 2].
static void spin_rows(void* arg, ptrdiff_t part) {
    const Plain& p = *(const Plain*)arg;
    ptrdiff_t last = (part + 1) * p.step < p.n ? (part + 1) * p.step : p.n, half = p.d / 2;
    for (ptrdiff_t r = part * p.step; r < last; r++)
        for (ptrdiff_t h = 0; h < p.heads; h++) {
            const float *a = p.x + (r * p.heads + h) * p.d, *b = a + half, *c = p.cos + r * half, *s = p.sin + r * half;
            float *o = p.out + (r * p.heads + h) * p.d, *q = o + half;
            ptrdiff_t j = 0;
            for (; j + 8 <= half; j += 8) {
                __m256 u = _mm256_loadu_ps(a + j), v = _mm256_loadu_ps(b + j), k = _mm256_loadu_ps(c + j), z = _mm256_loadu_ps(s + j);
                _mm256_storeu_ps(o + j, _mm256_sub_ps(_mm256_mul_ps(u, k), _mm256_mul_ps(v, z)));
                _mm256_storeu_ps(q + j, _mm256_add_ps(_mm256_mul_ps(v, k), _mm256_mul_ps(u, z)));
            }
            for (; j < half; j++) {
                float u = a[j], v = b[j];
                o[j] = u * c[j] - v * s[j];
                q[j] = v * c[j] + u * s[j];
            }
        }
}
API void kibo_spin(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t heads, ptrdiff_t d, const float* cos, const float* sin, float* out) {
    Plain p{x, nullptr, cos, sin, out, n, heads, d, 1, 0, 0};
    p.step = n > 256 ? (n + 255) / 256 : 1;
    together(e, (n + p.step - 1) / p.step, spin_rows, &p);
}

// out += Σ resultado del experto k * peso. Siempre en el orden de los expertos. ``token``: posiciones crecientes de cada uno.
struct Pour {
    float* out;
    ptrdiff_t h, n, step, count;
    const int64_t* const* token;
    const float *const *weight, *const *result;
    const int64_t* many;
};
API void kibo_pour(Engine* e, float* out, ptrdiff_t n, ptrdiff_t h, ptrdiff_t count, const int64_t* const* token, const float* const* weight,
                   const float* const* result, const int64_t* many) {
    Pour p{out, h, n, n > 64 ? (n + 63) / 64 : 1, count, token, weight, result, many};
    together(e, (n + p.step - 1) / p.step, [](void* arg, ptrdiff_t part) {
        const Pour& p = *(const Pour*)arg;
        int64_t first = part * p.step, last = first + p.step < p.n ? first + p.step : p.n;
        for (ptrdiff_t k = 0; k < p.count; k++) {
            const int64_t* t = p.token[k];
            ptrdiff_t lo = 0, hi = p.many[k];
            while (lo < hi) {
                ptrdiff_t mid = (lo + hi) / 2;
                if (t[mid] < first) lo = mid + 1;
                else hi = mid;
            }
            for (; lo < p.many[k] && t[lo] < last; lo++) {
                float* o = p.out + t[lo] * p.h;
                const float* v = p.result[k] + lo * p.h;
                const __m256 w = _mm256_set1_ps(p.weight[k][lo]);
                for (ptrdiff_t j = 0; j < p.h; j += 8)
                    _mm256_storeu_ps(o + j, _mm256_add_ps(_mm256_loadu_ps(o + j), _mm256_mul_ps(_mm256_loadu_ps(v + j), w)));
            }
        }
    }, &p);
}

// out[tokens[i]] += result[i] * weight[i]
API void kibo_add(float* out, ptrdiff_t h, const int64_t* tokens, const float* weight, const float* result, ptrdiff_t n) {
    for (ptrdiff_t i = 0; i < n; i++) {
        float* o = out + tokens[i] * h;
        const float* v = result + i * h;
        const __m256 w = _mm256_set1_ps(weight[i]);
        for (ptrdiff_t j = 0; j < h; j += 8)
            _mm256_storeu_ps(o + j, _mm256_add_ps(_mm256_loadu_ps(o + j), _mm256_mul_ps(_mm256_loadu_ps(v + j), w)));
    }
}

#include "sure.inc"
#include "ternary.inc"
#include "voice.inc"

// ----- La vista: atención de todos con todos y curvas sencillas -----

struct Look {
    const float *qkv, *tall, *broad;  // qkv: [grupos * n, 3, cabezas, d]. tall y broad: [lado, lado, d] o nada
    float* out;                       // [grupos * n, cabezas, d]
    ptrdiff_t groups, n, heads, d, side;
};
static const ptrdiff_t LOOK_ROWS = 256;

// R filas de preguntas contra las claves en paneles de 16 columnas.
template <int R>
static void look_scores(const float* const* q, const float* panels, ptrdiff_t wide, ptrdiff_t d, float scale, float* out) {
    const __m256 s = _mm256_set1_ps(scale);
    for (ptrdiff_t c = 0; c < wide; c += 16) {
        const float* k = panels + c * d;
        __m256 a[R], b[R];
        for (int r = 0; r < R; r++) a[r] = b[r] = _mm256_setzero_ps();
        for (ptrdiff_t j = 0; j < d; j++) {
            const __m256 u = _mm256_loadu_ps(k + 16 * j), v = _mm256_loadu_ps(k + 16 * j + 8);
            for (int r = 0; r < R; r++) {
                const __m256 z = _mm256_broadcast_ss(q[r] + j);
                a[r] = _mm256_fmadd_ps(z, u, a[r]), b[r] = _mm256_fmadd_ps(z, v, b[r]);
            }
        }
        for (int r = 0; r < R; r++) {
            _mm256_storeu_ps(out + r * wide + c, _mm256_mul_ps(a[r], s));
            _mm256_storeu_ps(out + r * wide + c + 8, _mm256_mul_ps(b[r], s));
        }
    }
}

static void look_part(void* arg, ptrdiff_t part) {
    const Look& p = *(const Look*)arg;
    const ptrdiff_t parts = (p.n + LOOK_ROWS - 1) / LOOK_ROWS, d = p.d, n = p.n, wide = (n + 15) / 16 * 16, line = 3 * p.heads * d;
    const ptrdiff_t from = part % parts * LOOK_ROWS, to = from + LOOK_ROWS < n ? from + LOOK_ROWS : n, head = part / parts % p.heads;
    const float* q = p.qkv + part / parts / p.heads * n * line + head * d;
    const float *k = q + p.heads * d, *v = k + p.heads * d;
    float* out = p.out + part / parts / p.heads * n * p.heads * d + head * d;
    static thread_local std::vector<float> room;
    const size_t need = wide * (2 * d + 6) + 2 * p.side + d + 32;
    if (room.size() < need) room.resize(need);
    float *panels = room.data(), *values = panels + wide * d, *score = values + wide * d, *extra = score + 6 * wide;
    std::fill(panels, panels + wide * d, 0.0f);
    for (ptrdiff_t i = 0; i < n; i++) {
        for (ptrdiff_t j = 0; j < d; j++) panels[i / 16 * 16 * d + 16 * j + i % 16] = k[i * line + j];
        std::copy(v + i * line, v + i * line + d, values + i * d);
    }
    const float scale = 1 / std::sqrt((float)d);
    for (ptrdiff_t a = from; a < to;) {
        const int many = to - a >= 6 ? 6 : 1;
        const float* rows[6];
        for (int r = 0; r < many; r++) rows[r] = q + (a + r) * line;
        if (many == 6) look_scores<6>(rows, panels, wide, d, scale, score);
        else look_scores<1>(rows, panels, wide, d, scale, score);
        for (int r = 0; r < many; r++) {
            float* s = score + r * wide;
            if (p.side) {
                const float *u = p.tall + (a + r) / p.side * p.side * d, *w = p.broad + (a + r) % p.side * p.side * d;
                for (ptrdiff_t i = 0; i < 2 * p.side; i++) {
                    const float* t = i < p.side ? u + i * d : w + (i - p.side) * d;
                    __m256 sum = _mm256_setzero_ps();
                    for (ptrdiff_t j = 0; j < d; j += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(rows[r] + j), _mm256_loadu_ps(t + j), sum);
                    extra[i] = hsum(sum);
                }
                for (ptrdiff_t y = 0; y < p.side; y++)
                    for (ptrdiff_t x = 0; x < p.side; x++) s[y * p.side + x] += extra[y] + extra[p.side + x];
            }
            for (ptrdiff_t i = n; i < wide; i++) s[i] = -1e30f;
            __m256 top = _mm256_loadu_ps(s);
            for (ptrdiff_t i = 8; i < wide; i += 8) top = _mm256_max_ps(top, _mm256_loadu_ps(s + i));
            alignas(32) float peak[8];
            _mm256_store_ps(peak, top);
            const __m256 most = _mm256_set1_ps(*std::max_element(peak, peak + 8));
            __m256 total = _mm256_setzero_ps();
            for (ptrdiff_t i = 0; i < wide; i += 8) {
                __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(s + i), most));
                _mm256_storeu_ps(s + i, e);
                total = _mm256_add_ps(total, e);
            }
            const __m256 share = _mm256_set1_ps(1 / hsum(total));
            float* o = out + (a + r) * p.heads * d;
            for (ptrdiff_t j = 0; j < d; j += 64) {  // de 64 en 64 números para que las sumas no salgan de los registros
                const int lanes = (int)((d - j < 64 ? d - j : 64) / 8);
                __m256 sum[8];
                for (auto& z : sum) z = _mm256_setzero_ps();
                if (lanes == 8)
                    for (ptrdiff_t i = 0; i < n; i++) {
                        const __m256 z = _mm256_broadcast_ss(s + i);
                        for (int c = 0; c < 8; c++) sum[c] = _mm256_fmadd_ps(z, _mm256_loadu_ps(values + i * d + j + 8 * c), sum[c]);
                    }
                else
                    for (ptrdiff_t i = 0; i < n; i++) {
                        const __m256 z = _mm256_broadcast_ss(s + i);
                        for (int c = 0; c < lanes; c++) sum[c] = _mm256_fmadd_ps(z, _mm256_loadu_ps(values + i * d + j + 8 * c), sum[c]);
                    }
                for (int c = 0; c < lanes; c++) _mm256_storeu_ps(o + j + 8 * c, _mm256_mul_ps(sum[c], share));
            }
        }
        a += many;
    }
}
// ``d`` debe ser múltiplo de 8. El resultado no depende de cuántos hilos haya.
API void kibo_look(Engine* e, const float* qkv, ptrdiff_t groups, ptrdiff_t n, ptrdiff_t heads, ptrdiff_t d, ptrdiff_t side,
                   const float* tall, const float* broad, float* out) {
    Look p{qkv, tall, broad, out, groups, n, heads, d, side};
    together(e, groups * heads * ((n + LOOK_ROWS - 1) / LOOK_ROWS), look_part, &p);
}

// kind 0: GELU exacta. 1: x / (1 + e^(-1,702 x)). Sobre el propio ``x``.
static void curve_part(void* arg, ptrdiff_t part) {
    const Plain& p = *(const Plain*)arg;
    const ptrdiff_t last = (part + 1) * p.step < p.n ? (part + 1) * p.step : p.n;
    const __m256 one = _mm256_set1_ps(1), sign = _mm256_set1_ps(-0.0f);
    for (ptrdiff_t i = part * p.step; i < last; i += 8) {
        alignas(32) float few[8] = {};
        const bool cut = last - i < 8;
        if (cut) std::copy(p.x + i, p.x + last, few);
        const __m256 x = cut ? _mm256_load_ps(few) : _mm256_loadu_ps(p.x + i);
        __m256 y;
        if (p.wide) y = _mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_min_ps(_mm256_mul_ps(x, _mm256_set1_ps(-1.702f)), _mm256_set1_ps(87)))));
        else {
            const __m256 z = _mm256_mul_ps(_mm256_andnot_ps(sign, x), _mm256_set1_ps(0.70710678f));
            const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(z, _mm256_set1_ps(0.3275911f), one));
            __m256 s = _mm256_set1_ps(1.061405429f);
            for (float c : {-1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f}) s = _mm256_fmadd_ps(s, t, _mm256_set1_ps(c));
            // La mitad de la cola de la campana: exacta también lejos del cero.
            const __m256 tail = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(s, t), exp8(_mm256_xor_ps(_mm256_mul_ps(z, z), sign))), _mm256_set1_ps(0.5f));
            y = _mm256_mul_ps(x, _mm256_blendv_ps(_mm256_sub_ps(one, tail), tail, x));
            // Lo que no llega a 1e-30 es cero. Con números tan pequeños, el producto siguiente va 30 veces más lento.
            y = _mm256_and_ps(y, _mm256_cmp_ps(_mm256_andnot_ps(sign, y), _mm256_set1_ps(1e-30f), _CMP_GT_OQ));
        }
        if (cut) {
            _mm256_store_ps(few, y);
            std::copy(few, few + (last - i), p.out + i);
        } else _mm256_storeu_ps(p.out + i, y);
    }
}
API void kibo_curve(Engine* e, float* x, ptrdiff_t n, int kind) {
    Plain p{x, nullptr, nullptr, nullptr, x, n, 1, 1, 1, kind, 0};
    p.step = n > 256 * 512 ? (n / 256 + 8) / 8 * 8 : 512;
    together(e, (n + p.step - 1) / p.step, curve_part, &p);
}

API void kibo_stats(Engine* e, int64_t* out) {
    Guard g(e->mu);
    out[0] = e->bytes;
    out[1] = e->read_ns;
    out[2] = e->compute_ns + e->team.ns.load();
}

// Solo para pruebas: la lectura número ``after`` a partir de ahora falla.
API void kibo_fail(Engine* e, int64_t after) {
    Guard g(e->mu);
    e->fail_after = after;
}

API void kibo_close(Engine* e) {
    {
        Guard g(e->mu);
        e->closed = true;
        e->disk.notify_all();
        e->compute.notify_all();
    }
    for (auto& t : e->threads) t.join();
    for (Work* w : e->works) delete w;
    for (Work* w : e->spare) delete w;
    for (File& f : e->files) {
#ifdef _WIN32
        CloseHandle(f.handle);
#else
        close(f.handle);
#endif
    }
    drop(e->bench);
    delete e;
}
