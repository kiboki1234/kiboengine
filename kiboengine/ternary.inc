// Modelos densos con pesos de tres valores (GGUF TQ1_0) y atención lineal: Qwen3.5/3.8 y los que derivan de él.
// Los pesos se multiplican tal como vienen. La entrada se gira (Hadamard) y se redondea a 8 bits por tramos de 256,
// la misma precisión que usa llama.cpp. Cada tramo da una suma entera exacta.

static const ptrdiff_t SPAN = 256, UNIT = 54;  // valores y bytes de un tramo TQ1_0

// Transformada de Walsh-Hadamard de 1024 valores, sin escalar.
static void walsh(float* x) {
    for (ptrdiff_t i = 0; i < 1024; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 a = _mm256_moveldup_ps(v), b = _mm256_movehdup_ps(v);
        v = _mm256_addsub_ps(a, b);  // a-b, a+b
        v = _mm256_permute_ps(v, 0xB1);
        a = _mm256_permute_ps(v, 0x44), b = _mm256_permute_ps(v, 0xEE);
        v = _mm256_add_ps(a, _mm256_xor_ps(b, _mm256_castsi256_ps(_mm256_set_epi32(INT32_MIN, INT32_MIN, 0, 0, INT32_MIN, INT32_MIN, 0, 0))));
        a = _mm256_permute2f128_ps(v, v, 0x00), b = _mm256_permute2f128_ps(v, v, 0x11);
        v = _mm256_add_ps(a, _mm256_xor_ps(b, _mm256_castsi256_ps(_mm256_set_epi32(INT32_MIN, INT32_MIN, INT32_MIN, INT32_MIN, 0, 0, 0, 0))));
        _mm256_storeu_ps(x + i, v);
    }
    for (ptrdiff_t h = 8; h < 1024; h *= 2)
        for (ptrdiff_t i = 0; i < 1024; i += 2 * h)
            for (ptrdiff_t j = i; j < i + h; j += 8) {
                __m256 a = _mm256_loadu_ps(x + j), b = _mm256_loadu_ps(x + j + h);
                _mm256_storeu_ps(x + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + j + h, _mm256_sub_ps(a, b));
            }
}

// Primero la rotación y después los signos ("explicit-post"), o al revés ("explicit").
static void rotate(float* x, ptrdiff_t cols, const float* signs, bool after) {
    const __m256 unit = _mm256_set1_ps(0.03125f);
    if (!after)
        for (ptrdiff_t i = 0; i < cols; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(signs + i)));
    for (ptrdiff_t b = 0; b < cols; b += 1024) walsh(x + b);
    for (ptrdiff_t i = 0; i < cols; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), unit);
        _mm256_storeu_ps(x + i, after ? _mm256_mul_ps(v, _mm256_loadu_ps(signs + i)) : v);
    }
}

// Entrada redondeada de un token.
struct Bytes {
    int8_t* y;
    float* unit;
    int32_t* sum;
};

static void to_bytes(const float* x, ptrdiff_t cols, const Bytes& to) {
    const __m256 clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i order = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
    for (ptrdiff_t b = 0; b < cols / SPAN; b++) {
        const float* p = x + b * SPAN;
        __m256 top = _mm256_setzero_ps();
        for (int i = 0; i < SPAN; i += 8) top = _mm256_max_ps(top, _mm256_and_ps(_mm256_loadu_ps(p + i), clear));
        alignas(32) float t[8];
        _mm256_store_ps(t, top);
        float peak = *std::max_element(t, t + 8);
        const __m256 f = _mm256_set1_ps(peak > 0 ? 127 / peak : 0);
        __m256i total = _mm256_setzero_si256();
        for (int i = 0; i < SPAN; i += 32) {
            __m256i v[4];
            for (int k = 0; k < 4; k++) v[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + i + 8 * k), f));
            __m256i z = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
            z = _mm256_permutevar8x32_epi32(z, order);
            _mm256_storeu_si256((__m256i*)(to.y + b * SPAN + i), z);
            total = _mm256_add_epi32(total, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), z), _mm256_set1_epi16(1)));
        }
        alignas(32) int32_t s[8];
        _mm256_store_si256((__m256i*)s, total);
        to.sum[b] = s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
        to.unit[b] = peak / 127;
    }
}

static inline __m256i thrice(__m256i q) { return _mm256_add_epi8(q, _mm256_add_epi8(q, q)); }

// Los 32 valores -1, 0 o 1 que hay en el dígito más alto de cada byte. ``q`` lleva sumado 128, que al multiplicar por 3 sigue ahí.
static inline __m256i digit(__m256i q) {
    __m256i two = _mm256_cmpgt_epi8(q, _mm256_set1_epi8(42)), none = _mm256_cmpgt_epi8(_mm256_set1_epi8(-42), q);
    return _mm256_sub_epi8(none, two);
}

// Las dos últimas partes de un tramo, de 16 y de 4 bytes, ordenadas en tres registros de 32 valores.
static inline void tail(const uint8_t* w, __m256i* out) {
    const __m128i flip = _mm_set1_epi8(-128);
    __m128i a = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + 32)), flip), b = _mm_add_epi8(a, _mm_add_epi8(a, a));
    __m128i c = _mm_add_epi8(b, _mm_add_epi8(b, b)), d = _mm_add_epi8(c, _mm_add_epi8(c, c)), f = _mm_add_epi8(d, _mm_add_epi8(d, d));
    int32_t last;
    __builtin_memcpy(&last, w + 48, 4);
    __m128i s = _mm_xor_si128(_mm_cvtsi32_si128(last), flip);
    __m128i t = _mm_add_epi8(s, _mm_add_epi8(s, s)), u = _mm_add_epi8(t, _mm_add_epi8(t, t)), v = _mm_add_epi8(u, _mm_add_epi8(u, u));
    __m128i g = _mm_unpacklo_epi64(_mm_unpacklo_epi32(s, t), _mm_unpacklo_epi32(u, v));
    out[0] = digit(_mm256_set_m128i(b, a)), out[1] = digit(_mm256_set_m128i(d, c)), out[2] = digit(_mm256_set_m128i(g, f));
}

static inline __m256i head(const uint8_t* w) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)w), _mm256_set1_epi8(-128));
}

static inline __m256i pairs(__m256i y, __m256i s) { return _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_sign_epi8(y, s)); }

static inline __m256i span_one(const uint8_t* w, const int8_t* y) {
    auto at = [&](int i) { return _mm256_loadu_si256((const __m256i*)(y + 32 * i)); };
    __m256i q = head(w), last[3];
    __m256i s = pairs(at(0), digit(q));
#pragma GCC unroll 4
    for (int k = 1; k < 5; k++) q = thrice(q), s = _mm256_add_epi16(s, pairs(at(k), digit(q)));
    tail(w, last);
#pragma GCC unroll 3
    for (int k = 0; k < 3; k++) s = _mm256_add_epi16(s, pairs(at(5 + k), last[k]));
    return _mm256_madd_epi16(s, _mm256_set1_epi16(1));
}

// Ocho sumas enteras, una por registro.
static inline __m256i add8(const __m256i* s) {
    __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

static inline __m256 scales(const uint8_t* w, ptrdiff_t count) {
    alignas(16) uint16_t d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (ptrdiff_t i = 0; i < count; i++) __builtin_memcpy(d + i, w + i * UNIT + 52, 2);
    return _mm256_cvtph_ps(_mm_load_si128((const __m128i*)d));
}

// Filas [first, last) para ``n`` tokens. Salida: out[token * stride + fila].
static void trits(const Bytes* x, ptrdiff_t n, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* out, ptrdiff_t stride) {
    const ptrdiff_t spans = cols / SPAN, each = spans * UNIT;
    const __m256i zero = _mm256_setzero_si256();
    if (n == 1) {
        for (ptrdiff_t r = first; r < last; r++) {
            const uint8_t* p = w + r * each;
            __m256 acc = _mm256_setzero_ps();
            for (ptrdiff_t b = 0; b < spans; b += 8) {
                const ptrdiff_t count = std::min<ptrdiff_t>(8, spans - b);
                __m256i s[8];
                for (ptrdiff_t k = 0; k < count; k++) {
                    _mm_prefetch((const char*)p + (b + k) * UNIT + 1024, _MM_HINT_T0);
                    s[k] = span_one(p + (b + k) * UNIT, x->y + (b + k) * SPAN);
                }
                for (ptrdiff_t k = count; k < 8; k++) s[k] = zero;
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(add8(s)), _mm256_mul_ps(scales(p + b * UNIT, count), _mm256_loadu_ps(x->unit + b)), acc);
            }
            out[r] = hsum(acc);
        }
        return;
    }
    // Con varios tokens cada fila se abre una vez y se usa para todos.
    alignas(32) int8_t open[32768];
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* p = w + r * each;
        const __m256i one = _mm256_set1_epi8(1);
        for (ptrdiff_t b = 0; b < spans; b++) {
            __m256i q = head(p + b * UNIT), rest[3], *to = (__m256i*)(open + b * SPAN);
            for (int k = 0; k < 5; k++) _mm256_store_si256(to + k, _mm256_add_epi8(digit(q), one)), q = thrice(q);
            tail(p + b * UNIT, rest);
            for (int k = 0; k < 3; k++) _mm256_store_si256(to + 5 + k, _mm256_add_epi8(rest[k], one));
        }
        for (ptrdiff_t t = 0; t < n; t++) {
            __m256 acc = _mm256_setzero_ps();
            for (ptrdiff_t b = 0; b < spans; b += 8) {
                const ptrdiff_t count = std::min<ptrdiff_t>(8, spans - b);
                __m256i s[8];
                for (ptrdiff_t k = 0; k < count; k++) {
                    const __m256i *a = (const __m256i*)(open + (b + k) * SPAN), *y = (const __m256i*)(x[t].y + (b + k) * SPAN);
                    __m256i z = _mm256_maddubs_epi16(a[0], _mm256_loadu_si256(y));
#pragma GCC unroll 8
                    for (int i = 1; i < 8; i++) z = _mm256_add_epi16(z, _mm256_maddubs_epi16(a[i], _mm256_loadu_si256(y + i)));
                    s[k] = _mm256_madd_epi16(z, _mm256_set1_epi16(1));
                }
                for (ptrdiff_t k = count; k < 8; k++) s[k] = zero;
                __m256i whole = _mm256_sub_epi32(add8(s), _mm256_loadu_si256((const __m256i*)(x[t].sum + b)));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(whole), _mm256_mul_ps(scales(p + b * UNIT, count), _mm256_loadu_ps(x[t].unit + b)), acc);
            }
            out[t * stride + r] = hsum(acc);
        }
    }
}

// ----- Los mismos pesos, tejidos para consultar tablas ------------------------------------------------
// Tres pesos seguidos solo pueden sumar 27 cosas distintas con la entrada: 13 valores, su contrario y cero. Se calculan una
// vez por palabra y cada fila busca el suyo. Un bloque son 32 filas por 256 columnas: 86 grupos (85 de tres y la última
// columna sola) con 4 bits de valor y uno de signo por fila, y las escalas originales. Las sumas enteras son exactas.
static const ptrdiff_t LANE = 32, TRIOS = 86, BLOCK3 = TRIOS * 16 + 11 * 32 + 2 * LANE, STRIP = 128;  // STRIP: filas por trozo

static void weave(const uint8_t* w, ptrdiff_t cols, ptrdiff_t strip, uint8_t* out) {
    const ptrdiff_t spans = cols / SPAN, each = spans * UNIT;
    alignas(32) int8_t open[LANE][SPAN + 32], code[LANE];
    for (ptrdiff_t b = 0; b < spans; b++)
        for (ptrdiff_t g = 0; g < STRIP / LANE; g++, out += BLOCK3) {
            uint8_t *signs = out + TRIOS * 16, *scale = signs + 11 * 32;
            for (ptrdiff_t r = 0; r < LANE; r++) {
                const uint8_t* p = w + (strip * STRIP + g * LANE + r) * each + b * UNIT;
                __m256i q = head(p), rest[3], *to = (__m256i*)open[r];
                for (int k = 0; k < 5; k++) _mm256_store_si256(to + k, digit(q)), q = thrice(q);
                tail(p, rest);
                for (int k = 0; k < 3; k++) _mm256_store_si256(to + 5 + k, rest[k]);
                _mm256_store_si256(to + 8, _mm256_setzero_si256());
                __builtin_memcpy(scale + 2 * r, p + 52, 2);
            }
            std::fill(out, out + TRIOS * 16 + 11 * 32, 0);
            for (ptrdiff_t t = 0; t < TRIOS; t++) {
                for (ptrdiff_t r = 0; r < LANE; r++) code[r] = (int8_t)(open[r][3 * t] + 3 * open[r][3 * t + 1] + 9 * open[r][3 * t + 2]);
                uint8_t *n = out + t / 2 * 32, *s = signs + t / 8 * 32;
                for (ptrdiff_t r = 0; r < LANE; r++) {
                    n[r] |= (uint8_t)((code[r] < 0 ? -code[r] : code[r]) << (t % 2 * 4));
                    s[r] |= (uint8_t)((code[r] < 0) << (7 - t % 8));
                }
            }
        }
}

// Las tablas de una entrada: por cada grupo, 16 bytes bajos y 16 altos.
static void tables(const int8_t* y, ptrdiff_t spans, uint8_t* out) {
    const __m256i a = _mm256_setr_epi16(0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0);
    const __m256i b = _mm256_setr_epi16(0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0);
    const __m256i c = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0), low = _mm256_set1_epi16(255);
    for (ptrdiff_t s = 0; s < spans; s++, y += SPAN)
        for (ptrdiff_t t = 0; t < TRIOS; t++, out += 32) {
            const bool whole = t + 1 < TRIOS;
            __m256i v = _mm256_mullo_epi16(a, _mm256_set1_epi16(y[3 * t]));
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(b, _mm256_set1_epi16(whole ? y[3 * t + 1] : 0)));
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(c, _mm256_set1_epi16(whole ? y[3 * t + 2] : 0)));
            v = _mm256_packus_epi16(_mm256_and_si256(v, low), _mm256_srli_epi16(v, 8));
            _mm256_storeu_si256((__m256i*)out, _mm256_permute4x64_epi64(v, 0xD8));
        }
}

// Un trozo de STRIP filas para una entrada. Cada suma cabe en 16 bits: 85 grupos de 381 como mucho, uno de 127 y las 86 correcciones.
static void strip3(const uint8_t* w, const uint8_t* table, const float* unit, ptrdiff_t spans, float* out) {
    __m256 acc[STRIP / 8];
    for (auto& v : acc) v = _mm256_setzero_ps();
    const __m256i nibble = _mm256_set1_epi8(15), zero = _mm256_setzero_si256();
    for (ptrdiff_t b = 0; b < spans; b++, table += TRIOS * 32)
        for (ptrdiff_t g = 0; g < STRIP / LANE; g++, w += BLOCK3) {
            __m256i lo = zero, hi = zero, minus = zero;
            const uint8_t *t = table, *signs = w + TRIOS * 16;
            for (ptrdiff_t k = 0; k < TRIOS; k += 8, signs += 32) {
                __m256i s = _mm256_loadu_si256((const __m256i*)signs);
                const ptrdiff_t pairs = std::min<ptrdiff_t>(4, (TRIOS - k) / 2);
                _mm_prefetch((const char*)w + k * 16 + 2048, _MM_HINT_T0), _mm_prefetch((const char*)w + k * 16 + 2112, _MM_HINT_T0);
#pragma GCC unroll 4
                for (ptrdiff_t p = 0; p < pairs; p++, t += 64) {
                    const __m256i v = _mm256_loadu_si256((const __m256i*)(w + (k + 2 * p) * 16));
                    const __m256i at[2] = {_mm256_and_si256(v, nibble), _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble)};
#pragma GCC unroll 2
                    for (int i = 0; i < 2; i++) {
                        const __m256i m = _mm256_cmpgt_epi8(zero, s);
                        s = _mm256_add_epi8(s, s);
                        __m256i l = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(t + 32 * i))), at[i]);
                        __m256i h = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(t + 32 * i + 16))), at[i]);
                        l = _mm256_xor_si256(l, m), h = _mm256_xor_si256(h, m);  // el contrario, a falta de sumar 1
                        lo = _mm256_add_epi16(lo, _mm256_unpacklo_epi8(l, h)), hi = _mm256_add_epi16(hi, _mm256_unpackhi_epi8(l, h));
                        minus = _mm256_sub_epi8(minus, m);
                    }
                }
            }
            lo = _mm256_add_epi16(lo, _mm256_unpacklo_epi8(minus, zero)), hi = _mm256_add_epi16(hi, _mm256_unpackhi_epi8(minus, zero));
            const __m128i part[4] = {_mm256_castsi256_si128(lo), _mm256_castsi256_si128(hi), _mm256_extracti128_si256(lo, 1), _mm256_extracti128_si256(hi, 1)};
            const __m256 u = _mm256_set1_ps(unit[b]);
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
                const __m256 f = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + TRIOS * 16 + 11 * 32 + 16 * i))), u);
                acc[g * 4 + i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(part[i])), f, acc[g * 4 + i]);
            }
        }
    for (ptrdiff_t i = 0; i < STRIP / 8; i++) _mm256_storeu_ps(out + 8 * i, acc[i]);
}

// Q3_K: 110 bytes por tramo. hmask 32, qs 64, scales 12, d 2. Cada peso va de -4 a 3 y cada 16 llevan su escala, de -32 a 31.
static inline __m128i q3_scales(const uint8_t* p) {
    const __m128i s = _mm_loadl_epi64((const __m128i*)(p + 96)), nibble = _mm_set1_epi8(15);
    int32_t top;
    __builtin_memcpy(&top, p + 104, 4);
    const __m128i low = _mm_unpacklo_epi64(_mm_and_si128(s, nibble), _mm_and_si128(_mm_srli_epi16(s, 4), nibble));
    const __m128i high = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(top), _mm_set_epi32(6, 4, 2, 0)), _mm_set1_epi8(3));
    return _mm_sub_epi8(_mm_or_si128(low, _mm_slli_epi16(high, 4)), _mm_set1_epi8(32));
}

// ``groups``: la suma de cada 16 valores de la entrada. Los pesos se usan de 0 a 7 y el 4 de más se resta al final de una vez.
static inline __m256i q3_span(const uint8_t* p, const int8_t* x, const int16_t* groups) {
    const __m256i mask = _mm256_loadu_si256((const __m256i*)p), three = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4);
    const __m256i sc = _mm256_cvtepi8_epi16(q3_scales(p));
    const __m256i pair = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
    const __m256i next = _mm256_set1_epi8(4);
    const __m256i* y = (const __m256i*)x;
    __m256i total = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(sc, _mm256_loadu_si256((const __m256i*)groups)), 2));
    __m256i lines[2] = {_mm256_permute2x128_si256(sc, sc, 0x00), _mm256_permute2x128_si256(sc, sc, 0x11)};
#define KIBO_STEP(j, low, high)                                                                                            \
    {                                                                                                                      \
        const __m256i q = _mm256_or_si256(_mm256_and_si256(low, three), _mm256_and_si256(high, four));                     \
        total = _mm256_add_epi32(total, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(y + (j))),            \
                                                          _mm256_shuffle_epi8(line, at)));                                 \
        at = _mm256_add_epi8(at, next);                                                                                    \
    }
    __m256i w = _mm256_loadu_si256((const __m256i*)(p + 32)), line = lines[0], at = pair;
    KIBO_STEP(0, w, _mm256_slli_epi16(mask, 2))
    KIBO_STEP(1, _mm256_srli_epi16(w, 2), _mm256_slli_epi16(mask, 1))
    KIBO_STEP(2, _mm256_srli_epi16(w, 4), mask)
    KIBO_STEP(3, _mm256_srli_epi16(w, 6), _mm256_srli_epi16(mask, 1))
    w = _mm256_loadu_si256((const __m256i*)(p + 64)), line = lines[1], at = pair;
    KIBO_STEP(4, w, _mm256_srli_epi16(mask, 2))
    KIBO_STEP(5, _mm256_srli_epi16(w, 2), _mm256_srli_epi16(mask, 3))
    KIBO_STEP(6, _mm256_srli_epi16(w, 4), _mm256_srli_epi16(mask, 4))
    KIBO_STEP(7, _mm256_srli_epi16(w, 6), _mm256_srli_epi16(mask, 5))
#undef KIBO_STEP
    return total;
}

static void q3_rows(const Bytes& x, const int16_t* groups, const uint8_t* w, ptrdiff_t cols, ptrdiff_t first, ptrdiff_t last, float* out) {
    const ptrdiff_t spans = cols / SPAN;
    for (ptrdiff_t r = first; r < last; r++) {
        const uint8_t* p = w + r * spans * 110;
        __m256 acc = _mm256_setzero_ps();
        for (ptrdiff_t b = 0; b < spans; b += 8) {
            const ptrdiff_t count = std::min<ptrdiff_t>(8, spans - b);
            __m256i s[8];
            alignas(16) uint16_t d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (ptrdiff_t k = 0; k < count; k++) {
                const uint8_t* q = p + (b + k) * 110;
                _mm_prefetch((const char*)q + 2200, _MM_HINT_T0), _mm_prefetch((const char*)q + 2264, _MM_HINT_T0);
                s[k] = q3_span(q, x.y + (b + k) * SPAN, groups + (b + k) * 16);
                __builtin_memcpy(d + k, q + 108, 2);
            }
            for (ptrdiff_t k = count; k < 8; k++) s[k] = _mm256_setzero_si256();
            const __m256 f = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)d)), _mm256_loadu_ps(x.unit + b));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(add8(s)), f, acc);
        }
        out[r] = hsum(acc);
    }
}

API void kibo_q2_row(const uint8_t* p, ptrdiff_t cols, float* out) {  // scales 16, qs 64, d 2, min 2
    for (ptrdiff_t b = 0; b < cols / SPAN; b++, p += 84) {
        const float d = fp16(p + 80), low = fp16(p + 82);
        for (int i = 0; i < SPAN; i++) {
            int g = i / 16, v = p[16 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3;
            *out++ = d * (p[g] & 15) * v - low * (p[g] >> 4);
        }
    }
}

// Una capa completa. Igual que Ternary en core/native.py.
struct Dense3 {
    const float *attn_norm, *ffn_norm, *signs_h, *signs_v, *signs_f;
    const uint8_t *ask[3], *out, *gate, *up, *down;  // ask: qkv y compuerta, o q, k y v
    const float *alpha, *beta, *bias, *decay, *conv, *head_norm;
    const float *q_norm, *k_norm, *cos, *sin, *sinks;
    float *past, *state, *keys, *values;
    int64_t h, wide, mid, ask_rows[3], heads, groups, d, room, at, turn, linear, after, grouped;
    float eps;
};

struct Desk {  // memoria de trabajo de una capa, para ``n`` tokens
    std::vector<float> plain, input, raw, inner, small, unit;
    std::vector<int8_t> bytes;
    std::vector<int32_t> sum;
    std::vector<Bytes> rows;
    std::vector<uint8_t> table;  // tablas de cada palabra
};

struct Pass3 {
    Engine* e;
    const Dense3* l;
    float* x;
    ptrdiff_t n;
    Desk* k;
    const uint8_t* w[3];
    ptrdiff_t rows[3], cols, total, step;
    const float *norm, *signs;
    float *from, *to;
};

template <class F>
static void split(Engine* e, ptrdiff_t total, F work) {
    if (total == 1) return work(0);  // repartir un solo trozo cuesta más que hacerlo
    together(e, total, [](void* p, ptrdiff_t i) { (*(F*)p)(i); }, &work);
}

// Deja en ``k.rows`` la entrada girada y redondeada. ``from`` tiene n filas de ``cols`` valores.
static void ready3(Engine* e, Desk& k, float* from, ptrdiff_t n, ptrdiff_t cols, const float* signs, bool after) {
    const ptrdiff_t spans = cols / SPAN, room = (spans + 7) / 8 * 8;
    if ((ptrdiff_t)k.bytes.size() < n * cols + 32) k.bytes.resize(n * cols + 32);
    if ((ptrdiff_t)k.table.size() < n * spans * TRIOS * 32) k.table.resize(n * spans * TRIOS * 32);
    k.unit.assign(n * room, 0), k.sum.assign(n * room, 0), k.rows.resize(n);
    for (ptrdiff_t t = 0; t < n; t++) k.rows[t] = {k.bytes.data() + t * cols, k.unit.data() + t * room, k.sum.data() + t * room};
    split(e, n, [&](ptrdiff_t t) {
        if (signs) rotate(from + t * cols, cols, signs, after);
        to_bytes(from + t * cols, cols, k.rows[t]);
        tables(k.rows[t].y, spans, k.table.data() + t * spans * TRIOS * 32);
    });
}

// Varias matrices con la misma entrada, una debajo de otra en la salida.
static void many3(Engine* e, Desk& k, ptrdiff_t n, ptrdiff_t cols, int count, const uint8_t* const* w, const int64_t* rows, float* out, ptrdiff_t stride) {
    ptrdiff_t strips = 0;
    for (int i = 0; i < count; i++) strips += rows[i] / STRIP;
    const ptrdiff_t spans = cols / SPAN, each = spans * (STRIP / LANE) * BLOCK3, step = std::max<ptrdiff_t>(1, strips / 64);
    split(e, (strips + step - 1) / step, [&](ptrdiff_t piece) {
        for (ptrdiff_t at = piece * step; at < std::min(strips, (piece + 1) * step); at++) {
            ptrdiff_t s = at, base = 0;
            int i = 0;
            while (s >= rows[i] / STRIP) s -= rows[i] / STRIP, base += rows[i++];
            for (ptrdiff_t t = 0; t < n; t++)
                strip3(w[i] + s * each, k.table.data() + t * spans * TRIOS * 32, k.rows[t].unit, spans, out + t * stride + base + s * STRIP);
        }
    });
}

// Pasa una matriz TQ1_0 al formato de tablas. Ocupa un 3,7 % más.
API int64_t kibo_woven_bytes(int64_t rows, int64_t cols) { return rows / LANE * (cols / SPAN) * BLOCK3; }
API void kibo_weave(Engine* e, const uint8_t* w, int64_t rows, int64_t cols, uint8_t* out) {
    const ptrdiff_t each = cols / SPAN * (STRIP / LANE) * BLOCK3;
    split(e, rows / STRIP, [&](ptrdiff_t s) { weave(w, cols, s, out + s * each); });
}

static inline __m256 silu8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1);
    __m256 v = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87)), _mm256_set1_ps(87));
    return _mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), v))));
}

static float dot(const float* a, const float* b, ptrdiff_t n) {
    __m256 s = _mm256_setzero_ps(), t = s;
    for (ptrdiff_t i = 0; i + 16 <= n; i += 16) {
        s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
        t = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), t);
    }
    return hsum(_mm256_add_ps(s, t));
}

// Atención lineal: cada cabeza lleva una matriz de 128 x 128 que resume todo lo leído.
// Olvido y peso de cada cabeza en cada token. ``plain``: la entrada normalizada.
static void gates3(Engine* e, const Dense3& l, const float* plain, ptrdiff_t n, float* small) {
    const ptrdiff_t hv = l.heads;
    split(e, n, [&](ptrdiff_t t) {
        const float* p = plain + t * l.h;
        for (ptrdiff_t v = 0; v < hv; v++) {
            float a = dot(l.alpha + v * l.h, p, l.h) + l.bias[v], b = dot(l.beta + v * l.h, p, l.h);
            small[2 * (t * hv + v)] = std::exp((a > 30 ? a : std::log1p(std::exp(a))) * l.decay[v]);
            small[2 * (t * hv + v) + 1] = 1 / (1 + std::exp(-b));
        }
    });
}

static void linear3(Engine* e, const Dense3& l, Desk& k, ptrdiff_t n) {
    const ptrdiff_t d = l.d, hk = l.groups, hv = l.heads, both = (2 * hk + hv) * d, wide = hv * d, stride = both + wide;
    k.small.resize(2 * n * hv), k.inner.resize(n * std::max(wide, l.mid * 2));
    gates3(e, l, k.plain.data(), n, k.small.data());
    // Convolución con los tres tokens anteriores. Va del último al primero para no pisar lo que aún hace falta.
    split(e, (both + 1023) / 1024, [&](ptrdiff_t piece) {
        const ptrdiff_t from = piece * 1024, to = std::min(from + 1024, both);
        alignas(32) float keep[3 * 1024];
        auto old = [&](ptrdiff_t t, ptrdiff_t c) { return t < 0 ? l.past + (t + 3) * both + c : k.raw.data() + t * stride + c; };
        for (ptrdiff_t c = from; c < to; c += 8)
            for (int i = 0; i < 3; i++) _mm256_store_ps(keep + i * 1024 + c - from, _mm256_loadu_ps(old(n - 3 + i, c)));
        for (ptrdiff_t t = n - 1; t >= 0; t--)
            for (ptrdiff_t c = from; c < to; c += 8) {
                __m256 s = _mm256_setzero_ps();
                for (int i = 0; i < 4; i++) s = _mm256_fmadd_ps(_mm256_loadu_ps(l.conv + i * both + c), _mm256_loadu_ps(old(t - 3 + i, c)), s);
                _mm256_storeu_ps(k.raw.data() + t * stride + c, silu8(s));
            }
        for (int i = 0; i < 3; i++) std::copy(keep + i * 1024, keep + i * 1024 + (to - from), l.past + i * both + from);
    });
    split(e, hk * n, [&](ptrdiff_t i) {
        float* row = k.raw.data() + i / hk * stride + i % hk * d;
        for (float* p : {row, row + hk * d}) {
            const __m256 f = _mm256_set1_ps(1 / std::sqrt(dot(p, p, d) + l.eps));
            for (ptrdiff_t c = 0; c < d; c += 8) _mm256_storeu_ps(p + c, _mm256_mul_ps(_mm256_loadu_ps(p + c), f));
        }
    });
    const float unit = 1 / std::sqrt((float)d);
    split(e, hv, [&](ptrdiff_t v) {
        float* S = l.state + v * d * d;
        const ptrdiff_t place = l.grouped ? (v % hk) * (hv / hk) + v / hk : v;
        alignas(32) float out[512];
        for (ptrdiff_t t = 0; t < n; t++) {
            const float *raw = k.raw.data() + t * stride, *q = raw + v % hk * d, *key = q + hk * d, *val = raw + (2 * hk + v) * d;
            const float *z = raw + both + v * d, *g = &k.small[2 * (t * hv + v)];
            const __m256 fade = _mm256_set1_ps(g[0]);
            for (ptrdiff_t j = 0; j < d; j++) {
                float* row = S + j * d;
                __m256 a = _mm256_setzero_ps(), b = a, r = a, s = a;
                for (ptrdiff_t i = 0; i < d; i += 16) {
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(key + i), a);
                    b = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8), _mm256_loadu_ps(key + i + 8), b);
                }
                const __m256 more = _mm256_set1_ps(std::fma(-g[0], hsum(_mm256_add_ps(a, b)), val[j]) * g[1]);
                for (ptrdiff_t i = 0; i < d; i += 16) {
                    __m256 u = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), fade, _mm256_mul_ps(more, _mm256_loadu_ps(key + i)));
                    __m256 w = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8), fade, _mm256_mul_ps(more, _mm256_loadu_ps(key + i + 8)));
                    _mm256_storeu_ps(row + i, u), _mm256_storeu_ps(row + i + 8, w);
                    r = _mm256_fmadd_ps(u, _mm256_loadu_ps(q + i), r), s = _mm256_fmadd_ps(w, _mm256_loadu_ps(q + i + 8), s);
                }
                out[j] = hsum(_mm256_add_ps(r, s)) * unit;
            }
            float* to = k.inner.data() + t * wide + place * d;
            rms(out, d, l.eps, l.head_norm, to);
            for (ptrdiff_t c = 0; c < d; c += 8) _mm256_storeu_ps(to + c, _mm256_mul_ps(_mm256_loadu_ps(to + c), silu8(_mm256_loadu_ps(z + c))));
        }
    });
}

// Un token con todas las claves. Los hilos se reparten las claves y no las consultas: así cada clave se trae de la RAM una vez para
// todas las que la miran. Los mismos bits que ``attend``.
static void attend_one(Engine* e, const Attend& a) {
    const ptrdiff_t each = a.heads / a.groups, d = a.d, seen = a.start + 1, BLOCK = 64, parts = (seen + BLOCK - 1) / BLOCK, wide = (seen + 7) / 8 * 8, SLICE = 32;
    float* score = (float*)_mm_malloc(a.heads * wide * sizeof(float), 32);
    split(e, a.groups * parts, [&](ptrdiff_t i) {
        const ptrdiff_t g = i / parts, b = i % parts * BLOCK, end = std::min(b + BLOCK, seen);
        const float* K = a.keys + g * a.room * d;
        for (ptrdiff_t h = g * each; h < (g + 1) * each; h++) {
            const float* q = a.q + h * d;
            float* row = score + h * wide;
            ptrdiff_t t = b;
            for (; t + 8 <= end; t += 8) _mm256_storeu_ps(row + t, dot8(q, K + t * d, d));
            for (; t < end; t++) {
                __m256 s = _mm256_setzero_ps();
                for (ptrdiff_t j = 0; j < d; j += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(q + j), _mm256_loadu_ps(K + t * d + j), s);
                row[t] = hsum(s);
            }
        }
    });
    split(e, a.heads, [&](ptrdiff_t h) { soften(score + h * wide, 0, seen, a.sinks[h], a.scale); });
    const ptrdiff_t slices = (d + SLICE - 1) / SLICE;
    split(e, a.groups * slices, [&](ptrdiff_t i) {
        const ptrdiff_t g = i / slices, j0 = i % slices * SLICE, j1 = std::min(j0 + SLICE, d);
        const float* V = a.values + g * a.room * d;
        for (ptrdiff_t h = g * each; h < (g + 1) * each; h++) std::fill(a.out + h * d + j0, a.out + h * d + j1, 0.0f);
        for (ptrdiff_t b = 0; b < seen; b += BLOCK)
            for (ptrdiff_t h = g * each; h < (g + 1) * each; h++)
                for (ptrdiff_t j = j0; j < j1; j += 8) {
                    float* o = a.out + h * d + j;
                    __m256 s = _mm256_loadu_ps(o);
                    for (ptrdiff_t t = b; t < std::min(b + BLOCK, seen); t++) s = _mm256_fmadd_ps(_mm256_set1_ps(score[h * wide + t]), _mm256_loadu_ps(V + t * d + j), s);
                    _mm256_storeu_ps(o, s);
                }
    });
    _mm_free(score);
}

// Consultas en ``q``, y claves y valores en la memoria de la capa.
// ``all``: [consulta, compuerta] por cabeza, claves y valores, cada cosa con sus filas a ``stride`` valores.
struct Raw3 {
    const float* all[3];
    ptrdiff_t stride[3];
    Raw3(const Dense3& l, const float* p) {
        for (int i = 0; i < 3; p += l.ask_rows[i++]) all[i] = p, stride[i] = l.ask_rows[0] + l.ask_rows[1] + l.ask_rows[2];
    }
    Raw3(const Dense3& l, const float* q, const float* k, const float* v) : all{q, k, v}, stride{l.ask_rows[0], l.ask_rows[1], l.ask_rows[2]} {}
};

static void full3_ask(Engine* e, const Dense3& l, const Raw3& r, ptrdiff_t n, float* queries) {
    const ptrdiff_t d = l.d, part = l.turn / 2;
    auto turn = [&](float* p, ptrdiff_t t) {
        const float *c = l.cos + t * part, *s = l.sin + t * part;
        for (ptrdiff_t i = 0; i < part; i++) {
            float a = p[i], b = p[i + part];
            p[i] = a * c[i] - b * s[i], p[i + part] = b * c[i] + a * s[i];
        }
    };
    split(e, n, [&](ptrdiff_t t) {
        const float *raw = r.all[0] + t * r.stride[0], *key = r.all[1] + t * r.stride[1], *val = r.all[2] + t * r.stride[2];
        for (ptrdiff_t h = 0; h < l.heads; h++) {
            float* q = queries + (t * l.heads + h) * d;
            rms(raw + 2 * h * d, d, l.eps, l.q_norm, q), turn(q, t);
        }
        for (ptrdiff_t g = 0; g < l.groups; g++) {
            float* to = l.keys + (g * l.room + l.at + t) * d;
            rms(key + g * d, d, l.eps, l.k_norm, to), turn(to, t);
            std::copy(val + g * d, val + (g + 1) * d, l.values + (g * l.room + l.at + t) * d);
        }
    });
}

// La compuerta de cada cabeza sobre lo que trajo la atención.
static void full3_leave(Engine* e, const Dense3& l, const Raw3& r, ptrdiff_t n, float* out) {
    const ptrdiff_t d = l.d;
    split(e, n, [&](ptrdiff_t t) {
        const float* raw = r.all[0] + t * r.stride[0];
        for (ptrdiff_t h = 0; h < l.heads; h++) {
            float *o = out + (t * l.heads + h) * d;
            const float* g = raw + (2 * h + 1) * d;
            for (ptrdiff_t c = 0; c < d; c += 8) {
                __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(g + c), _mm256_set1_ps(-87)), _mm256_set1_ps(87));
                v = _mm256_add_ps(_mm256_set1_ps(1), exp8(_mm256_sub_ps(_mm256_setzero_ps(), v)));
                _mm256_storeu_ps(o + c, _mm256_div_ps(_mm256_loadu_ps(o + c), v));
            }
        }
    });
}

static void full3(Engine* e, const Dense3& l, Desk& k, ptrdiff_t n) {
    const ptrdiff_t d = l.d;
    k.inner.resize(n * std::max(l.heads * d, l.mid * 2)), k.small.resize(n * l.heads * d);
    full3_ask(e, l, Raw3(l, k.raw.data()), n, k.small.data());
    const Attend a = {k.small.data(), l.keys, l.values, l.sinks, k.inner.data(), n, l.heads, l.groups, d, l.room, l.at, 0, 1 / std::sqrt((float)d)};
    const ptrdiff_t parts = (n + 7) / 8, each = l.heads / l.groups;
    if (n == 1) attend_one(e, a);
    else
        split(e, l.groups * parts, [&](ptrdiff_t i) { attend(a, i / parts, i % parts * 8, std::min<ptrdiff_t>(n, (i % parts + 1) * 8)); });
    full3_leave(e, l, Raw3(l, k.raw.data()), n, k.inner.data());
}

API Desk* kibo_desk() { return new Desk(); }
API void kibo_desk_free(Desk* k) { delete k; }

// Lo mismo por partes, para comparar en otro sitio: antes y después.
API void kibo_ask3(Engine* e, const Dense3* p, const float* q, const float* k, const float* v, int64_t n, float* queries) {
    full3_ask(e, *p, Raw3(*p, q, k, v), n, queries);
}
API void kibo_leave3(Engine* e, const Dense3* p, const float* q, int64_t n, float* out) { full3_leave(e, *p, Raw3(*p, q, q, q), n, out); }

API void kibo_gates3(Engine* e, const Dense3* p, const float* plain, int64_t n, float* small) { gates3(e, *p, plain, n, small); }

// Solo la atención de una capa, con las proyecciones ya hechas por quien llama. ``raw``: n filas con qkv y compuerta, o q, k y v.
// ``plain``: la entrada normalizada; solo la usa la lineal. Deja en ``out`` lo que entra en la matriz de salida.
API void kibo_blend3(Engine* e, const Dense3* p, Desk* desk, const float* plain, const float* raw, int64_t n, float* out) {
    const Dense3& l = *p;
    ptrdiff_t stride = 0;
    for (int i = 0; i < (l.linear ? 2 : 3); i++) stride += l.ask_rows[i];
    if (l.linear) desk->plain.assign(plain, plain + n * l.h);
    desk->raw.assign(raw, raw + n * stride);
    if (l.linear) linear3(e, l, *desk, n);
    else full3(e, l, *desk, n);
    std::copy(desk->inner.begin(), desk->inner.begin() + n * l.wide, out);
}

// ``x``: n tokens de h valores. Se actualiza en su sitio.
API void kibo_dense3(Engine* e, const Dense3* p, Desk* desk, float* x, int64_t n) {
    const Dense3& l = *p;
    Desk& k = *desk;
    const int count = l.linear ? 2 : 3;
    ptrdiff_t stride = 0;
    for (int i = 0; i < count; i++) stride += l.ask_rows[i];
    k.plain.resize(n * l.h), k.input.resize(n * l.h), k.raw.resize(n * std::max<ptrdiff_t>(stride, 2 * l.mid));
    split(e, n, [&](ptrdiff_t t) { rms(x + t * l.h, l.h, l.eps, l.attn_norm, k.plain.data() + t * l.h); });
    std::copy(k.plain.begin(), k.plain.begin() + n * l.h, k.input.begin());
    ready3(e, k, k.input.data(), n, l.h, l.signs_h, l.after);
    many3(e, k, n, l.h, count, l.ask, l.ask_rows, k.raw.data(), stride);
    if (l.linear) linear3(e, l, k, n);
    else full3(e, l, k, n);
    ready3(e, k, k.inner.data(), n, l.wide, l.signs_v, l.after);
    many3(e, k, n, l.wide, 1, &l.out, &l.h, k.input.data(), l.h);
    split(e, n, [&](ptrdiff_t t) {
        float *y = x + t * l.h, *o = k.input.data() + t * l.h;
        for (ptrdiff_t c = 0; c < l.h; c += 8) _mm256_storeu_ps(y + c, _mm256_add_ps(_mm256_loadu_ps(y + c), _mm256_loadu_ps(o + c)));
        rms(y, l.h, l.eps, l.ffn_norm, o);
    });
    ready3(e, k, k.input.data(), n, l.h, l.signs_h, l.after);
    const uint8_t* two[2] = {l.gate, l.up};
    const int64_t rows[2] = {l.mid, l.mid};
    many3(e, k, n, l.h, 2, two, rows, k.raw.data(), 2 * l.mid);
    split(e, n, [&](ptrdiff_t t) {
        const float* r = k.raw.data() + t * 2 * l.mid;
        float* o = k.inner.data() + t * l.mid;
        for (ptrdiff_t c = 0; c < l.mid; c += 8) _mm256_storeu_ps(o + c, _mm256_mul_ps(silu8(_mm256_loadu_ps(r + c)), _mm256_loadu_ps(r + l.mid + c)));
    });
    ready3(e, k, k.inner.data(), n, l.mid, l.signs_f, l.after);
    many3(e, k, n, l.mid, 1, &l.down, &l.h, k.input.data(), l.h);
    for (ptrdiff_t c = 0; c < n * l.h; c += 8) _mm256_storeu_ps(x + c, _mm256_add_ps(_mm256_loadu_ps(x + c), _mm256_loadu_ps(k.input.data() + c)));
}

// Puntuaciones de un token con la matriz de salida en Q3_K.
API void kibo_scores3(Engine* e, Desk* k, const float* x, const uint8_t* w, int64_t rows, int64_t cols, float* y) {
    k->input.assign(x, x + cols);
    ready3(e, *k, k->input.data(), 1, cols, nullptr, false);
    std::vector<int16_t> groups(cols / 16);
    for (int64_t i = 0; i < cols; i++) groups[i / 16] += k->rows[0].y[i];
    const ptrdiff_t step = 512;
    split(e, (rows + step - 1) / step, [&](ptrdiff_t i) { q3_rows(k->rows[0], groups.data(), w, cols, i * step, std::min<ptrdiff_t>(rows, (i + 1) * step), y); });
}

// Una multiplicación suelta, para medir y comprobar. kind 34: TQ1_0. 11: Q3_K.
API void kibo_trits(Engine* e, Desk* k, const float* x, int64_t n, const uint8_t* w, int64_t rows, int64_t cols, float* y) {
    k->input.assign(x, x + n * cols);
    ready3(e, *k, k->input.data(), n, cols, nullptr, false);
    many3(e, *k, n, cols, 1, &w, &rows, y, rows);
}

// Los encargos de una palabra a la tarjeta, preparados de antemano. ``threads`` y los datos se leen al lanzar.
struct Launch3 {
    void* kernel;
    const int32_t* threads;
    void** values;
};

API int kibo_play(int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**), const Launch3* list,
                  int64_t count) {
    for (int64_t i = 0; i < count; i++)
        if (int bad = launch(list[i].kernel, (*list[i].threads + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, list[i].values, nullptr)) return bad;
    return 0;
}

// Varios núcleos seguidos sobre lo que se envía, cada uno con su tamaño de grupo, y la vuelta del resultado.
struct Errand {
    void* kernel;
    int64_t threads, group;
    void** values;
};

API int kibo_errand(Board* g, uint64_t to, const void* data, int64_t bytes, const Errand* list, int64_t count, float* back, uint64_t from, int64_t floats) {
    g->work(1);
    if (!g->broken) g->broken = g->current(g->context);
    if (!g->broken && bytes) g->broken = g->upload(to, data, bytes);
    for (int64_t i = 0; i < count && !g->broken; i++)
        g->broken = g->launch(list[i].kernel, (unsigned)((list[i].threads + list[i].group - 1) / list[i].group), 1, 1, (unsigned)list[i].group, 1, 1, 0, nullptr, list[i].values, nullptr);
    g->fetch(back, from, floats);
    g->work(-1);
    return (int)g->broken;
}

// Entrada de la matriz de salida para la tarjeta: enteros de 32 bits en orden y su escala por tramo.
API void kibo_round3(const float* x, int64_t cols, int32_t* y, float* unit) {
    std::vector<int8_t> b(cols + 32);
    std::vector<int32_t> sum(cols / SPAN);
    to_bytes(x, cols, {b.data(), unit, sum.data()});
    std::copy(b.begin(), b.begin() + cols, y);
}
