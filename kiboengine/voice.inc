// Lo propio de los modelos de voz: normalizar con sesgo, atención de varios trozos a la vez y puntuar el
// vocabulario de todos ellos en una sola pasada por la memoria.

struct Voice {
    const float *x, *w, *b;
    float* out;
    const float *const *q, *const *keys, *const *values;
    float* const* to;
    const int64_t* len;
    const int16_t* small;
    const int8_t* brief;
    int32_t* sums;
    ptrdiff_t n, d, step, heads, room, rows;
    float eps;
};

// out = (x - media) / raíz(varianza + eps) * w + b, por filas de ``d`` números, múltiplo de 8
static void even_rows(void* arg, ptrdiff_t part) {
    const Voice& p = *(const Voice*)arg;
    const ptrdiff_t last = (part + 1) * p.step < p.n ? (part + 1) * p.step : p.n;
    for (ptrdiff_t r = part * p.step; r < last; r++) {
        const float* x = p.x + r * p.d;
        float* o = p.out + r * p.d;
        __m256 s = _mm256_setzero_ps(), v = s;
        for (ptrdiff_t j = 0; j < p.d; j += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(x + j));
        const __m256 mean = _mm256_set1_ps(hsum(s) / (float)p.d);
        for (ptrdiff_t j = 0; j < p.d; j += 8) {
            const __m256 z = _mm256_sub_ps(_mm256_loadu_ps(x + j), mean);
            v = _mm256_fmadd_ps(z, z, v);
        }
        const __m256 by = _mm256_set1_ps(1 / std::sqrt(hsum(v) / (float)p.d + p.eps));
        for (ptrdiff_t j = 0; j < p.d; j += 8) {
            const __m256 z = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), mean), by);
            _mm256_storeu_ps(o + j, _mm256_fmadd_ps(z, _mm256_loadu_ps(p.w + j), _mm256_loadu_ps(p.b + j)));
        }
    }
}
API void kibo_even(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t d, const float* w, const float* b, float eps, float* out) {
    Voice p{};
    p.x = x, p.w = w, p.b = b, p.out = out, p.n = n, p.d = d, p.eps = eps, p.step = n > 2048 ? n / 64 : 32;
    if (n <= p.step) even_rows(&p, 0);
    else together(e, (n + p.step - 1) / p.step, even_rows, &p);
}

// Una consulta mira ``len`` posiciones. Claves en tiras de 16 posiciones, [d, 16] cada una; valores [posición, d].
// Cada cabeza ocupa ``room`` posiciones, múltiplo de 16. Con varias consultas a la vez, cada una lleva su memoria.
static void glance_part(void* arg, ptrdiff_t part) {
    const Voice& p = *(const Voice*)arg;
    const ptrdiff_t i = part / p.heads, h = part % p.heads, d = p.d, n = p.len[i], wide = (n + 15) / 16 * 16;
    const float *q = p.q[i] + h * d, *keys = p.keys[i] + h * p.room * d, *values = p.values[i] + h * p.room * d;
    static thread_local std::vector<float> line;
    if ((ptrdiff_t)line.size() < wide) line.resize(wide);
    float* s = line.data();
    const __m256 scale = _mm256_set1_ps(1 / std::sqrt((float)d));
    __m256 top = _mm256_set1_ps(-1e30f);
    for (ptrdiff_t c = 0; c < wide; c += 16) {
        __m256 a = _mm256_setzero_ps(), b = a;
        const float* k = keys + c * d;
        for (ptrdiff_t j = 0; j < d; j++) {
            const __m256 z = _mm256_broadcast_ss(q + j);
            a = _mm256_fmadd_ps(z, _mm256_loadu_ps(k + 16 * j), a), b = _mm256_fmadd_ps(z, _mm256_loadu_ps(k + 16 * j + 8), b);
        }
        _mm256_storeu_ps(s + c, _mm256_mul_ps(a, scale)), _mm256_storeu_ps(s + c + 8, _mm256_mul_ps(b, scale));
    }
    for (ptrdiff_t c = n; c < wide; c++) s[c] = -1e30f;
    for (ptrdiff_t c = 0; c < wide; c += 8) top = _mm256_max_ps(top, _mm256_loadu_ps(s + c));
    alignas(32) float peak[8];
    _mm256_store_ps(peak, top);
    const __m256 most = _mm256_set1_ps(*std::max_element(peak, peak + 8));
    __m256 total = _mm256_setzero_ps();
    for (ptrdiff_t c = 0; c < wide; c += 8) {
        const __m256 z = exp8(_mm256_sub_ps(_mm256_loadu_ps(s + c), most));
        _mm256_storeu_ps(s + c, z);
        total = _mm256_add_ps(total, z);
    }
    const __m256 share = _mm256_set1_ps(1 / hsum(total));
    float* o = p.to[i] + h * d;
    for (ptrdiff_t j = 0; j < d; j += 64) {
        const int lanes = (int)((d - j < 64 ? d - j : 64) / 8);
        __m256 sum[8];
        for (auto& z : sum) z = _mm256_setzero_ps();
        for (ptrdiff_t c = 0; c < n; c++) {
            const __m256 z = _mm256_broadcast_ss(s + c);
            for (int k = 0; k < lanes; k++) sum[k] = _mm256_fmadd_ps(z, _mm256_loadu_ps(values + c * d + j + 8 * k), sum[k]);
        }
        for (int k = 0; k < lanes; k++) _mm256_storeu_ps(o + j + 8 * k, _mm256_mul_ps(sum[k], share));
    }
}
API void kibo_glance(Engine* e, ptrdiff_t count, const float* const* q, const float* const* keys, const float* const* values,
                     const int64_t* len, ptrdiff_t heads, ptrdiff_t d, ptrdiff_t room, float* const* out) {
    Voice p{};
    p.q = q, p.keys = keys, p.values = values, p.len = len, p.heads = heads, p.d = d, p.room = room, p.to = out;
    ptrdiff_t work = 0;
    for (ptrdiff_t i = 0; i < count; i++) work += len[i] * heads * d;
    if (work < 40000) for (ptrdiff_t i = 0; i < count * heads; i++) glance_part(&p, i);
    else together(e, count * heads, glance_part, &p);
}

// sums[n, rows] = small[n, cols] @ brief[rows, cols]^T. Cada fila del resumen se lee una vez para las ``n`` entradas.
static void rank_part(void* arg, ptrdiff_t part) {
    const Voice& p = *(const Voice*)arg;
    const ptrdiff_t last = (part + 1) * p.step < p.rows ? (part + 1) * p.step : p.rows, cols = p.d;
    static thread_local std::vector<int16_t> line;
    if ((ptrdiff_t)line.size() < cols) line.resize(cols);
    for (ptrdiff_t r = part * p.step; r < last; r++) {
        const int8_t* q = p.brief + r * cols;
        _mm_prefetch((const char*)q + 4 * cols, _MM_HINT_T0);
        for (ptrdiff_t c = 0; c < cols; c += 16) _mm256_storeu_si256((__m256i*)(line.data() + c), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q + c))));
        for (ptrdiff_t i = 0; i < p.n; i++) {
            const int16_t* x = p.small + i * cols;
            __m256i a = _mm256_setzero_si256(), b = a;
            for (ptrdiff_t c = 0; c + 32 <= cols; c += 32) {
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(x + c)), _mm256_loadu_si256((const __m256i*)(line.data() + c))));
                b = _mm256_add_epi32(b, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(x + c + 16)), _mm256_loadu_si256((const __m256i*)(line.data() + c + 16))));
            }
            a = _mm256_add_epi32(a, b);
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            s = _mm_hadd_epi32(s, s), s = _mm_hadd_epi32(s, s);
            p.sums[i * p.rows + r] = _mm_cvtsi128_si32(s);
        }
    }
}
API void kibo_rank(Engine* e, const int16_t* small, ptrdiff_t n, const int8_t* brief, ptrdiff_t rows, ptrdiff_t cols, int32_t* sums) {
    Voice p{};
    p.small = small, p.brief = brief, p.sums = sums, p.n = n, p.rows = rows, p.d = cols, p.step = 512;
    together(e, (rows + 511) / 512, rank_part, &p);
}

// ----- Producto con pesos de un byte y entrada de 16 bits -----
// La entrada lleva una unidad por fila y casi no pierde precisión; el peso, una escala por fila de la matriz.
// Los enteros caben en 32 bits: ``slim_levels`` baja los niveles de la entrada en las matrices más anchas.
static inline float slim_levels(ptrdiff_t cols) { return cols <= 2048 ? 8191.0f : (float)(2147483647.0 / 127 / (double)cols); }

struct Slim {
    const int16_t* x;
    const float* unit;
    const int8_t* const* q;
    const float* const* scale;
    const float* const* bias;
    const ptrdiff_t* rows;
    float* const* y;
    ptrdiff_t n, cols, step, pieces;
    int count;
};

template <int T>
static inline void slim_tile(const int16_t* lines, const int16_t* x, ptrdiff_t cols, int32_t* out) {
    __m256i s[T][4];
    for (auto& t : s) for (auto& v : t) v = _mm256_setzero_si256();
    for (ptrdiff_t c = 0; c < cols; c += 16)
        for (int t = 0; t < T; t++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(x + t * cols + c));
            for (int r = 0; r < 4; r++) s[t][r] = _mm256_add_epi32(s[t][r], _mm256_madd_epi16(v, _mm256_load_si256((const __m256i*)(lines + r * cols + c))));
        }
    for (int t = 0; t < T; t++) {
        const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(s[t][0], s[t][1]), _mm256_hadd_epi32(s[t][2], s[t][3]));
        _mm_storeu_si128((__m128i*)(out + 4 * t), _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
    }
}

static void slim_part(void* arg, ptrdiff_t part) {
    const Slim& p = *(const Slim*)arg;
    int m = 0;
    for (ptrdiff_t left; part >= (left = (p.rows[m] + p.step - 1) / p.step); m++) part -= left;
    const ptrdiff_t rows = p.rows[m], first = part * p.step, last = first + p.step < rows ? first + p.step : rows, cols = p.cols, BATCH = 48;
    static thread_local struct Room { int16_t* v = nullptr; ptrdiff_t size = 0; ~Room() { _mm_free(v); } } room;
    if (room.size < 4 * cols) _mm_free(room.v), room.v = (int16_t*)_mm_malloc(8 * cols, 32), room.size = 4 * cols;
    int16_t* lines = room.v;
    for (ptrdiff_t from = 0; from < p.n; from += BATCH) {
        const ptrdiff_t to = from + BATCH < p.n ? from + BATCH : p.n;
        for (ptrdiff_t r = first; r < last; r += 4) {
            const int have = (int)(last - r < 4 ? last - r : 4);
            for (int k = 0; k < 4; k++) {
                if (k >= have) { std::fill(lines + k * cols, lines + (k + 1) * cols, (int16_t)0); continue; }
                const int8_t* q = p.q[m] + (r + k) * cols;
                for (ptrdiff_t c = 0; c < cols; c += 16) _mm256_store_si256((__m256i*)(lines + k * cols + c), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q + c))));
            }
            for (ptrdiff_t i = from; i < to;) {
                int32_t out[12];
                const int many = to - i >= 3 ? 3 : 1;
                if (many == 3) slim_tile<3>(lines, p.x + i * cols, cols, out);
                else slim_tile<1>(lines, p.x + i * cols, cols, out);
                for (int t = 0; t < many; t++, i++)
                    for (int k = 0; k < have; k++)
                        p.y[m][i * rows + r + k] = (float)out[4 * t + k] * (p.scale[m][r + k] * p.unit[i]) + (p.bias[m] ? p.bias[m][r + k] : 0.0f);
            }
        }
    }
}

struct Press {
    const float* x;
    int16_t* v;
    float* unit;
    ptrdiff_t n, cols, step;
    float levels;
};
static void press_part(void* arg, ptrdiff_t part) {
    const Press& p = *(const Press*)arg;
    const ptrdiff_t last = (part + 1) * p.step < p.n ? (part + 1) * p.step : p.n;
    const __m256 absolute = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (ptrdiff_t i = part * p.step; i < last; i++) {
        const float* x = p.x + i * p.cols;
        __m256 top = _mm256_setzero_ps();
        for (ptrdiff_t c = 0; c < p.cols; c += 8) top = _mm256_max_ps(top, _mm256_and_ps(_mm256_loadu_ps(x + c), absolute));
        alignas(32) float peak[8];
        _mm256_store_ps(peak, top);
        const float most = *std::max_element(peak, peak + 8);
        p.unit[i] = most > 1e-30f ? most / p.levels : 1.0f;
        const __m256 by = _mm256_set1_ps(1 / p.unit[i]);
        for (ptrdiff_t c = 0; c < p.cols; c += 16) {
            const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), by)), b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), by));
            _mm256_storeu_si256((__m256i*)(p.v + i * p.cols + c), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8));
        }
    }
}

// ``count`` matrices con la misma entrada x[n, cols]; ``cols`` múltiplo de 16
API void kibo_slim(Engine* e, const float* x, ptrdiff_t n, ptrdiff_t cols, int count, const int8_t* const* q, const float* const* scale,
                   const float* const* bias, const ptrdiff_t* rows, float* const* y) {
    static thread_local std::vector<int16_t> v;
    static thread_local std::vector<float> unit;
    if ((ptrdiff_t)v.size() < n * cols) v.resize(n * cols);
    if ((ptrdiff_t)unit.size() < n) unit.resize(n);
    Press s{x, v.data(), unit.data(), n, cols, 32, slim_levels(cols)};
    if (n <= 32) press_part(&s, 0);
    else together(e, (n + 31) / 32, press_part, &s);
    Slim p{v.data(), unit.data(), q, scale, bias, rows, y, n, cols, 0, 0, count};
    ptrdiff_t all = 0;
    for (int i = 0; i < count; i++) all += rows[i];
    const ptrdiff_t hands = (ptrdiff_t)e->threads.size() + 1;
    p.step = (all / (hands * 3) + 3) / 4 * 4;
    if (p.step < 16) p.step = 16;
    for (int i = 0; i < count; i++) p.pieces += (rows[i] + p.step - 1) / p.step;
    together(e, p.pieces, slim_part, &p);
}
