// KiboMicro: gpt-oss con sus pesos publicados y menos de 1 MB de RAM.
// C99 sin dependencias. Los pesos se leen por filas y la memoria de la conversación vive en el almacenamiento.
#ifndef KIBO_MICRO_H
#define KIBO_MICRO_H
#include <stddef.h>
#include <stdint.h>

// Acceso al almacenamiento. En un PC son archivos; en una placa, la tarjeta SD.
// file >= 0: archivo de pesos. KIBO_INDEX: índice. KIBO_MEMORY: claves y valores, de lectura y escritura.
enum { KIBO_INDEX = -1, KIBO_MEMORY = -2 };
typedef struct {
    int (*read)(void* self, int file, uint64_t offset, void* target, size_t size);  // 0 si todo fue bien
    int (*write)(void* self, int file, uint64_t offset, const void* source, size_t size);
    void* self;
} KiboStore;

typedef struct {
    int32_t magic, version, hidden, inner, layers, heads, groups, head, experts, top, vocab, context;
    float eps, rope_scale;
} KiboShape;

typedef struct Kibo Kibo;

// Bytes de RAM que hacen falta con esta forma y un búfer de lectura de ``buffer`` bytes.
size_t kibo_micro_size(const KiboShape* shape, size_t buffer);
// Lee la forma del índice.
int kibo_micro_shape(const KiboStore* store, KiboShape* shape);
// Prepara el motor dentro de ``memory``. No reserva nada más. Devuelve nulo si no cabe o el índice no vale.
Kibo* kibo_micro_open(void* memory, size_t size, size_t buffer, const KiboStore* store);
// Procesa el token en la posición ``pos``. Devuelve el más probable, o -1 si solo se quería recordarlo o -2 si falla.
int32_t kibo_micro_step(Kibo* k, int32_t token, int32_t pos, int want, float* score);
uint64_t kibo_micro_read_bytes(const Kibo* k);
#endif
