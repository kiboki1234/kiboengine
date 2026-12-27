// KiboMicro en un PC, una Raspberry Pi o un teléfono con Linux, para comprobarlo.
//   kibo_micro INDICE MEMORIA NUEVOS POSICION TOKEN...
// MEMORIA guarda claves y valores: con POSICION > 0 se continúa una conversación anterior.
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <psapi.h>
#include <sys/stat.h>
static int utf8_open(const char* name, int flags, int mode) {
    wchar_t wide[4200];
    return MultiByteToWideChar(CP_UTF8, 0, name, -1, wide, 4200) ? _wopen(wide, flags | _O_BINARY, mode) : -1;
}
#define open3(name, flags) utf8_open(name, flags, _S_IREAD | _S_IWRITE)
static long long at(int h, void* target, size_t size, uint64_t offset, int save) {
    if (_lseeki64(h, (long long)offset, SEEK_SET) < 0) return -1;
    return save ? _write(h, target, (unsigned)size) : _read(h, target, (unsigned)size);
}
#define pread(h, target, size, offset) at(h, target, size, offset, 0)
#define pwrite(h, source, size, offset) at(h, (void*)(source), size, offset, 1)
#else
#include <sys/resource.h>
#include <unistd.h>
#define open3(name, flags) open(name, flags, 0600)
#endif

#include "kibo_micro.h"

typedef struct { int index, memory, count, file[64]; } Files;

static int pick(Files* f, int file) { return file == KIBO_INDEX ? f->index : file == KIBO_MEMORY ? f->memory : file < f->count ? f->file[file] : -1; }

static int load(void* self, int file, uint64_t offset, void* target, size_t size) {
    int h = pick(self, file);
    for (size_t done = 0; done < size;) {
        long long got = pread(h, (char*)target + done, size - done, offset + done);
        if (got <= 0) return -1;
        done += got;
    }
    return 0;
}

static int save(void* self, int file, uint64_t offset, const void* source, size_t size) {
    return pwrite(pick(self, file), source, size, offset) == (long long)size ? 0 : -1;
}

static double now(void) {
#ifdef _WIN32
    LARGE_INTEGER count, second;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&second);
    return (double)count.QuadPart / second.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
#endif
}

static long peak(void) {  // KB que ha llegado a usar el proceso
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS use;
    return GetProcessMemoryInfo(GetCurrentProcess(), &use, sizeof use) ? (long)(use.PeakWorkingSetSize / 1024) : 0;
#else
    struct rusage use;
    getrusage(RUSAGE_SELF, &use);
    return use.ru_maxrss;
#endif
}

int main(int n, char** a) {
    Files f = {0};
    KiboStore store = {load, save, &f};
    KiboShape s;
    char name[4200], line[4096];
    size_t buffer = getenv("KIBO_BUFFER") ? strtoul(getenv("KIBO_BUFFER"), 0, 10) : 65536;
    if (n < 6) return fprintf(stderr, "uso: %s INDICE MEMORIA NUEVOS POSICION TOKEN...\n", a[0]), 2;
    f.index = open3(a[1], O_RDONLY);
    f.memory = open3(a[2], O_RDWR | O_CREAT);
    snprintf(name, sizeof name, "%s.files", a[1]);
    int names = open3(name, O_RDONLY);
    FILE* list = names < 0 ? NULL : fdopen(names, "r");
    if (f.index < 0 || f.memory < 0 || !list) return fprintf(stderr, "No puedo abrir el índice o la memoria\n"), 1;
    while (f.count < 64 && fgets(line, sizeof line, list)) {
        line[strcspn(line, "\r\n")] = 0;
        if ((f.file[f.count++] = open3(line, O_RDONLY)) < 0) return fprintf(stderr, "No puedo abrir %s\n", line), 1;
    }
    fclose(list);
    if (kibo_micro_shape(&store, &s)) return fprintf(stderr, "Índice inválido\n"), 1;
    size_t size = kibo_micro_size(&s, buffer);
    char* block = malloc(size + 15);
    void* memory = (void*)(((uintptr_t)block + 15) & ~(uintptr_t)15);
    Kibo* k = block ? kibo_micro_open(memory, size, buffer, &store) : NULL;
    if (!k) return fprintf(stderr, "No cabe\n"), 1;
    fprintf(stderr, "RAM del motor: %.1f KB\n", size / 1024.0);
    int fresh = atoi(a[3]), pos = atoi(a[4]), given = n - 5, token = 0;
    for (int i = 0; i < given + fresh - 1; i++) {
        if (i < given) token = atoi(a[5 + i]);
        double t = now();
        float score = 0;
        uint64_t before = kibo_micro_read_bytes(k);
        int next = kibo_micro_step(k, token, pos++, i >= given - 1, &score);
        if (next == -2) return fprintf(stderr, "Fallo de lectura o token inválido\n"), 1;
        fprintf(stderr, "posicion %d: %.2f s, %.2f GB leidos\n", pos - 1, now() - t, (kibo_micro_read_bytes(k) - before) / 1e9);
        if (next >= 0) printf("%d %.9g\n", next, score), fflush(stdout), token = next;
    }
    fprintf(stderr, "Pico de RAM del proceso, con el programa y el sistema: %ld KB\n", peak());
    free(block);
    return 0;
}
