# KiboMicro

gpt-oss con sus pesos publicados y menos de 200 KB de RAM. C99, sin dependencias.

Los pesos se leen por filas y las claves y valores de la conversación se guardan en el almacenamiento, así que la
memoria no depende del número de capas ni de expertos. A cambio, cada palabra lee varios gigabytes.

    python scripts/micro_index.py models/gpt-oss-20b 20b.kibo --context 512
    gcc -O3 -march=native -ffp-contract=off -o kibo_micro micro/main.c micro/kibo_micro.c -lm
    ./kibo_micro 20b.kibo memoria 5 0 4579 9029 334 72778 878

Los números finales son los tokens de «La capital de Ecuador es». `KIBO_BUFFER` cambia el búfer de lectura.

| Modelo | RAM del motor | Lectura por palabra | Tiempo por palabra a 110 MB/s |
|---|---|---|---|
| gpt-oss-20b | 184 KB | 3,71 GB | 30 a 35 s |
| gpt-oss-120b | 184 KB | 5,00 GB | 47 a 48 s |

## En una placa

`kibo_micro.c` no usa archivos, hilos ni memoria dinámica: hay que darle dos funciones, leer y escribir, y un bloque de
RAM. **Todavía no se ha probado en una placa real.** Para un ESP32 hay que tener en cuenta:

- La tarjeta debe usar exFAT o acceso directo: los archivos de los pesos pasan de 4 GB.
- El tokenizador no está incluido. La placa recibe y devuelve números de token.
- A 9 MB/s, leer una palabra de gpt-oss-20b lleva unos 7 minutos, más el cálculo.
