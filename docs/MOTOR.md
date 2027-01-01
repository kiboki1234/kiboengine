# Un motor para distintas arquitecturas

```
python -m kiboengine run MODELO --plan            qué modo usaría y cuánto lee por palabra
python -m kiboengine run MODELO                   conversación, en modelos de expertos
python -m kiboengine run MODELO --prompt "Hola"   una respuesta
```

## Piezas

| Pieza | Archivo | Qué hace |
|---|---|---|
| Lector | `core/store.py`, `swarm.cpp` | Lee del SSD sin la caché del sistema, con hilos nativos |
| Caché y pronóstico | `core/cache.py` | Guarda los expertos frecuentes y adelanta los probables |
| Bucle de cada palabra | `bucle.py`, `rust/src/lib.rs` | Reparte los expertos y recorre las capas al escribir, con Gemma 4 y los GGUF de expertos. Si falta la biblioteca, lo hace Python |
| Orden repetido | `core/stream.py` | Aprende el orden de un modelo denso y adelanta los pesos siguientes |
| Fichas | `families.py` | Lo propio de cada familia: nombres, normalizaciones y formato del experto |
| Modo universal | `universal.py` | Modelos de texto sin ficha, con la implementación de transformers |
| Planificador | `run.py` | Elige el modo a partir de los archivos del modelo |

## Qué modelos entran

| Modo | Modelos | Cómo ahorra |
|---|---|---|
| Enjambre | gpt-oss, Qwen3-MoE, Qwen 3.5 y 3.6 con expertos, OLMoE y Gemma 4 26B | Solo lee los expertos que elige cada palabra |
| GGUF de 4 a 6 bits | Qwen3-MoE en Q4_K, Q5_K y Q6_K | Lo mismo, con pesos que ocupan la cuarta parte. Los expertos más usados viven en la tarjeta |
| Documentos | Unlimited-OCR | Mira la página con `vision.py` y escribe con el motor de expertos |
| Tres valores | Loyal 6GB | Últimas capas en la GPU y las demás en la RAM |
| Imágenes | Qwen-Image 2512 | Bloques leídos del SSD en cada paso, adelantados |
| 3D | TripoSG, Hunyuan3D-2mv | Bloques entre GPU y RAM. El codificador, la difusión y el decodificador se turnan en la GPU |
| Vídeo | Wan 2.2 A14B y TI2V-5B | Pesos leídos en cada paso, adelantados |
| Universal | Modelos densos sin cuantizar que transformers sepa cargar con los mismos nombres de pesos | Bloques entre GPU, RAM y SSD |

**El límite no desaparece.** Un modelo denso usa todos sus pesos en cada palabra. Con 40 GB fuera de la memoria y un SSD de 2 GB/s, cada palabra tarda al menos 20 segundos. El modo universal hace que funcione, no que sea rápido. Los modelos de expertos son los que se benefician.

## Añadir una familia de expertos

Se escribe una clase en `families.py` con los nombres de los pesos, la normalización y la forma de elegir expertos, y se añade a `tests/test_families.py` para compararla con transformers. Un formato de experto nuevo necesita además su rutina en `swarm.cpp` y `swarm_gpu.c`.

## Comprobado con modelos en miniatura y pesos aleatorios, en Linux y CPU

* gpt-oss: los logits son idénticos bit a bit antes y después de separar el núcleo.
* Qwen3-MoE y OLMoE coinciden con transformers dentro de la tolerancia de las pruebas.
* Los pesos GGUF Q4_K, Q5_K y Q6_K coinciden con la librería oficial de GGUF, y el modelo completo, con transformers. La tarjeta, simulada, da los mismos bits que la CPU.
* Unlimited-OCR coincide con piezas equivalentes de transformers. No se ha comparado con el programa de Baidu.
* Modo universal: logits idénticos bit a bit a transformers en llama, qwen3, gemma3, phi3, mistral y gpt2, con los bloques en RAM y en disco.
* 3D: con 640 MiB de pesos FP16 guardados en FP32, el pico de RAM adicional al cargar bajó de unos 1.300–2.000 MiB a 726 MiB, con los mismos valores.
* Vídeo: las lecturas adelantadas devuelven los mismos tensores.

Las medidas en Windows con la GPU y los modelos reales están en el [README](../README.md#investigación) y en el apartado Investigación de la aplicación.
