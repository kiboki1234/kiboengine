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

## Cómo se reparte la lectura de un texto

Vale para los Qwen con expertos en GGUF, con tarjeta NVIDIA.

* Los dos calculan a la vez, así que cada capa dura lo que el más lento. Llevar un experto a la tarjeta cuesta lo mismo con muchos tokens que con pocos: el procesador se queda con los de menos tokens, tantos como haga falta para que acaben juntos (`Quant.share_out`).
* El primer reparto sale de lo medido al abrir el modelo. Después se corrige con lo que tardó cada uno en la capa anterior (`Quant.learn_pace`).
* Los dos dan los mismos bits, así que el reparto no cambia el resultado. Las pruebas lo comprueban con repartos extremos y con una tarjeta que falla a mitad.
* En tarjetas con capacidad de cálculo 8.0 o mayor (RTX 30 en adelante), los expertos se leen con los núcleos tensoriales y la entrada en enteros de 16 bits. El procesador usa entonces la misma cuenta (`kibo_whole`). Al abrir el modelo se compara un experto de cada formato; si algún bit difiere, los dos leen en FP32.
* Para comparar: `KIBO_TENSOR=0` quita los núcleos tensoriales y `KIBO_REPARTO=0` vuelve al reparto anterior.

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

Las medidas en Windows con la GPU y los modelos reales están en el [resumen de resultados](RESULTADOS.md) y en el apartado Investigación de la aplicación.
