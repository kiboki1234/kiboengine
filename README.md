# KiboEngine

Ejecuta en tu PC modelos de IA más grandes que tu memoria: conversación, agentes, voz, imágenes, vídeo y 3D, sin enviar nada a internet.

**[Página web](https://kiboki1234.github.io/kiboengine/)** · **[Descargar](https://github.com/kiboki1234/kiboengine/releases/latest)** · **[Informe](https://kiboki1234.github.io/kiboengine/informe.html)** · **[Librería en PyPI](https://pypi.org/project/kiboengine/)** · **[Cambios](CHANGELOG.md)**

![KiboEngine respondiendo una pregunta con Gemma 4](imagenes/conversar.png)

Un modelo de 65 GB no cabe en un portátil con 16 GB de RAM. KiboEngine deja los pesos en el SSD y lee en cada palabra solo los que esa palabra usa. Es gratis, de código abierto y todavía una versión temprana.

## Descargar

| Sistema | Archivo | Estado |
|---|---|---|
| Windows 10 u 11 | `KiboEngine-Instalador-….exe`, 87 MB | Medido en un portátil |
| Linux de 2022 o posterior | `KiboEngine-…-x86_64.AppImage`, 197 MB | **Experimental.** Falta probarlo con modelos grandes y tarjetas NVIDIA: [cómo abrirlo y cómo ayudar](docs/LINUX.md) |
| Python, en Windows y Linux | `pip install kiboengine` | Solo el motor, sin la ventana |

Los dos primeros están en [la última versión](https://github.com/kiboki1234/kiboengine/releases/latest). En Mac todavía no funciona.

1. Instálalo y elige dónde guardar los modelos, mejor en tu SSD más rápido. El programa no está firmado, así que Windows puede mostrar un aviso.
2. Deja que mida tu PC. Tarda menos de un minuto y elige los ajustes.
3. En **Biblioteca**, descarga un modelo. Gemma 4 26B es un buen comienzo. También puedes usar los que ya tengas de LM Studio u Ollama.
4. En **Texto**, escribe tu primera pregunta. En un portátil, conecta el cargador.

## Qué puedes hacer

| | |
|---|---|
| ![Agente que cambia un archivo](imagenes/agentes.png) | ![Modelo 3D de un dragón](imagenes/modelos3d.png) |
| **Agentes.** Trabajan en una carpeta que eliges, muestran cada paso y piden permiso antes de cambiar algo | **3D.** De una imagen a un objeto que puedes girar y descargar |
| ![Imagen creada con Qwen-Image](imagenes/crear-imagenes.png) | ![Biblioteca de modelos](imagenes/biblioteca.png) |
| **Imágenes y vídeo.** A partir de un texto, con una NVIDIA de 4 GB o más | **Biblioteca.** Dice qué modelos van bien en tu PC antes de descargarlos |

Además conversa con fotos, lee textos en voz alta, pasa grabaciones a texto y resume las conversaciones largas sin borrar el original. Otros programas de tu PC pueden usar los modelos con el formato de la API de OpenAI. [La guía de la aplicación](docs/APLICACION.md) lo explica todo.

## Cuánto corre

En un portátil con Ryzen 7 5800U, 16 GB de RAM y una RTX 3050 Ti de 4 GB. Un token es una palabra corta o parte de una larga.

| Modelo | Resultado |
|---|---|
| Gemma 4 26B, modo ultra | Entre 14,8 y 16,4 tokens/s |
| Qwen 3.6 35B, modo ultra | Entre 11,9 y 13,2 tokens/s |
| Loyal 6GB, modo ultra | 6,9 tokens/s |
| gpt-oss-20b, modo ultra | 6,5 tokens/s |
| gpt-oss-120b, 65 GB | Entre 1,8 y 2,5 tokens/s. Lo más rápido, con parte del modelo copiada en un segundo SSD |
| Imagen de 1.328 × 1.328 con Qwen-Image 2512 | Unos 4 minutos |
| Vídeo de 5 segundos a 832 × 480 con Wan 2.2 A14B | 19 minutos |
| Objeto 3D con color, con TripoSG | Unos 3 minutos |

Son medidas de una o dos ejecuciones en un solo equipo, y bajan si hay menos RAM libre. Están todas, con su comparación con llama.cpp y sus límites, en [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Cómo funciona

Un modelo de expertos tiene miles de bloques de pesos y usa unos pocos en cada token. El motor lee los que hacen falta, se adelanta a los probables y guarda en la RAM y en la tarjeta los más usados. En los modelos de expertos comprobados, la respuesta es la misma.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/arch-oscuro.png">
  <img alt="Arquitectura de KiboEngine: la pregunta, el reparto, los cuatro motores (núcleo propio, llama.cpp, PyTorch y sherpa-onnx) y el recorrido de cada token en el núcleo propio" src="imagenes/informe/arch-claro.png" width="720">
</picture>

### Qué motor ejecuta cada modelo

KiboEngine no lo calcula todo con código propio. Usa cuatro caminos:

| Modelos | Quién calcula | Qué pone KiboEngine |
|---|---|---|
| Gemma 4, Qwen 3.5 y 3.6 con expertos, gpt-oss, Qwen3 con expertos, OLMoE, Loyal, Unlimited-OCR y Whisper | Su motor propio | Todo |
| Las demás familias de texto en GGUF | [llama.cpp](https://github.com/ggml-org/llama.cpp), de licencia MIT | El reparto entre tarjeta, RAM y disco, los límites de memoria y la aplicación |
| Texto a voz y los demás modelos de audio, en ONNX | [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), de licencia Apache 2.0 | El corte y el volumen del audio, los números y la pronunciación del español, y la aplicación |
| Modelos sin expertos y sin comprimir, imágenes, vídeo y 3D | PyTorch | La carga por bloques, para que quepan en poca memoria |

**Por qué dos motores de texto.** llama.cpp rinde mejor cuando el modelo cabe en la memoria. KiboEngine parte de lo contrario: el modelo no cabe. Por eso su motor lee del disco varios expertos a la vez, guarda en la RAM los que más se usan y se adelanta a los que harán falta. Escribir una ficha propia lleva trabajo y solo compensa donde gana. En lo demás, llama.cpp conoce casi todas las familias y es excelente.

**Qué está probado.** Con llama.cpp se han medido tres familias en un PC real: GLM-4.7-Flash, Qwen 3.6 y Qwen3-Next. La versión que usamos reconoce unas 190 arquitecturas, no todas para conversar, y no se han probado una a una.

**Quién gana.** Depende. Con Qwen3 30B, el motor propio contesta antes las preguntas cortas, y llama.cpp bien repartido lee mejor los textos largos. Las cifras están en [la comparación](docs/RESULTADOS.md#velocidad-al-escribir).

## Qué necesitas

| | Mínimo | Recomendado |
|---|---|---|
| Sistema | Windows 10 u 11 de 64 bits, o Linux en versión experimental | Windows 11 |
| Procesador | x86-64 con AVX2 | 8 núcleos |
| RAM | 8 GB, solo con algunos modelos | 16 GB o más |
| Disco | SSD con sitio para el modelo | SSD NVMe. Un segundo SSD interno ayuda con los modelos que no caben en la RAM |
| Tarjeta | Ninguna para conversar | NVIDIA de 4 GB o más. Es obligatoria para imágenes y vídeo |
| Internet | Solo para descargar modelos y componentes | |

No hacen falta Python, CUDA ni permisos de administrador. Las tarjetas AMD e Intel solo se usan con los modelos que ejecuta llama.cpp, y no se han probado. Los mínimos son los que comprueba la aplicación, no equipos medidos.

<details>
<summary><b>Qué pide cada modelo</b></summary>

| Modelo | Para qué | Descarga | RAM del PC desde | Tarjeta |
|---|---|---|---|---|
| Gemma 4 26B | Conversar. El más rápido | 14,5 GB | 8 GB | Opcional |
| gpt-oss-20b | Conversar | 13,8 GB | 8 GB | Opcional |
| Qwen3 30B, 4 bits | Conversar | 18,6 GB | 8 GB justos, mejor 16 | Opcional |
| Qwen3 Coder 30B, 4 bits | Programar. Todavía sin medir | 18,6 GB | 8 GB justos, mejor 16 | Opcional |
| Unlimited-OCR | Leer fotos y PDF escaneados, con un agente | 6,7 GB | 8 GB | Opcional |
| Otros modelos de texto en GGUF | Lo que sepa hacer cada uno, con llama.cpp repartido por KiboEngine | Según el modelo | Que quepa entre RAM y tarjeta, salvo los de expertos | Opcional |
| OLMoE 7B | Conversar, mejor en inglés | 13,8 GB | 8 GB | Opcional |
| Loyal 6GB | Conversar | 6,2 GB | 12 GB | Opcional |
| gpt-oss-120b | Conversar. El más capaz | 65,3 GB | 8 GB justos, mejor 16 | Opcional |
| Qwen-Image 2512 | Imágenes | 58,6 GB | 8 GB | NVIDIA de 4 GB |
| Wan 2.2 A14B | Vídeo | 72,8 GB | 8 GB | NVIDIA de 4 GB |
| TripoSG y Hunyuan3D-2mv | 3D | 8 y 5 GB | 8 GB, mejor 12 | Muy recomendable: sin ella puede tardar horas |

Imágenes, vídeo, 3D y los modelos sin expertos usan además PyTorch. La aplicación lo descarga con un botón: unos 2,5 GB, que ocupan 4,7. Para eso se recomienda el controlador de NVIDIA 551.61 o posterior, y el 572.61 con las tarjetas RTX 50. En Linux, el 550.54 y el 570.26.

Hunyuan3D-2mv tiene una licencia propia que no permite usarlo en la Unión Europea, el Reino Unido ni Corea del Sur.

</details>

<details>
<summary><b>Si tienes un segundo SSD</b></summary>

Una copia de parte del modelo en otro SSD permite leer de los dos a la vez. La aplicación la prepara sola si compensa. Para hacerla a mano, conversa primero con el modelo, para saber qué expertos conviene copiar, y ejecuta:

```
python -m kiboengine.core.twin models/gpt-oss-120b E:/kibo --gb 15
```

Tiene que ser otro disco físico, no otra partición del mismo. Con gpt-oss-120b, la velocidad subió un 20 y un 28 % en dos sesiones.

</details>

## En tu propia aplicación

El motor es también una librería de Python. No necesita PyTorch con los modelos de expertos, y el modelo se descarga aparte.

```
pip install kiboengine
```

```python
from kiboengine import Engine

def precio(producto: str) -> str:
    """Da el precio actual de un producto."""
    return mi_base_de_datos[producto]

with Engine("models/gpt-oss-20b") as engine:
    for text in engine.chat("Explícame qué es un agujero negro"):
        print(text, end="", flush=True)

    print(engine.run("¿Qué cuesta más, el café o el cacao?", tools=[precio]))
```

Trae herramientas para leer y cambiar archivos, consultar tablas, ejecutar código y buscar en internet, y se conecta a servidores MCP. También mira imágenes, responde muchas preguntas a la vez, habla y escucha. Hay [ejemplos animados en la web](https://kiboki1234.github.io/kiboengine/#libreria) y una [guía completa](docs/LIBRERIA.md).

Un agente en la terminal:

```
kiboengine agente models/gpt-oss-20b --carpeta CARPETA
```

## Colaborar

Casi todo se ha probado en un solo PC, así que **probarlo en otro ya es una gran ayuda**, sepas programar o no:

- **En Linux:** abre la versión experimental y [cuenta cómo fue](https://github.com/kiboki1234/kiboengine/issues/new?template=linux.yml). Hay una [lista de tareas](docs/LINUX.md#cómo-ayudar).
- **En cualquier sistema:** en **Este PC**, pulsa **Medir mi PC** y comparte el informe. No incluye tu nombre, tus carpetas ni tus conversaciones.
- **Programando:** tarjetas AMD e Intel, y más familias de modelos. Empieza por [CONTRIBUTING.md](CONTRIBUTING.md).

<details>
<summary><b>Ejecutarlo desde el código</b></summary>

Con Python 3.10 o posterior de 64 bits:

```
git clone https://github.com/kiboki1234/kiboengine
cd kiboengine
python -m venv .venv
.venv\Scripts\activate          en Linux: source .venv/bin/activate
pip install -e ".[app]"
python -m kiboengine
```

Con eso ya se puede conversar con los modelos de expertos. Para imágenes, vídeo, 3D y modelos densos hace falta además PyTorch:

```
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[app,crear]"
```

</details>

## Documentación

| Documento | Contenido |
|---|---|
| [docs/APLICACION.md](docs/APLICACION.md) | La aplicación, cómo se adapta a cada equipo y la API local |
| [docs/LINUX.md](docs/LINUX.md) | La versión experimental para Linux y qué falta |
| [docs/LIBRERIA.md](docs/LIBRERIA.md) | Usar el motor en tu propia aplicación, sin la ventana |
| [docs/RESULTADOS.md](docs/RESULTADOS.md) | Todas las cifras, los gráficos y las limitaciones |
| [docs/MOTOR.md](docs/MOTOR.md) | Piezas del motor y cómo añadir una familia de modelos |
| [docs/MODELOS3D.md](docs/MODELOS3D.md) | De una imagen a un modelo 3D |
| [micro/README.md](micro/README.md) | KiboMicro: gpt-oss completo con menos de 200 KB de RAM |
| [artifacts](artifacts) | Las medidas originales de los gráficos |

## Trabajos parecidos

Leer expertos desde el SSD no es una idea exclusiva de este proyecto. [Zorlo](https://scholarbro.com/p/489538-zorlo-running-large-mixture-of-experts-models-on-low-ram-pcs-by-strea) y [ExpertStream](https://github.com/arancool3000/expertstream) siguen el mismo enfoque. [Colibri](https://github.com/JustVugg/colibri) es el más parecido y admite más modelos y equipos. [Strata](https://github.com/niko1221/strata) reparte los expertos entre la tarjeta y la RAM, y es mucho más amplio. [llama.cpp](https://github.com/ggml-org/llama.cpp) es la referencia con la que se compara.

## Autores

Andres Espin, Claude Opus 5.6 y GPT Astra 3.6. Los dos últimos son modelos de IA.

## Licencia

[Apache 2.0](LICENSE). Copyright 2026 Andres Espin. En resumen:

- Puedes usarlo, modificarlo y distribuirlo, también en productos comerciales y de código cerrado.
- Si lo distribuyes, incluye la licencia y el archivo [NOTICE](NOTICE), y señala los archivos que hayas cambiado.
- Quien aporta código concede también el uso de sus patentes sobre ese código.
- No permite usar el nombre KiboEngine como marca propia, y se ofrece sin garantía.

Vale el texto de la licencia, no este resumen. Los modelos de IA y los programas de terceros tienen sus propias licencias: la aplicación muestra la de cada modelo antes de descargarlo, y `AVISOS.txt`, en la carpeta instalada, enumera los componentes.
