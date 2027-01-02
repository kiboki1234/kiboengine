# KiboEngine en Linux: versión experimental

Es la misma aplicación que en Windows, en un solo archivo. **Buscamos gente que la pruebe y la mejore.** El autor trabaja en Windows y todavía no la ha probado en un PC con Linux y tarjeta NVIDIA.

## Abrirla

1. Descarga `KiboEngine-VERSIÓN-x86_64.AppImage` desde [Releases](https://github.com/kiboki1234/kiboengine/releases).
2. Dale permiso de ejecución: en sus propiedades, o con `chmod +x KiboEngine-*.AppImage`.
3. Ábrelo con doble clic o desde la terminal.

Necesita un procesador x86-64 con AVX2 y un sistema de 2022 o posterior: Ubuntu 22.04, Debian 12, Fedora 36 o similares. La ventana usa Chrome, Chromium, Edge o Brave. Si no tienes ninguno, se abre en tu navegador.

Los modelos, chats y creaciones se guardan en `~/KiboEngine`. Para usar otra carpeta: `./KiboEngine-….AppImage --home /ruta`. En **Ajustes, General** puedes añadirla al menú de aplicaciones.

Si dice que falta FUSE, ábrela así: `./KiboEngine-….AppImage --appimage-extract-and-run`.

También funciona en la terminal: `./KiboEngine-….AppImage agente MODELO --carpeta CARPETA`.

**Para quitarla:** borra el archivo, `~/.local/share/KiboEngine`, `~/.kiboengine` y, si no quieres conservar tus modelos y chats, `~/KiboEngine`. Si la añadiste al menú, también `~/.local/share/applications/kiboengine.desktop`.

Con Python, sin el AppImage: `pip install "kiboengine[app]"` y `kiboengine app --home CARPETA`.

## Qué está probado

| | Estado |
|---|---|
| Abrir la ventana y el servidor | Probado en Ubuntu 24.04 sin pantalla real. El servidor, también con las bibliotecas de Ubuntu 22.04 |
| Medir el equipo | Probado en un servidor, sin tarjeta |
| Conversar con llama.cpp | Probado con un modelo pequeño, en el procesador |
| Leer en voz alta | Probado con una voz de Piper |
| Núcleo propio | Pruebas automáticas con modelos en miniatura, en cada cambio |
| Modelos grandes, como gpt-oss o Gemma 4 | **Sin probar** |
| Tarjeta NVIDIA | **Sin probar** con una tarjeta real |
| PyTorch, imágenes, vídeo y 3D | **Sin probar** |
| Velocidad frente a Windows | **Sin medir** |
| Micrófono, otros escritorios y Wayland | **Sin probar** |

## Cómo ayudar

**Sin programar.** Ábrela, pulsa **Este PC, Medir mi PC**, conversa con un modelo y [cuenta cómo fue](https://github.com/kiboki1234/kiboengine/issues/new?template=linux.yml). Saber que algo funciona ayuda tanto como un fallo.

**Programando.** Estas son las tareas que más falta hacen, de menor a mayor:

1. **Consumo de energía.** `kiboengine/app/energy.py` no lee la batería ni el consumo en Linux. Están en `/sys/class/power_supply` y en RAPL.
2. **Temperatura y ventana de carga.** En Windows hay una ventana mientras se prepara; en Linux, nada.
3. **Probar la tarjeta.** `kiboengine/swarm_gpu.py` abre `libcuda.so.1`. Falta comprobar que da los mismos tokens que el procesador.
4. **Lectura del disco.** En Windows el núcleo lee sin la caché del sistema. En Linux usa `pread`, que pasa por ella (`read_at` en `kiboengine/swarm.cpp`). Hay que medir si conviene `O_DIRECT` o `io_uring`, y cuánta RAM queda libre en cada caso.
5. **Otros formatos.** Flatpak, un paquete para Arch o una versión para ARM. El núcleo ya se compila para ARM.

Antes de empezar una tarea grande, abre un issue para no repetir trabajo. Lo demás está en [CONTRIBUTING.md](../CONTRIBUTING.md).

## Construir el AppImage

Con `mksquashfs`, `uv` y los archivos que indica la cabecera del programa:

```
python scripts/build_appimage.py --work CARPETA --llama PAQUETE --runtime runtime-x86_64 --gomp libgomp.so.1
```
