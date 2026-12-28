# Cambios

## Sin publicar

- El motor se puede usar como librería: `from kiboengine import Engine`. Ver [docs/LIBRERIA.md](docs/LIBRERIA.md).
- `pip install` instala solo el motor. La aplicación es el extra `app`.
- `temperature`, `top_p` y `seed` en la librería y en el servidor. Antes el servidor los ignoraba.
- El servidor avisa con `finish_reason: "length"` cuando la respuesta llega al límite de tokens.
- Corregido: con `tokenizers` 1.0 no se podía conversar en una instalación nueva con pip.

## 0.26.4, 27 de diciembre de 2026

Primera versión del repositorio público.

- Licencia Apache 2.0.
- Conversación con gpt-oss, Gemma 4 26B, OLMoE, Qwen3-MoE y Loyal 6GB leyendo los pesos desde el SSD.
- Textos largos leídos por bloques en la tarjeta y guardados en el SSD.
- Conversaciones largas resumidas en un grafo, sin borrar el original.
- Imágenes con Qwen-Image 2512, vídeo con Wan 2.2 y 3D con TripoSG y Hunyuan3D-2mv.
- Ajustes del motor explicados y medidos en cada equipo.
