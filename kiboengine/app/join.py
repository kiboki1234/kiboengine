"""Une las escenas de un vídeo en un solo archivo, sin cargarlo entero en la memoria."""

import os
import sys

import imageio.v2 as imageio

SAME = "sigue="  # la escena arranca con el último fotograma de la anterior, que no debe verse dos veces


def join(target, cover, parts):
    parts = [str(p) for p in parts]
    with imageio.get_reader(parts[0]) as first:
        fps = first.get_meta_data()["fps"]
    part, count = str(target) + ".part.mp4", 0
    with imageio.get_writer(part, fps=fps, codec="libx264", quality=9, macro_block_size=1, output_params=["-movflags", "+faststart"]) as out:
        for n, path in enumerate(parts):
            with imageio.get_reader(path.removeprefix(SAME)) as source:
                for i, frame in enumerate(source):
                    if not i and path.startswith(SAME):
                        continue
                    out.append_data(frame)
                    if n == 0 and i in (0, 8):
                        imageio.imwrite(cover, frame)
                    count += 1
    os.replace(part, target)
    return count


if __name__ == "__main__":
    join(sys.argv[1], sys.argv[2], sys.argv[3:])
