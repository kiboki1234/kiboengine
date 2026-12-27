import json
import struct

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from kiboengine.shape import color, mesh
from kiboengine.shape.image import advice, prepare
from kiboengine.shape.model import Blocks


def ball(points):
    # Una esfera grande y otra pequeña cerca de su borde.
    big = 0.6 - points.norm(dim=1)
    small = 0.05 - (points - torch.tensor([0.0, 0.8, 0.0])).norm(dim=1)
    return 20 * torch.maximum(big, small)


@pytest.mark.parametrize("resolution", [64, 128, 256])
def test_surface_is_closed_and_measures_the_right_volume(resolution):
    asked = 0

    def count(points):
        nonlocal asked
        asked += len(points)
        return ball(points)

    v, f = mesh.surface(count, resolution)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    # Malla cerrada y orientada: cada arista se recorre una vez en cada sentido.
    forward, n = np.unique(edges, axis=0, return_counts=True)
    assert (n == 1).all()
    assert np.array_equal(forward, np.unique(edges[:, ::-1], axis=0))
    volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
    expected = 4 / 3 * np.pi * (0.6**3 + 0.05**3)
    assert volume == pytest.approx(expected, rel=0.02)
    if resolution == 256:
        assert asked < 0.35 * (resolution + 1) ** 3


def test_empty_shape_is_reported():
    with pytest.raises(ValueError, match="superficie"):
        mesh.surface(lambda p: -torch.ones(len(p)) * 5, 64)


def test_glb_is_well_formed(tmp_path):
    v, f = mesh.surface(ball, 64)
    mesh.write_glb(tmp_path / "a.glb", v, f)
    mesh.preview(tmp_path / "a.png", v, f, 64)
    raw = (tmp_path / "a.glb").read_bytes()
    magic, version, size, text = struct.unpack("<4sIII", raw[:16])
    assert (magic, version, size) == (b"glTF", 2, len(raw))
    scene = json.loads(raw[20 : 20 + text])
    assert scene["accessors"][2]["count"] == f.size


def test_streamed_blocks_equal_fixed_blocks(tmp_path):
    data = {f"blocks.{i}.{n}": torch.randn(4, 3) for i in range(3) for n in ("a.weight", "b.weight")}
    save_file(data | {"proj.weight": torch.randn(2, 2)}, tmp_path / "m.safetensors")
    size = 2 * 12 * 4
    w = Blocks(tmp_path / "m.safetensors", "blocks.", "cpu", torch.float32, budget=size * 2)
    assert w.report()["fixed"] == 2 and "proj.weight" in w.rest
    for _ in range(2):
        for i in range(3):
            assert torch.equal(w.get(i)["b.weight"], data[f"blocks.{i}.b.weight"])
        w.shrink()
    assert w.moved == size * 3  # Un bloque suelto en la primera vuelta y dos en la segunda.


def test_background_is_removed_and_object_centred(tmp_path):
    shade = np.linspace(200, 235, 300).astype(np.uint8)[:, None, None]
    image = Image.fromarray(np.broadcast_to(shade, (300, 400, 3)).copy())
    ImageDraw.Draw(image).ellipse((40, 100, 140, 200), fill=(200, 30, 30))
    image.save(tmp_path / "a.png")
    out, mask = prepare(tmp_path / "a.png")
    a = np.asarray(out)
    assert out.width == out.height and 110 <= out.width <= 130
    assert (a[0] == 255).all() and a[out.height // 2, out.width // 2, 0] == 200
    noise = np.random.default_rng(0).integers(0, 255, (30, 30, 3), np.uint8)
    Image.fromarray(noise).resize((300, 300), Image.NEAREST).save(tmp_path / "b.png")
    with pytest.raises(ValueError, match="fondo"):
        prepare(tmp_path / "b.png")


def test_colour_recovers_camera_and_fills_the_hidden_side():
    def body(p):
        ball = 0.45 - (p * torch.tensor([1.0, 0.8, 0.6])).norm(dim=1)
        nose = 0.2 - (p - torch.tensor([0.0, 0.2, 0.75])).norm(dim=1)
        return 20 * torch.maximum(ball, nose)

    v, f = mesh.surface(body, 128)
    n = mesh.normals(v, f)
    truth = np.where(v[:, 1:2] > 0, [220, 40, 40], [40, 60, 210]).astype(float)
    pose = np.array([np.radians(35), np.radians(12), 0, 0.15, 0, 0, 0])
    size = 256
    x, y, z = color.camera(v, pose)
    x, y = color.place(x, y, np.array([30.0, 40, 226, 216]))
    order = np.argsort(z)
    image, mask = np.full((size, size, 3), 255, np.uint8), np.zeros((size, size), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            image[y[order].astype(int) + dy, x[order].astype(int) + dx] = truth[order]
            mask[y.astype(int) + dy, x.astype(int) + dx] = True
    got, info = color.paint(
        v, f, n, Image.fromarray(image), Image.fromarray((mask * 255).astype(np.uint8))
    )
    assert info["silhouette_match"] > 0.93 and abs(info["azimuth"] - 35) < 12
    assert (np.abs(got - truth).max(1) < 60).mean() > 0.8


def test_glb_colours_are_linear(tmp_path):
    v, f = mesh.surface(ball, 64)
    colors = np.full((len(v), 3), 128, np.uint8)
    mesh.write_glb(tmp_path / "c.glb", v, f, colors)
    raw = (tmp_path / "c.glb").read_bytes()
    size = struct.unpack("<I", raw[12:16])[0]
    scene = json.loads(raw[20 : 20 + size])
    assert scene["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] == 3
    last = np.frombuffer(raw[-8:], "<u2")
    assert last[3] == 65535 and last[0] / 65535 == pytest.approx(0.2159, abs=0.001)


def test_more_photos_colour_what_the_first_one_hides():
    def body(p):
        return 20 * (0.45 - (p * torch.tensor([1.0, 0.8, 0.6])).norm(dim=1) + 0.1 * p[:, 1] * (p[:, 0] > 0))

    v, f = mesh.surface(body, 128)
    n = mesh.normals(v, f)
    truth = np.where(v[:, 2:] > 0, [220, 40, 40], [40, 60, 210]).astype(float)  # rojo delante, azul detrás

    def photo(degrees):
        x, y, z = color.camera(v, np.array([np.radians(degrees), 0, 0, 0.15, 0, 0, 0]))
        x, y, order = (x * 100 + 128).astype(int), (128 - y * 100).astype(int), np.argsort(z)
        image, mask = np.full((256, 256, 3), 255, np.uint8), np.zeros((256, 256), bool)
        for dx in (0, 1, 2):
            for dy in (0, 1, 2):
                image[y[order] + dy, x[order] + dx], mask[y + dy, x + dx] = truth[order], True
        return Image.fromarray(image), Image.fromarray((mask * 255).astype(np.uint8))

    def right(others):
        got, info = color.paint(v, f, n, *photo(0), others)
        return (np.abs(got - truth).max(1) < 60).mean(), info

    one, both = right({})[0], right(dict(atras=photo(180)))
    assert both[0] > one + 0.2 and both[1]["others"]["atras"]["used"]
    bar = Image.new("RGB", (256, 256), "green"), Image.new("L", (256, 256))
    bar[1].paste(255, (120, 10, 130, 240))
    wrong = right(dict(atras=bar))
    assert not wrong[1]["others"]["atras"]["used"] and abs(wrong[0] - one) < 0.01


def test_a_cropped_bust_keeps_its_shoulders(tmp_path):
    image = Image.new("RGB", (400, 400), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 280, 400, 400), fill=(25, 25, 28))  # chaqueta de lado a lado
    draw.rectangle((160, 290, 240, 400), fill=(252, 252, 252))  # camisa blanca hasta el borde
    draw.ellipse((120, 60, 280, 270), fill=(200, 150, 120))
    image.save(tmp_path / "busto.png")
    mask = np.asarray(prepare(tmp_path / "busto.png", 0)[1]) > 127
    size = len(mask)
    assert mask[int(size * 0.9)].mean() > 0.97 and mask[int(size * 0.2), : size // 5].mean() < 0.03


def test_a_photo_that_cuts_the_object_is_explained(tmp_path):
    image = Image.new("RGBA", (300, 300))
    ImageDraw.Draw(image).ellipse((60, -40, 240, 250), fill=(200, 80, 40, 255))
    image.save(tmp_path / "corte.png")
    assert "por arriba" in " ".join(advice(tmp_path / "corte.png")) and "pequeña" in " ".join(advice(tmp_path / "corte.png"))
    whole = Image.new("RGBA", (1000, 1000))
    ImageDraw.Draw(whole).ellipse((100, 100, 900, 900), fill=(200, 80, 40, 255))
    whole.save(tmp_path / "bien.png")
    assert advice(tmp_path / "bien.png") == []


def test_symmetry_plane_is_found_even_if_a_part_is_not_symmetric():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(60000, 3))
    n = p / np.linalg.norm(p, axis=1, keepdims=True)
    p = n * [0.4, 0.7, 0.5] * (1 + 0.15 * np.sin(6 * n[:, 1:2]) * np.abs(n[:, :1]))
    p[p[:, 1] > 0.45] += [0.2, 0, 0]  # la punta torcida del sombrero
    way, shift, alike = color.symmetry(p + [0.04, 0, 0], n)
    assert abs(np.degrees(np.arctan2(way[2], way[0]))) < 3 and abs(shift - 0.04) < 0.015 and alike > 0.2
