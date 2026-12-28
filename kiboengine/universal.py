"""Modo universal: modelos de texto sin ficha propia, ejecutados por bloques con PyTorch.

Usa la implementación de ``transformers`` sin cambiarla. Los bloques que caben se quedan en la GPU,
los siguientes en RAM y el resto se lee del SSD en cada pasada. El orden de los bloques es siempre
el mismo, así que mientras se calcula uno ya se está leyendo el siguiente.

Es más lento que el motor de expertos: un modelo denso necesita todos sus pesos en cada palabra.
No ejecuta código descargado con el modelo.

    python -m kiboengine.universal models/MODELO --prompt "Hola"
"""

import argparse
import json
import time
from pathlib import Path

import psutil
import torch
from torch import nn

from .core.store import MIB, Reader, Slot

FORMATS = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
FORMATS |= {"U8": torch.uint8, "I8": torch.int8, "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool}


class Unsupported(ValueError):
    pass


def skeleton(config, dtype):
    """El modelo con pesos sin memoria. Los datos calculados, como las frecuencias, son reales."""
    from transformers import AutoModelForCausalLM

    register = nn.Module.register_parameter

    def ghost(module, name, param):
        if param is not None and param.device.type != "meta":
            param = nn.Parameter(param.to("meta"), requires_grad=False)
        register(module, name, param)

    nn.Module.register_parameter = ghost
    try:
        # La inicialización aleatoria no toca pesos en "meta".
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=False)
    finally:
        nn.Module.register_parameter = register
    return model.eval()


def find_blocks(model):
    """La lista de capas: el ModuleList con más pesos."""
    lists = [(sum(p.numel() for p in m.parameters()), n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList)]
    if not lists:
        raise Unsupported("No encuentro la lista de capas del modelo")
    _, name, blocks = max(lists, key=lambda x: (x[0], -len(x[1])))
    return name, blocks


class Block:
    """Pesos de una capa. place: 'gpu', 'ram' o 'disco'."""

    def __init__(self, module, items):
        self.module, self.items = module, items  # [(submódulo, atributo, archivo, posición, forma, formato)]
        self.sizes = [shape.numel() * torch.empty(0, dtype=kind).element_size() for *_, shape, kind in items]
        self.bytes = sum(self.sizes)
        self.place, self.tensors, self.slot = "disco", None, None


class Universal(Reader):
    def __init__(self, root, *, device=None, vram_mib=None, ram_mib=None, readers=4):
        from transformers import AutoConfig

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        config = AutoConfig.from_pretrained(root, trust_remote_code=False, local_files_only=True)
        super().__init__(root, readers, 1)
        try:
            kinds = [v[3] for v in self.files.info.values() if v[3] in ("BF16", "F16", "F32")]
            if len(kinds) != len(self.files.info) or getattr(config, "quantization_config", None):
                raise Unsupported("El modo universal solo admite pesos sin cuantizar (BF16, F16 o F32)")
            self.dtype = FORMATS[max(set(kinds), key=kinds.count)]
            self.model = skeleton(config, self.dtype)
            self.place_weights(vram_mib, ram_mib)
        except BaseException:
            self.close()
            raise
        self.moved = 0

    def place_weights(self, vram_mib, ram_mib):
        model, info = self.model, self.files.info
        shape = {n: p.shape for n, p in model.named_parameters(remove_duplicate=False)}
        tied = {id(p): n for n, p in model.named_parameters() if n in info}
        source = {}
        for name, p in model.named_parameters(remove_duplicate=False):
            key = name if name in info else tied.get(id(p))
            if key is None and p is model.get_output_embeddings().weight:
                key = next((n for n, q in model.named_parameters() if q is model.get_input_embeddings().weight), None)
            if key not in info:
                raise Unsupported(f"Los pesos no siguen los nombres del modelo: falta {name}. Necesita una ficha propia")
            if tuple(info[key][2]) != tuple(shape[name]):
                raise Unsupported(f"{key} mide {info[key][2]} y el modelo espera {tuple(shape[name])}")
            source[name] = key
        unknown = set(info) - set(source.values()) - {n for n, _ in model.named_buffers()}
        if unknown:
            raise Unsupported(f"El archivo tiene pesos que el modelo no usa: {sorted(unknown)[0]}")
        for name, b in model.named_buffers():
            if name in info:
                b.data = self.tensor(name).to(b.dtype)
            elif b.device.type == "meta":
                raise Unsupported(f"No se puede reconstruir {name}")
        path, layers = find_blocks(model)
        self.blocks = []
        for i, layer in enumerate(layers):
            items = []
            for name, module in layer.named_modules():
                for attribute in module._parameters:
                    if module._parameters[attribute] is None:
                        continue
                    full = ".".join(x for x in (path, str(i), name, attribute) if x)
                    file, at, size, kind = info[source[full]]
                    self.number(file)
                    items.append((module, attribute, file, at, torch.Size(size), FORMATS[kind]))
            self.blocks.append(Block(layer, items))
        inside = {id(m) for layer in layers for m in layer.modules()}
        words = model.get_input_embeddings()
        for name, module in model.named_modules():
            if id(module) in inside:
                continue
            for attribute, p in list(module._parameters.items()):
                if p is None:
                    continue
                full = f"{name}.{attribute}" if name else attribute
                where = "cpu" if module is words else self.device  # la tabla de palabras espera en RAM
                value = self.tensor(source[full]).to(where, self.dtype)
                module._parameters[attribute] = nn.Parameter(value, requires_grad=False)
        for module in model.modules():
            for key, b in module._buffers.items():
                if b is not None:
                    module._buffers[key] = b.to(self.device)
        if self.device.type != "cpu":
            words.register_forward_pre_hook(lambda m, a: (a[0].to("cpu"), *a[1:]))
            words.register_forward_hook(lambda m, a, out: out.to(self.device))
        self.assign(vram_mib, ram_mib)
        for i, block in enumerate(self.blocks):
            block.module.register_forward_pre_hook(lambda m, a, i=i: self.enter(i))
            block.module.register_forward_hook(lambda m, a, out, i=i: self.leave(i))

    def tensor(self, name):
        kind = self.files.info[name][3]
        data = self.view(name)
        x = torch.from_numpy(data.view("int16") if kind == "BF16" else data)
        return x.view(torch.bfloat16) if kind == "BF16" else x

    def assign(self, vram_mib, ram_mib):
        """Reparto fijo: con un orden cíclico, cambiar de sitio los bloques no ahorraría lecturas."""
        biggest = max(b.bytes for b in self.blocks)
        free = 0
        if self.device.type == "cuda":
            free = torch.cuda.mem_get_info(self.device)[0] - 900 * MIB - biggest
        vram = max(0, free if vram_mib is None else vram_mib * MIB)
        spare = psutil.virtual_memory().available - 2 * biggest - 2048 * MIB
        ram = max(0, spare * 3 // 4 if ram_mib is None else ram_mib * MIB)
        streamed = []
        for i, b in enumerate(self.blocks):
            if self.device.type == "cuda" and b.bytes <= vram:
                vram -= b.bytes
                b.place, b.tensors = "gpu", [x.to(self.device, self.dtype) for x in self.load(b, Slot(b.sizes, self.engine))]
                self.attach(b, b.tensors)
            elif b.bytes <= ram:
                ram -= b.bytes
                b.place, b.tensors = "ram", self.load(b, Slot(b.sizes, self.engine))
            else:
                streamed.append(i)
        self.after = {i: streamed[(k + 1) % len(streamed)] for k, i in enumerate(streamed)}
        # Dos huecos: uno se calcula mientras el otro se llena.
        largest = [max(b.sizes[j] for b in self.blocks if len(b.sizes) > j) for j in range(max(len(b.sizes) for b in self.blocks))]
        self.holes = [Slot(largest, self.engine) for _ in range(min(2, len(streamed)))]
        if streamed:
            self.request(streamed[0])

    def request(self, i):
        """Empieza a leer un bloque si hay hueco."""
        b = self.blocks[i]
        if b.slot is None and self.holes:
            b.slot = self.holes.pop()
            b.slot.sizes = b.sizes
            b.slot.parts = [None] * len(b.sizes)
            b.slot.load(self.numbers, [(file, at) for _, _, file, at, _, _ in b.items], 0)

    def load(self, b, slot):
        if b.slot is not slot:
            slot.load(self.numbers, [(file, at) for _, _, file, at, _, _ in b.items], 0)
        if slot.finish() != Slot.DONE:
            raise OSError("No se pudo leer un bloque del disco")
        out = []
        for part, (*_, shape, kind) in zip(slot.parts, b.items, strict=False):
            out.append(torch.frombuffer(part, dtype=torch.uint8).view(kind).view(shape))
        return out

    def attach(self, b, tensors):
        for (module, attribute, *_), x in zip(b.items, tensors, strict=True):
            module._parameters[attribute] = nn.Parameter(x, requires_grad=False)

    def enter(self, i):
        b = self.blocks[i]
        if b.place == "gpu":
            return
        if b.place == "disco":
            self.request(i)
            tensors = self.load(b, b.slot)
        else:
            tensors = b.tensors
        self.attach(b, [x.to(self.device, self.dtype) for x in tensors])
        self.moved += b.bytes

    def leave(self, i):
        b = self.blocks[i]
        if b.place == "gpu":
            return
        for module, attribute, *_, shape, _ in b.items:
            module._parameters[attribute] = nn.Parameter(torch.empty(shape, device="meta", dtype=self.dtype), requires_grad=False)
        if b.place == "disco":
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)  # la copia ya no usa el hueco
            if self.after[i] != i:
                self.holes.append(b.slot)
                b.slot = None
                self.request(self.after[i])

    def summary(self):
        count = {p: [b.bytes for b in self.blocks if b.place == p] for p in ("gpu", "ram", "disco")}
        return {p: dict(blocks=len(v), mib=sum(v) // MIB) for p, v in count.items()}

    @torch.inference_mode()
    def generate(self, ids, count, stops=(), pick=None):
        """Genera token a token. Sin ``pick``, siempre el más probable."""
        x, cache = torch.tensor([ids], device=self.device), None
        for i in range(count):
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            last = out.logits[0, -1]
            token = int(last.argmax()) if pick is None else pick(last.float().cpu().numpy())
            yield token
            if token in stops or i == count - 1:
                return
            x = torch.tensor([[token]], device=self.device)


def main(argv=None):
    from tokenizers import Tokenizer

    from .swarm import chat
    from .tokens import stop_ids

    p = argparse.ArgumentParser(prog="kiboengine universal", description=__doc__.split("\n")[0])
    p.add_argument("model", type=Path)
    p.add_argument("--prompt", required=True)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--device")
    p.add_argument("--vram-mib", type=int)
    p.add_argument("--ram-mib", type=int)
    p.add_argument("--metrics", type=Path)
    a = p.parse_args(argv)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    try:
        ids = tok.encode(chat(a.model, a.prompt, "low"), add_special_tokens=False).ids
    except FileNotFoundError:  # modelo base, sin plantilla de conversación
        ids = tok.encode(a.prompt).ids
    with Universal(a.model, device=a.device, vram_mib=a.vram_mib, ram_mib=a.ram_mib) as m:
        print(f"Bloques: {m.summary()}", flush=True)
        out, shown, marks, start, before = [], "", [], time.perf_counter(), m.read_bytes
        for token in m.generate(ids, a.new_tokens, stop_ids(a.model)):
            out.append(token)
            marks.append(time.perf_counter() - start)
            text = tok.decode(out)
            if not text.endswith("\ufffd"):
                print(text[len(shown) :], end="", flush=True)
                shown = text
        report = dict(
            model=str(a.model),
            blocks=m.summary(),
            device=m.device.type,
            prompt_tokens=len(ids),
            tokens=out,
            text=shown,
            first_token_s=round(marks[0], 2),
            total_s=round(marks[-1], 2),
            tokens_per_s=round((len(out) - 1) / (marks[-1] - marks[0]), 3) if len(out) > 1 else None,
            read_gb=round((m.read_bytes - before) / 1e9, 2),
        )
    print("\n" + json.dumps({k: v for k, v in report.items() if k not in ("tokens", "text")}, indent=2))
    if a.metrics:
        a.metrics.parent.mkdir(parents=True, exist_ok=True)
        a.metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
