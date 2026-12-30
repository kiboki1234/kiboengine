import json
from pathlib import Path


def stop_ids(root):
    from .papers import papers

    root = papers(root)
    for name in ("generation_config.json", "config.json"):
        path = Path(root) / name
        if path.exists():
            eos = json.loads(path.read_text(encoding="utf-8")).get("eos_token_id")
            if eos is not None:
                return [eos] if isinstance(eos, int) else eos
    return []


def encode_chat(tok, prompt):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
    )
    return list(getattr(ids, "input_ids", ids))
