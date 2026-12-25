import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = "https://huggingface.co/datasets/hindavipatil/scamshield-dataset/resolve/99c53ecbbb6fa6c1cc594e2b5890efe592e4fc2d/"
FILES = {
    "train.jsonl": "418b1d7af29945135284d4293230c75b26c3bccd3dda5382caf730fbc0e49cbf",
    "val.jsonl": "12a8a8dc62de78aeb4881a902bb0e829134f1e6f277ade90b02743134112789f",
    "test.jsonl": "a3a569a69529fe3398445bdd31046bfbcc19755c6b87f1133c8ed6c0134cdd6c",
}
LANG = {"English": "en", "Hindi": "hi", "Hinglish": "hinglish"}


def expanded():
    for name, digest in FILES.items():
        path = Path("data", name)
        if not path.exists():
            urllib.request.urlretrieve(ROOT + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}")
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                yield dict(text=row["text"], label=row["is_scam"],
                           language=LANG[row["language"]], source=row["source_dataset"])
