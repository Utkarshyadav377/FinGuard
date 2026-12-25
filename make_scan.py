"""Stage the private adapter in bounded notebook cells for remote VS Code kernels."""
import base64
import hashlib
import json
from pathlib import Path


def build():
    cells = []

    def add(text, hidden=False, markdown=False):
        cell = dict(id=f"scan-{len(cells)}", metadata={}, source=text.splitlines(True),
                    cell_type="markdown" if markdown else "code")
        if not markdown:
            cell.update(outputs=[], execution_count=None)
        if hidden:
            cell["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    add("""# FinGuard · QLoRA inference
Private notebook with embedded trained weights. Connect to a Kaggle GPU with Internet. Run all cells once, then rerun only the last cell for new messages. The model stays in GPU memory. Shut this kernel down before starting LoRA. Use synthetic messages only on a remote kernel.""", markdown=True)
    add('''from pathlib import Path
import base64, hashlib, json, os, subprocess, sys, tempfile
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select the Kaggle GPU kernel first.")
scratch = tempfile.TemporaryDirectory(prefix="fg-scan-", dir="/tmp")
os.chdir(scratch.name)
parts = {}
''')
    payload = Path("build/finguard-qlora.zip").read_bytes()
    for index, start in enumerate(range(0, len(payload), 750000)):
        text = base64.b64encode(payload[start:start+750000]).decode()
        add(f"parts[{index}] = base64.b64decode({text!r})", hidden=True)
    setup = f'''archive = Path("finguard-qlora.zip")
archive.write_bytes(b"".join(parts[k] for k in sorted(parts)))
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "{hashlib.sha256(payload).hexdigest()}", "Run all staging cells first"
'''
    for file in ("adapters.py", "finguard.py", "corpus.py", "metrics.py", "cloud.txt"):
        setup += f"Path({file!r}).write_text({Path(file).read_text()!r})\n"
    add(setup, hidden=True)
    add('''from getpass import getpass
os.environ.update(USE_TF="0", USE_FLAX="0")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "cloud.txt"], check=True)
sys.path.insert(0, scratch.name)
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = getpass("Approved Hugging Face read token: ").strip()
if not os.environ["HF_TOKEN"]:
    raise RuntimeError("A read token is required.")
from adapters import load_adapter
from finguard import analyze
classifier, cutoff = load_adapter(archive, "qlora", "cuda")
print("Ready", classifier.backend, "threshold", cutoff)
''')
    add('''message = "Bank login karte waqt screen share karo"
print(json.dumps(analyze(message, classifier, cutoff), ensure_ascii=False, indent=2))
''')
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata={"kernelspec": {"display_name":"Python 3","name":"python3","language":"python"}})
    Path("build/scan.ipynb").write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    build()
