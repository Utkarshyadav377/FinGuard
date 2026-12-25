"""Create a private, self-contained Kaggle notebook from the same experiment bundle."""
import json
from pathlib import Path


def build_kaggle(notebook):
    cells = notebook["cells"]
    def source(idx, text):
        cells[idx]["source"] = text.splitlines(True)

    source(0, """# FinGuard · Llama 3.2 3B Instruct
Keep this notebook private. It contains 40,000 prepared messages. Enable Internet, select a T4 GPU and attach an HF_TOKEN secret with approved Llama access. Only the first GPU is used.

For recovery attach your own saved checkpoint or prior notebook output before starting. Set REQUIRE_RESUME below to prevent an accidental fresh run. Download the checkpoint during long sessions or save a version with outputs. Temporary working files can disappear when a session ends.""")
    source(1, """import os
from pathlib import Path
from tempfile import TemporaryDirectory
output = Path("/kaggle/working")
scratch = TemporaryDirectory(dir="/tmp", prefix="finguard-")
os.chdir(scratch.name)
""" + "".join(cells[1]["source"]) + "\n")
    setup = "".join(cells[2]["source"])
    # Share the checked extraction, pip install and redacted subprocess runner.
    setup = setup[:setup.index('if not bundle.exists():')] + setup[setup.index('with zipfile.ZipFile'):]
    setup = setup[:setup.index('modes =')] + '''MODE = "qlora"  # choose "lora" for a separate run
REQUIRE_RESUME = False
assert MODE in ("qlora", "lora")
modes = [MODE]
checkpoint_dir = output / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
print("Selected mode", MODE)
''' + setup[setup.index('bundle = Path'):]
    setup = setup[:setup.index('from getpass')] + '''from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN").strip()
'''
    source(2, setup)
    source(3, '''import shutil

def restore(mode, digest, directory, inputs, required=False):
    filename = f"Llama-3.2-3B-Instruct-{mode}-{digest[:12]}.pt"
    target = directory / filename
    paths = ([target] if target.is_file() else []) + sorted(inputs.rglob(filename))
    if not paths:
        if required:
            raise FileNotFoundError(f"Attach your own {filename} as input first.")
        print("No checkpoint found. Starting fresh.", filename)
        return False
    def progress(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"][2:4] != (mode, digest):
            raise ValueError("Checkpoint mode or dataset mismatch")
        return state["next_batch"]
    step, _, path = max((progress(p), -i, p) for i, p in enumerate(paths))
    if path != target:
        temp = target.with_suffix(".tmp")
        shutil.copyfile(path, temp)
        temp.replace(target)
    print("Resuming at batch", step, "from", path)
    return True

resume = restore(MODE, local["split_sha256"], checkpoint_dir, Path("/kaggle/input"), REQUIRE_RESUME)
''' + "".join(cells[3]["source"]))
    source(4, '''# Recheck for a more recent checkpoint if this cell is rerun after interruption.
resume = restore(MODE, local["split_sha256"], checkpoint_dir, Path("/kaggle/input"), REQUIRE_RESUME)
run("-u", "gpu.py", MODE, "--checkpoint-dir", str(checkpoint_dir),
    "--output-dir", str(output / "results"), *(["--resume"] if resume else []))''')
    source(5, '''folder = output / "results" / MODE
result = json.loads((folder / "metrics.json").read_text())
assert result["split_sha256"] == local["split_sha256"] and result["mode"] == MODE
for name, scores in {**local["models"], MODE: result}.items():
    print(name, "macro-F1", {k: round(scores[k]["macro_f1"], 4) for k in ("test", "challenge")})
archive = output / f"finguard-{MODE}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    z.write("reports/local.json")
    for path in folder.rglob("*"):
        if path.is_file():
            z.write(path, path.relative_to(output))
print("Download", archive, "and the separate .pt in", checkpoint_dir)
''')
    notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python",
                                         "name": "python3"}, "accelerator": "GPU"}
    Path("build/kaggle.ipynb").write_text(json.dumps(notebook, indent=1))

    # The VS Code notebook runs on the Kaggle Jupyter server, with no browser UI calls.
    source(0, """# FinGuard · VS Code with Kaggle GPU
Open this file on your Mac. Select the existing Kaggle Jupyter server using its private VS Code URL. Enable Internet and a GPU in Kaggle. Keep the URL and notebook private.

Run all cells. Enter your Hugging Face read token only in the hidden prompt. QLoRA uses GPU 0. Set MODE to "lora" for a separate run. To resume, attach your checkpoint as Kaggle input or place it in /kaggle/working/checkpoints and set REQUIRE_RESUME to True.

Download the checkpoint during training and the final ZIP from Kaggle before ending the session. Saving this local notebook does not copy remote files.""")
    source(1, """from pathlib import Path
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Select the Kaggle Jupyter server in VS Code before running this notebook.")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in your Kaggle session and reconnect.")
print("Remote kernel ready:", torch.cuda.get_device_name(0))
""" + "".join(cells[1]["source"]))
    source(2, setup[:setup.index("from kaggle_secrets")] + '''from getpass import getpass
if not os.environ.get("HF_TOKEN"):
    token = getpass("Hugging Face read token for approved Llama access: ").strip()
    if not token:
        raise RuntimeError("Enter a token from your approved Hugging Face account.")
    os.environ["HF_TOKEN"] = token
    del token
''')
    source(5, "".join(cells[5]["source"]) + '''
from IPython.display import FileLink, display
# Relative links work in clients serving the Kaggle working directory.
os.chdir(output)
display(FileLink(archive.name))
for checkpoint in checkpoint_dir.glob(f"*-{MODE}-{local['split_sha256'][:12]}.pt"):
    display(FileLink(str(checkpoint.relative_to(output))))
os.chdir(scratch.name)
''')
    Path("build/vscode.ipynb").write_text(json.dumps(notebook, indent=1))
