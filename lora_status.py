"""Read-only status check. Run on the same Kaggle server, in a separate kernel."""
import json
import subprocess
import time
from pathlib import Path

DIGEST = "d24ae0acfacf270f5bce3b82b8c0196e21ef60052513e641b798b1419046c510"


def status(root=Path("/kaggle/working"), proc=Path("/proc")):
    if not root.exists():
        print("Select a new Python kernel on the original Kaggle Jupyter server.")
        return
    print("Checked at", time.strftime("%H:%M:%S UTC", time.gmtime()))
    jobs = []
    for path in proc.glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if any(arg.rsplit(b"/", 1)[-1] == b"gpu.py" for arg in args) and b"lora" in args:
            jobs.append(path.parent.name)
            print("LoRA PID", path.parent.name, "smoke test" if b"--smoke" in args else "training or evaluation")
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used",
                              "--format=csv"], capture_output=True, text=True, timeout=8)
        print(gpu.stdout.strip() or "GPU status unavailable")
    except (OSError, subprocess.TimeoutExpired):
        print("GPU status unavailable")
    checkpoint = root / "checkpoints" / f"Llama-3.2-3B-Instruct-lora-{DIGEST[:12]}.pt"
    folder = root / "results/lora"
    metrics = folder / "metrics.json"
    archive = root / "finguard-lora.zip"
    for path in [checkpoint, folder / "adapter_model.safetensors", metrics, archive, root / "comparison.json"]:
        if path.is_file():
            info = path.stat()
            print(path.name, info.st_size, "bytes, modified", round((time.time()-info.st_mtime)/60,1), "min ago")
    if jobs:
        print("Do not rerun training. Check again in a few minutes and compare GPU use and timestamps.")
        if (folder / "adapter_model.safetensors").exists() and not metrics.exists():
            print("An adapter exists. Evaluation can run without progress logs.")
    elif metrics.exists():
        try:
            result = json.loads(metrics.read_text())
            if result["mode"] != "lora" or result["split_sha256"] != DIGEST:
                raise ValueError
            print("LoRA evaluation finished. Test macro-F1", result["test"]["macro_f1"])
            print("Download the result files." if archive.exists() else
                  "Preserve results/lora. Only the packaging step remains.")
        except (ValueError, KeyError, TypeError):
            print("Metrics incomplete or from another run. Preserve the files and check the session.")
    elif checkpoint.exists():
        print("No LoRA process visible. Download the .pt now. Confirm the original job stopped before resuming with REQUIRE_RESUME = True.")
    else:
        print("No LoRA process or saved progress visible here. Verify this is the original server before starting another run.")


if __name__ == "__main__":
    status()
