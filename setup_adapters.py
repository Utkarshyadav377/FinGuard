"""Download the pinned gated model once and verify the two dashboard classifiers."""
import sys
from getpass import getpass

from huggingface_hub import get_token, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from adapters import BASE, REV
from app import Scan, scan, unavailable


def setup():
    if any(unavailable(name) for name in ("qlora", "lora")):
        token = get_token()
        if not token:
            if not sys.stdin.isatty():
                raise SystemExit("Sign in locally with .venv/bin/hf auth login first.")
            token = getpass("Hugging Face read token for approved Llama access: ").strip()
        if not token:
            raise SystemExit("A read token is required.")
        print("Downloading shared Llama weights to the Hugging Face cache.", flush=True)
        try:
            snapshot_download(BASE, revision=REV, token=token, max_workers=1,
                              allow_patterns=["config.json", "model*.safetensors", "model.safetensors.index.json"])
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status in (401, 403):
                raise SystemExit("Access denied. Check the approved account and gated-model read permissions.") from None
            raise
    for name in ("qlora", "lora"):
        print("Checking", name, flush=True)
        result = scan(Scan(model=name, text="Bank login karte waqt screen share karo"))
        print(name, result["backend"], result["classification"], "cutoff", result["cutoff"], flush=True)


if __name__ == "__main__":
    setup()
