"""FinGuard loopback API and dashboard. Start with uvicorn app:app."""
import gc
import json
import math
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from adapters import BASE, REV, load_adapter
from finguard import analyze, clean

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
app = FastAPI(title="FinGuard", version="1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])
app.mount("/assets", StaticFiles(directory=ROOT / "dashboard"), name="assets")
NAMES = {"logistic": "Logistic Regression", "nb": "Naive Bayes",
         "qlora": "Llama 3.2 · QLoRA", "lora": "Llama 3.2 · LoRA"}
adapter_lock = Lock()


class Scan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=5000)
    model: Literal["logistic", "nb", "qlora", "lora"] = "logistic"


@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, error):
    return JSONResponse({"detail": "Select a supported model and enter 1–5,000 characters."}, 422)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "dashboard/index.html")


def unavailable(name):
    if name in ("nb", "logistic"):
        if not (BUILD / f"{name}.joblib").is_file():
            return "Run python finguard.py train to build the local classifiers."
        return None
    if not (BUILD / f"finguard-{name}.zip").is_file():
        return f"Place finguard-{name}.zip in the build directory."
    if not all(find_spec(lib) for lib in ("peft", "torch", "transformers", "huggingface_hub")):
        return "Install inference-requirements.txt to enable Llama."
    from huggingface_hub.constants import HF_HUB_CACHE
    folder = Path(HF_HUB_CACHE) / "models--meta-llama--Llama-3.2-3B-Instruct" / "snapshots" / REV
    index = folder / "model.safetensors.index.json"
    try:
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if shards and (folder / "config.json").is_file() and all((folder / s).is_file() for s in shards):
            return None
    except (ValueError, KeyError, OSError):
        pass
    return f"Download the approved {BASE} weights locally. See the dashboard instructions in README.md."


@app.get("/api/models")
def models():
    return {key: {"name": name, "setup": unavailable(key)} for key, name in NAMES.items()}


@app.get("/api/benchmarks")
def benchmarks():
    return json.loads((ROOT / "reports/comparison.json").read_text())


@lru_cache(maxsize=2)
def baseline(name):
    return joblib.load(BUILD / f"{name}.joblib")


_active = None


def adapter(name):
    global _active
    if not _active or _active[0] != name:
        _active = None
        gc.collect()
        _active = (name, load_adapter(BUILD / f"finguard-{name}.zip", name, local_only=True))
    return _active[1]


@app.post("/api/scan")
def scan(body: Scan):
    if not clean(body.text):
        raise HTTPException(422, "Enter a message before scanning.")
    issue = unavailable(body.model)
    if issue:
        raise HTTPException(503, issue)
    try:
        if body.model in ("nb", "logistic"):
            model, cutoff = baseline(body.model)
            result = analyze(body.text, model, cutoff)
        else:
            with adapter_lock:
                model, cutoff = adapter(body.model)
                result = analyze(body.text, model, cutoff)
        if not math.isfinite(result["suspicious_score"]):
            raise ValueError("Invalid score")
    except Exception as exc:
        raise HTTPException(503, f"{NAMES[body.model]} could not run. Check the model files and available memory.") from exc
    return dict(result, model=body.model, backend=getattr(model, "backend", "cpu"))
