"""Load a FinGuard sequence-classification adapter from a private run archive."""
import json
import tempfile
import zipfile
from pathlib import Path

BASE = "meta-llama/Llama-3.2-3B-Instruct"
REV = "0cb88a4f764b7a12671c53f0838cd831a0843b95"


def read_metrics(archive, mode):
    if mode not in ("qlora", "lora"):
        raise ValueError("Unknown adapter mode")
    stats = json.loads(archive.read(f"results/{mode}/metrics.json"))
    if (stats["mode"], stats["base"], stats["revision"]) != (mode, BASE, REV):
        raise ValueError("Adapter mode or base revision mismatch")
    if not 0 < stats["cutoff"] < 1:
        raise ValueError("Invalid classification cutoff")
    return stats


def unpack(path, mode, directory):
    prefix = f"results/{mode}/"
    with zipfile.ZipFile(path) as archive:
        stats = read_metrics(archive, mode)
        for name in ("adapter_config.json", "adapter_model.safetensors",
                     "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            (directory / name).write_bytes(archive.read(prefix + name))
    config = json.loads((directory / "adapter_config.json").read_text())
    if (config["base_model_name_or_path"] != BASE or config["task_type"] != "SEQ_CLS"
            or "score" not in config["modules_to_save"]):
        raise ValueError("Expected a Llama classifier with a saved score head")
    return stats


class AdapterClassifier:
    def __init__(self, model, tokenizer, device, precision):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.precision = precision

    def predict_proba(self, messages):
        import torch
        from contextlib import nullcontext

        batch = self.tokenizer(messages, padding=True, truncation=True,
                               max_length=256, return_tensors="pt").to(self.device)
        cast = torch.autocast("cuda", dtype=self.precision) if self.device == "cuda" else nullcontext()
        with torch.inference_mode(), cast:
            return self.model(**batch).logits.float().softmax(-1).cpu().numpy()


def load_adapter(path, mode, device="auto", *, local_only=False):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    # A 3B FP16 backbone exceeds the recommended Metal budget on 8 GB Macs.
    # Keep safetensors in the checkpoint dtype on CPU so file-backed pages can be reclaimed.
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "cpu" if torch.mps.recommended_max_memory() < 7 * 2**30 else "mps"
        else:
            device = "cpu"
    native_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = "auto" if device == "cpu" else torch.bfloat16 if native_bf16 else torch.float16
    quantized = device == "cuda" and mode == "qlora"
    options = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["score"])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        stats = unpack(path, mode, directory)
        tok = AutoTokenizer.from_pretrained(tmp, local_files_only=True, padding_side="right")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        weights = load_file(directory / "adapter_model.safetensors")
        head = weights.get("base_model.model.score.weight")
        if head is None or head.shape[0] != 2 or sum(v.numel() for v in weights.values()) != stats["trainable"]:
            raise ValueError("Incomplete adapter or classification head")
        base = AutoModelForSequenceClassification.from_pretrained(
            BASE, revision=REV, local_files_only=local_only, num_labels=2, dtype=dtype, device_map={"": device}, **options)
        dtype = base.dtype
        base.config.pad_token_id = tok.pad_token_id
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, tmp, is_trainable=False, device_map={"": device})
        actual = model.get_base_model().score.modules_to_save["default"].weight.detach().cpu()
        if not torch.equal(actual, head.to(actual.dtype)):
            raise ValueError("Trained classification head was not restored")
    classifier = AdapterClassifier(model, tok, device, dtype)
    classifier.backend = f"{device}/{'nf4' if quantized else dtype}"
    return classifier, stats["cutoff"]
