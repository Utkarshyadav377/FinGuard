"""Run in a CUDA runtime with the locally prepared split bundle."""
import argparse
import os
import hashlib
import json
from importlib.metadata import version
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig, set_seed)

from metrics import evaluate

BASE = "meta-llama/Llama-3.2-3B-Instruct"
REV = "0cb88a4f764b7a12671c53f0838cd831a0843b95"


def run(mode, smoke, checkpoint_dir, resume, output_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime")
    set_seed(42)
    payload = Path("build/splits.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    local = json.loads(Path("reports/local.json").read_text())
    if digest != local["split_sha256"]:
        raise ValueError("Local metrics refer to different splits")
    data = json.loads(payload)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(mode, torch.cuda.get_device_name(), dtype, "loading tokenizer")
    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, token=token, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {}
    if mode == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["score"])
    print("Loading model weights", BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, revision=REV, token=token, num_labels=2, dtype=dtype, device_map={"": 0}, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if mode == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=.05,
        target_modules=["q_proj", "v_proj"], modules_to_save=["score"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    micro = 2 if torch.cuda.get_device_properties(0).total_memory < 22 * 2**30 else 4
    steps = 16 // micro

    def batch(rows):
        return tokenizer([r["text"] for r in rows], padding=True,
                         truncation=True, max_length=256, return_tensors="pt").to("cuda")

    @torch.inference_mode()
    def predict(rows):
        model.eval()
        scores = []
        with torch.autocast("cuda", dtype=dtype):
            for i in range(0, len(rows), micro):
                logits = model(**batch(rows[i:i+micro])).logits.float()
                scores.extend(logits.softmax(-1)[:, 1].tolist())
        return scores

    loader = DataLoader(data["train"], batch_size=micro, shuffle=True, collate_fn=list,
                        generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    checkpoint = Path(checkpoint_dir) / f"{BASE.split('/')[-1]}-{mode}-{digest[:12]}.pt"
    identity = (BASE, REV, mode, digest, micro, str(dtype))
    first, elapsed = 0, 0.
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Model, data, precision or batch size changed")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(saved["weights"][name])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        first, elapsed = saved["next_batch"], saved["seconds"]
        del saved
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(2):
        model.train()
        for i, rows in enumerate(loader):
            position = epoch * len(loader) + i
            if position < first:
                continue
            y = torch.tensor([r["label"] for r in rows], device="cuda")
            accumulation = min(steps, len(loader) - (i // steps) * steps)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch(rows), labels=y).loss / accumulation
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            scaler.scale(loss).backward()
            if (i + 1) % steps == 0 or i + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if smoke:
                    print("Smoke scores", predict(data["validation"][:2]))
                    return
                if (i + 1) % (steps * 100) == 0 or i + 1 == len(loader):
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    tmp = checkpoint.with_suffix(".tmp")
                    torch.save(dict(identity=identity, next_batch=position + 1,
                                    weights={n: p.detach() for n, p in model.named_parameters()
                                             if p.requires_grad},
                                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                    cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(),
                                    seconds=elapsed + time.perf_counter() - start), tmp)
                    tmp.replace(checkpoint)
                    print(f"Saved {checkpoint} at batch {position + 1}/{2 * len(loader)}", flush=True)
            if i % 100 == 0:
                print(epoch, i, float(loss.detach()) * accumulation, flush=True)
    torch.cuda.synchronize()
    seconds = elapsed + time.perf_counter() - start
    out = Path(output_dir) / mode
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    result = evaluate(data, predict)
    result.update(mode=mode, split_sha256=digest, base=BASE, revision=REV,
                  gpu=torch.cuda.get_device_name(), trainable=trainable, total=total,
                  trainable_pct=100 * trainable / total, training_seconds=seconds,
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    result["macro_f1_delta"] = {
        split: {k: result[split]["macro_f1"] - v[split]["macro_f1"]
                for k, v in local["models"].items()} for split in ("test", "challenge")}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    packages = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "scikit-learn", "numpy")
    (out / "environment.txt").write_text("".join(f"{pkg}=={version(pkg)}\n" for pkg in packages))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["lora", "qlora"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    run(args.mode, args.smoke, args.checkpoint_dir, args.resume, args.output_dir)
