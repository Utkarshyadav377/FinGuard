"""Compare the same held-out examples across both baselines and PEFT runs."""
import argparse
import json
import zipfile
from pathlib import Path

from adapters import BASE, REV, read_metrics


def compare(local, qlora, lora):
    rows = {}
    for mode, run in (("qlora", qlora), ("lora", lora)):
        if (run["mode"], run["base"], run["revision"], run["split_sha256"]) != (
                mode, BASE, REV, local["split_sha256"]):
            raise ValueError(f"Mismatch in {mode} model, mode, revision or split")
    models = {**local["models"], "qlora": qlora, "lora": lora}
    for split in ("test", "challenge", "test_en", "test_hi", "test_hinglish", "en", "hi", "hinglish"):
        ref = qlora[split]
        if any(r[split]["n"] != ref["n"] for r in models.values()):
            raise ValueError(f"Size mismatch for {split}")
        rows[split] = {name: run[split] for name, run in models.items()}
        rows[split]["lora_minus_qlora_macro_f1_pp"] = 100 * (lora[split]["macro_f1"] - ref["macro_f1"])
    return dict(split_sha256=local["split_sha256"], splits=rows,
                runs={k: {field: models[k][field] for field in (
                    "gpu", "cutoff", "training_seconds", "peak_allocated_gib", "trainable_pct", "revision")}
                      for k in ("qlora", "lora")})


def report(archive_path, destination):
    with zipfile.ZipFile(archive_path) as archive:
        lora = read_metrics(archive, "lora")
    local = json.loads(Path("reports/local.json").read_text())
    qlora = json.loads(Path("reports/qlora.json").read_text())
    summary = compare(local, qlora, lora)
    destination.write_text(json.dumps(summary, indent=2))
    for split in ("test", "challenge"):
        row = summary["splits"][split]
        print(split, *(f"{name} {row[name]['macro_f1']:.2%}" for name in ("nb","logistic","qlora","lora")),
              f"LoRA minus QLoRA {row['lora_minus_qlora_macro_f1_pp']:+.2f} pp")
    print("Saved", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, nargs="?", default=Path("build/finguard-lora.zip"))
    parser.add_argument("--out", type=Path, default=Path("reports/comparison.json"))
    args = parser.parse_args()
    report(args.archive, args.out)
