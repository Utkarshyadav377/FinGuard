import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from adapters import load_adapter, unpack
from compare_runs import compare
from finguard import analyze

ROOT = Path("build/finguard-qlora.zip")


class Comparison(unittest.TestCase):
    def test_pairing(self):
        q = json.loads(Path("reports/qlora.json").read_text())
        local = json.loads(Path("reports/local.json").read_text())
        other = dict(q, mode="lora", test=dict(q["test"], macro_f1=q["test"]["macro_f1"] - .02))
        result = compare(local, q, other)
        self.assertAlmostEqual(result["splits"]["test"]["lora_minus_qlora_macro_f1_pp"], -2.)
        for key in ("mode", "revision", "base", "split_sha256"):
            with self.assertRaises(ValueError):
                compare(local, q, {**other, key:"wrong"})

    def test_lora_notebook(self):
        cells = json.loads(Path("build/lora.ipynb").read_text())["cells"]
        for c in cells[1:]:
            self.assertFalse(any(o["output_type"] == "error" for o in c["outputs"]))
            compile("".join(c["source"]), "lora.ipynb", "exec")
        self.assertIn('MODE = "lora"', "".join(cells[2]["source"]))
        self.assertIn('run("compare_runs.py"', "".join(cells[-1]["source"]))


@unittest.skipUnless(importlib.util.find_spec("peft"), "Install inference-requirements.txt")
class Inference(unittest.TestCase):
    @unittest.skipUnless(ROOT.exists(), "Requires downloaded QLoRA adapter")
    def test_real_weights(self):
        import hashlib
        from safetensors.torch import load_file
        from transformers import AutoTokenizer
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            stats = unpack(ROOT, "qlora", directory)
            self.assertEqual(stats, json.loads(Path("reports/qlora.json").read_text()))
            self.assertEqual(stats["cutoff"], .14)
            path = directory / "adapter_model.safetensors"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "7b2c15f63739dacaf0f4d9f5a1e4ab54fb6a9d6f2bd8d04735d0db844bf32622")
            weights = load_file(path)
            self.assertEqual(sum(v.numel() for v in weights.values()), 2299904)
            self.assertEqual(weights["base_model.model.score.weight"].shape, (2,3072))
            tokenizer = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
            self.assertTrue(tokenizer("ओटीपी भेजें")["input_ids"])

    @unittest.skipUnless(Path("build/finguard-lora.zip").exists(), "Requires downloaded LoRA adapter")
    def test_lora_run(self):
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            stats = unpack(Path("build/finguard-lora.zip"), "lora", directory)
            self.assertEqual(stats, json.loads(Path("reports/lora.json").read_text()))
            weights = load_file(directory / "adapter_model.safetensors")
            self.assertEqual(sum(v.numel() for v in weights.values()), stats["trainable"])
            self.assertEqual(weights["base_model.model.score.weight"].shape, (2, 3072))
            local = json.loads(Path("reports/local.json").read_text())
            q = json.loads(Path("reports/qlora.json").read_text())
            self.assertEqual(compare(local, q, stats), json.loads(Path("reports/comparison.json").read_text()))

    def test_peft_roundtrip(self):
        import torch
        from transformers import LlamaConfig, LlamaForSequenceClassification, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models, pre_tokenizers
        from peft import get_peft_model, LoraConfig
        from adapters import BASE, REV
        from copy import deepcopy

        tiny = LlamaForSequenceClassification(LlamaConfig(
            vocab_size=5, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, pad_token_id=0, num_labels=2))
        tiny.name_or_path = BASE
        original = deepcopy(tiny)
        model = get_peft_model(tiny, LoraConfig(task_type="SEQ_CLS", r=2,
            target_modules=["q_proj","v_proj"], modules_to_save=["score"]))
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.uniform_(-.1,.1)
        tokenizer = Tokenizer(models.WordLevel({"[PAD]":0,"[UNK]":1,"send":2,"otp":3,"now":4},unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model.save_pretrained(tmp, save_embedding_layers=False)
            tok.save_pretrained(tmp)
            (root/"metrics.json").write_text(json.dumps(dict(base=BASE, revision=REV, mode="qlora",
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), cutoff=.14)))
            files = list(root.iterdir())
            with zipfile.ZipFile(root/"run.zip","w") as archive:
                for path in files:
                    archive.write(path, "results/qlora/"+path.name)
            with patch("transformers.AutoModelForSequenceClassification.from_pretrained",return_value=original):
                backend, threshold = load_adapter(root/"run.zip","qlora","cpu")
            with torch.no_grad():
                expected = model.eval()(**tok("send otp",return_tensors="pt")).logits.softmax(-1)[0,1].item()
            self.assertAlmostEqual(expected,analyze("SEND OTP",backend,threshold)["suspicious_score"],places=6)

    def test_small_mac(self):
        from unittest.mock import patch
        with patch("torch.cuda.is_available",return_value=False), \
             patch("torch.backends.mps.is_available",return_value=True), \
             patch("torch.mps.recommended_max_memory",return_value=5*2**30), \
             patch("transformers.AutoModelForSequenceClassification.from_pretrained",
                   side_effect=OSError("stop before download")) as load:
            if not ROOT.exists():
                self.skipTest("Requires downloaded QLoRA adapter")
            with self.assertRaisesRegex(OSError, "stop before download"):
                load_adapter(ROOT, "qlora", local_only=True)
            self.assertEqual(load.call_args.kwargs["device_map"], {"": "cpu"})
            self.assertEqual(load.call_args.kwargs["dtype"], "auto")
            self.assertTrue(load.call_args.kwargs["local_files_only"])
