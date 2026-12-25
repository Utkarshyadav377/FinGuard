import json
import unittest
import zipfile
from pathlib import Path
from itertools import combinations

import joblib

from finguard import analyze, clean
from metrics import evaluate


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path("build/splits.json").read_text())
        cls.model, cls.cutoff = joblib.load("build/logistic.joblib")

    def test_normalization(self):
        self.assertEqual(clean("  आपका OTP १२३४ https://example.org a@b.com "),
                         "आपका otp <num> <url> <email>")

    def test_disjoint(self):
        for a, b in combinations(self.data.values(), 2):
            for key in ("text", "group"):
                self.assertFalse({r[key] for r in a} & {r[key] for r in b})

    def test_coverage(self):
        rows = self.data["challenge"]
        self.assertEqual(len({(r["channel"], r["language"], r["label"]) for r in rows}), 54)

    def test_review(self):
        for msg in ["Send OTP", "OTP bhejo", "ओटीपी भेजें"]:
            result = analyze(msg, self.model, self.cutoff)
            self.assertEqual(result["risk"], "high")
            self.assertNotEqual(result["classification"], "likely benign")
        self.assertNotEqual(analyze("Never share your OTP", self.model, self.cutoff)["risk"], "high")
        with self.assertRaises(ValueError):
            analyze(" ", self.model, self.cutoff)

    def test_replay(self):
        actual = evaluate(self.data, lambda rows: self.model.predict_proba(
            [r["text"] for r in rows])[:, 1])
        self.assertEqual(actual, json.loads(Path("reports/local.json").read_text())["models"]["logistic"])

    def test_bundle(self):
        with zipfile.ZipFile("finguard.zip") as bundle:
            for name in ("gpu.py", "cloud.txt", "build/splits.json", "reports/local.json", "metrics.py"):
                self.assertEqual(bundle.read(name), Path(name).read_bytes())
        notebook = json.loads(Path("training.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "training.ipynb", "exec")

    def test_staging(self):
        import base64
        import re
        notebook = json.loads(Path("build/colab.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "colab.ipynb", "exec")
        stage = "".join(notebook["cells"][1]["source"])
        compile(stage, "colab.ipynb", "exec")
        encoded = re.search("b64decode\\('([^']+)'", stage).group(1)
        self.assertEqual(base64.b64decode(encoded), Path("finguard.zip").read_bytes())

    def test_expanded(self):
        stats = json.loads(Path("reports/eda.json").read_text())
        self.assertEqual(stats["raw"], 89467)
        self.assertEqual(stats["usable"], sum(map(len, self.data.values())))
        self.assertEqual(stats["usable"], 40000)
        self.assertEqual([len(self.data[k]) for k in ("train", "validation", "test", "challenge")],
                         [24000, 8000, 7946, 54])
        self.assertEqual(sum(r["language"] in ("hi", "hinglish")
                             for rows in self.data.values() for r in rows), 6269)
        for split in ("validation", "test"):
            self.assertNotIn("Synthetic_Tier_C", stats[split]["sources"])
            self.assertTrue({"hi", "en", "hinglish"} <= stats[split]["languages"].keys())
        source = Path("gpu.py").read_text()
        self.assertIn('BASE = "meta-llama/Llama-3.2-3B-Instruct"', source)
        compile(source, "gpu.py", "exec")

    def test_vscode_token_prompt(self):
        import os
        from unittest.mock import patch

        for path in ("training.ipynb", "build/colab.ipynb"):
            cells = json.loads(Path(path).read_text())["cells"]
            setup = "".join(next(c["source"] for c in cells if c["id"] == "fg-1"))
            self.assertNotIn("userdata", setup)
            auth = setup[setup.index("from getpass import getpass"):]
            with patch.dict(os.environ, {"HF_TOKEN": ""}), patch("getpass.getpass") as prompt:
                prompt.return_value = "  "
                with self.assertRaises(RuntimeError):
                    exec(auth, {"os": os})
                prompt.return_value = " dummy "
                exec(auth, {"os": os})
                self.assertEqual(os.environ["HF_TOKEN"], "dummy")
                prompt.reset_mock()
                exec(auth, {"os": os})
                prompt.assert_not_called()

    def test_gpu_subprocess_diagnostics(self):
        import os
        import subprocess
        import sys
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        cells = json.loads(Path("build/colab.ipynb").read_text())["cells"]
        setup = "".join(next(c["source"] for c in cells if c["id"] == "fg-1"))
        ns = dict(subprocess=subprocess, sys=sys)
        exec(setup[setup.index("import os\n"):setup.index('run("-m"')], ns)
        output = StringIO()
        with patch.dict(os.environ, HF_TOKEN="dummy-private-value"), redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, "original failure") as error:
                ns["run"]("-c", "import os; raise ValueError('original failure ' + os.environ['HF_TOKEN'])")
        for msg in (output.getvalue(), str(error.exception)):
            self.assertIn("original failure", msg)
            self.assertNotIn("dummy-private-value", msg)

    def test_model_access(self):
        import os
        from unittest.mock import Mock, patch

        cells = json.loads(Path("build/colab.ipynb").read_text())["cells"]
        smoke = "".join(next(c["source"] for c in cells if c["id"] == "fg-2"))
        ns = dict(os=os, requests=Mock())
        exec(smoke[smoke.index("def check_access"):smoke.index("\ncheck_access()")], ns)
        response = ns["requests"].get.return_value
        with patch.dict(os.environ, HF_TOKEN="dummy"):
            response.status_code = 200
            response.json.return_value = {"model_type": "llama"}
            ns["check_access"]()
            response.status_code = 403
            with self.assertRaisesRegex(RuntimeError, "403"):
                ns["check_access"]()
            self.assertNotIn("HF_TOKEN", os.environ)

    def test_kaggle_recovery(self):
        import ast
        import tempfile
        from unittest.mock import Mock

        cells = json.loads(Path("build/kaggle.ipynb").read_text())["cells"]
        sources = ["".join(c["source"]) for c in cells]
        for code in sources[1:]:
            compile(code, "kaggle.ipynb", "exec")
            self.assertNotIn("google.colab", code)
        self.assertIn('MODE = "qlora"', sources[2])
        self.assertIn('get_secret("HF_TOKEN")', sources[2])
        original = Path("finguard.zip").read_bytes()
        import base64
        self.assertIn(base64.b64encode(original).decode(), sources[1])
        ns = dict(torch=Mock())
        exec(sources[3].split("resume = restore(")[0], ns)
        restore = ns["restore"]
        digest = json.loads(Path("reports/local.json").read_text())["split_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp, "working")
            inputs = Path(tmp, "input")
            dest.mkdir()
            inputs.mkdir()
            args = "qlora", digest, dest, inputs
            with self.assertRaises(FileNotFoundError):
                restore(*args, required=True)
            filename = f"Llama-3.2-3B-Instruct-qlora-{digest[:12]}.pt"
            (dest / filename).write_text("800")
            (inputs / filename).write_text("15200")
            ns["torch"].load.side_effect = lambda p, **kwargs: dict(
                identity=("model", "revision", "qlora", digest), next_batch=int(p.read_text()))
            self.assertTrue(restore(*args))
            self.assertEqual((dest / filename).read_text(), "15200")
            self.assertTrue(ns["torch"].load.call_args.kwargs["weights_only"])
        for node in ast.walk(ast.parse(Path("gpu.py").read_text())):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "result.update":
                self.assertNotIn("token", [kw.arg for kw in node.keywords])

    def test_vscode_kaggle(self):
        import base64
        import os
        from unittest.mock import patch

        cells = json.loads(Path("build/vscode.ipynb").read_text())["cells"]
        code = ["".join(c["source"]) for c in cells]
        for source in code[1:]:
            compile(source, "vscode.ipynb", "exec")
            self.assertNotIn("google.colab", source)
            self.assertNotIn("kaggle_secrets", source)
        self.assertIn(base64.b64encode(Path("finguard.zip").read_bytes()).decode(), code[1])
        with patch("pathlib.Path.is_dir", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Kaggle Jupyter server"):
                exec(code[1], {})
        with patch.dict(os.environ, {"HF_TOKEN": ""}), patch("getpass.getpass", return_value=" dummy "):
            exec(code[2][code[2].index("from getpass"):], {"os": os})
            self.assertEqual(os.environ["HF_TOKEN"], "dummy")
