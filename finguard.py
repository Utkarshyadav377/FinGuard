import argparse
import base64
import csv
import hashlib
import json
import re
import random
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from itertools import chain
from corpus import expanded
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

from metrics import evaluate

SOURCE = "https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset/resolve/743799229923fc80fd7e9f2c764b5e9bd4ab3c9a/data.json"
SHA = "4c2ea6d6c9303f6b7e27740cb3bbebde57ec3cc10ec7b7f9e565e99b5d483f16"
BUILD = Path("build")
REPORTS = Path("reports")


def clean(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = re.sub(r"(?:https?://|www\.)\S+", "<url>", text)
    text = re.sub(r"\S+@\S+", "<email>", text)
    text = re.sub(r"\d+", "<num>", text)
    return " ".join(text.split())


def prepare(rows):
    from sparse_dot_topn import sp_matmul_topn

    unique, conflicts, sources = {}, set(), Counter()
    for row in rows:
        if row["label"] not in (0, 1):
            raise ValueError("Expected binary labels")
        source = row.get("source", "bolewara")
        sources[source] += 1
        key = clean(row["text"])
        if not key:
            continue
        if key in unique and unique[key]["label"] != row["label"]:
            conflicts.add(key)
        if key not in unique or source == "Synthetic_Tier_C":
            unique[key] = dict(text=key, label=row["label"], source=source,
                               language=row.get("language", "unknown"))

    data = {s: [] for s in ("train", "validation", "test", "challenge")}
    with open("data/scenarios.tsv", encoding="utf8") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            for lang in ("en", "hi", "hinglish"):
                key = clean(row[lang])
                unique.pop(key, None)
                data[row["split"]].append(dict(text=key, label=int(row["label"]),
                    group=f"scenario-{i}", channel=row["channel"], language=lang, source="authored"))
    public = [unique[k] for k in sorted(unique.keys() - conflicts)]
    # Sparse top-k cosine search bounds graph storage even for common templates.
    records = public + data["train"] + data["challenge"]
    x = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), dtype=np.float32,
                        max_df=.05).fit_transform(r["text"] for r in records)
    print("Grouping", x.shape, flush=True)
    graph = sp_matmul_topn(x, x.T.tocsr(), top_n=32, threshold=.80, n_threads=4)
    _, groups = connected_components(graph, directed=False)
    reserved = set(groups[-len(data["challenge"]):])
    train_only = {g for g, r in zip(groups, records)
                  if r["source"] in ("Synthetic_Tier_C", "authored")}
    eligible = []
    for row, group in zip(public, groups):
        row["group"] = int(group)
        if group not in reserved:
            (data["train"] if group in train_only else eligible).append(row)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for fold, (_, indices) in enumerate(folds.split(
            eligible, [r["label"] for r in eligible], [r["group"] for r in eligible])):
        split = ["test", "validation", "train", "train", "train"][fold]
        data[split].extend(eligible[i] for i in indices)
    available = sum(map(len, data.values()))
    # Sample within existing partitions so a held-out group never enters training.
    rng = random.Random(42)
    for split, target in (("train", 24000), ("validation", 8000),
                          ("test", 8000 - len(data["challenge"]))):
        keep, pool = [], [[], []]
        for row in data[split]:
            if row["language"] == "en" and row["source"] != "authored":
                pool[row["label"]].append(row)
            else:
                keep.append(row)
        remaining = target - len(keep)
        positives = round(remaining * len(pool[1]) / sum(map(len, pool)))
        data[split] = (keep + rng.sample(pool[0], remaining - positives)
                       + rng.sample(pool[1], positives))
        rng.shuffle(data[split])
    stats = dict(available=available, raw=sum(sources.values()), raw_sources=dict(sources),
                 conflicting_keys=len(conflicts), usable=sum(map(len, data.values())))
    for split, records in data.items():
        lengths = [len(r["text"]) for r in records]
        stats[split] = dict(n=len(records), labels=dict(Counter(r["label"] for r in records)),
                            languages=dict(Counter(r["language"] for r in records)),
                            sources=dict(Counter(r["source"] for r in records)),
                            median_chars=float(np.median(lengths)), p95_chars=float(np.percentile(lengths, 95)))
    return data, stats


def train():
    BUILD.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    path = Path("data/source-data.json")
    if not path.exists():
        urllib.request.urlretrieve(SOURCE, path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected dataset checksum")
    data, stats = prepare(chain(expanded(), json.loads(raw)["rows"]))
    payload = json.dumps(data, ensure_ascii=False).encode()
    (BUILD / "splits.json").write_bytes(payload)
    (REPORTS / "eda.json").write_text(json.dumps(stats, indent=2))
    results = dict(split_sha256=hashlib.sha256(payload).hexdigest(), models={})
    for name, estimator in [("nb", ComplementNB(alpha=.2)),
                            ("logistic", LogisticRegression(C=5, solver="liblinear", random_state=42, max_iter=500))]:
        model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                              min_df=3, sublinear_tf=True), estimator)
        model.fit([r["text"] for r in data["train"]], [r["label"] for r in data["train"]])
        result = evaluate(data, lambda rows: model.predict_proba([r["text"] for r in rows])[:, 1])
        results["models"][name] = result
        joblib.dump((model, result["cutoff"]), BUILD / f"{name}.joblib")
        print(name, result["test"], result["challenge"])
    (REPORTS / "local.json").write_text(json.dumps(results, indent=2))
    package()


def package():
    with zipfile.ZipFile("finguard.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in ("build/splits.json", "reports/local.json", "metrics.py", "gpu.py", "cloud.txt"):
            archive.write(file)

    # Remote VS Code kernels cannot see the local working directory.
    notebook = json.loads(Path("training.ipynb").read_text())
    encoded = base64.b64encode(Path("finguard.zip").read_bytes()).decode()
    notebook["cells"][0]["source"] = [
        "# FinGuard | Llama-3.2-3B-Instruct\n",
        notebook["cells"][0]["source"][1],
        "Use a fresh CUDA runtime. The next cell stages the local research bundle. ",
        "Keep this notebook private. For cross-session recovery configure checkpoint_dir on persistent storage. QLoRA runs first, followed by LoRA on GPUs with at least 14 GiB. Save fin-results.zip before disconnecting."
    ]
    # A skipped staging cell should never silently load a previous experiment.
    notebook["cells"][1]["source"] = [
        "from pathlib import Path\n", "import hashlib\n",
        f"if not Path('finguard.zip').exists() or hashlib.sha256(Path('finguard.zip').read_bytes()).hexdigest() != '{hashlib.sha256(Path('finguard.zip').read_bytes()).hexdigest()}':\n",
        "    raise RuntimeError('Run the staging cell above first or select Run All.')\n",
    ] + notebook["cells"][1]["source"]
    notebook["cells"].insert(1, dict(cell_type="code", id="stage", execution_count=None,
        outputs=[], metadata={"jupyter": {"source_hidden": True}},
        source=["import base64, pathlib\n",
                f"pathlib.Path('finguard.zip').write_bytes(base64.b64decode('{encoded}'))"]))
    (BUILD / "colab.ipynb").write_text(json.dumps(notebook, indent=1))
    from kaggle_build import build_kaggle
    build_kaggle(notebook)


RULES = {
    "credential theft": r"\botp\b|\bpin\b|password|ओटीपी|पिन|पासवर्ड|one.time (?:code|password)",
    "account phishing": r"kyc|केवाईसी|account block|खाता बंद|verify your|<url>",
    "investment scam": r"guaranteed|risk.free|double your|गारंटीड|बिना जोखिम|bina risk",
    "wallet theft": r"seed phrase|private key|सीड फ्रेज|निजी कुंजी",
    "advance fee": r"advance fee|processing fee|deposit|lottery|prize|लॉटरी|शुल्क|इनाम",
    "payment diversion": r"\bqr\b|क्यूआर|off platform|ऐप के बाहर|app ke bahar",
    "support impersonation": r"remote access|screen share|share your screen|स्क्रीन साझा|रिमोट एक्सेस",
    "urgent transfer": r"send money|transfer cash|paise bhejo|पैसे भेजो",
}
REQUEST = r"\b(send|share|reply|reveal|tell|batao|bhejo|verify|enter)\b|भेज|बताएं|साझा|सत्यापित|दर्ज"
WARNING = r"\b(never|do not|don't|mat|nahi)\b|न दें|नहीं|मत "


def analyze(text, model, cutoff):
    msg = clean(text)
    if not msg:
        raise ValueError("Enter a nonempty message")
    score = float(model.predict_proba([msg])[0, 1])
    hits = {k: m.group() for k, pattern in RULES.items() if (m := re.search(pattern, msg))}
    sensitive = bool({"credential theft", "wallet theft", "support impersonation"} & hits.keys())
    override = sensitive and re.search(REQUEST, msg) and not re.search(WARNING, msg)
    flag = score >= cutoff
    risk = "high" if override or (flag and hits) else "medium" if flag or hits else "low"
    advice = ["Verify unusual requests independently through the official app or a known number."]
    if risk != "low":
        advice.append("Pause before opening links or sending money.")
    if sensitive:
        advice.append("Keep passwords, codes and recovery keys private. Decline remote access.")
    return dict(classification="suspicious" if flag else "review" if hits else "likely benign",
                model_label="suspicious" if flag else "likely benign",
                suspicious_score=score, cutoff=cutoff, model_confidence=score if flag else 1-score,
                risk=risk, possible_categories=list(hits), evidence=hits, recommendations=advice)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "scan"])
    parser.add_argument("text", nargs="?")
    parser.add_argument("--model", choices=["logistic", "nb", "qlora", "lora"], default="logistic")
    parser.add_argument("--adapter", type=Path, help="Path to a FinGuard adapter ZIP")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_intermixed_args()
    if args.action == "train":
        train()
    else:
        text = args.text or input("Message: ")
        if args.model in ("qlora", "lora"):
            from adapters import load_adapter
            path = args.adapter or BUILD / f"finguard-{args.model}.zip"
            if not path.is_file():
                parser.error(f"Missing {path}. Download the completed run ZIP first.")
            try:
                model, cutoff = load_adapter(path, args.model, args.device)
            except ImportError as error:
                parser.error(f"{error}. Install inference-requirements.txt.")
            except OSError as error:
                parser.error(f"{error} Check access to Llama and run hf auth login if needed.")
        else:
            if args.adapter:
                parser.error("--adapter requires --model qlora or lora")
            model, cutoff = joblib.load(BUILD / f"{args.model}.joblib")
        result = analyze(text, model, cutoff)
        result.update(model=args.model, backend=getattr(model, "backend", "cpu"))
        print(json.dumps(result, indent=2, ensure_ascii=False))
