# FinGuard

FinGuard scans messages in English, Hindi and Hinglish for potential financial scams. Its local FastAPI dashboard shows the model score, matched phrases, risk level and suggested safety checks.

The research compares two character TF-IDF classifiers with LoRA and 4-bit QLoRA fine-tuning of Llama 3.2 3B Instruct. On a **7,946-message mixed spam/scam test**, LoRA achieved **98.04% macro-F1**. On a **54-message financial challenge**, QLoRA achieved **81.46% macro-F1**. Results are from one run per model.

![FinGuard dashboard showing a synthetic KYC alert and a risk assessment](docs/dashboard.png)

## Quick start

Use Python 3.11 on macOS or Linux. The CPU baselines need no GPU or Hugging Face login. The first training run downloads public datasets, checks their hashes, builds the 40,000-message split and trains both local classifiers.

```sh
git clone https://github.com/Utkarshyadav377/FinGuard.git
cd FinGuard
python3.11 -m venv .venv
.venv/bin/python -m pip install -r dashboard-requirements.txt
.venv/bin/python finguard.py train
.venv/bin/python make_lora.py
.venv/bin/python -m unittest -v
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [FinGuard](http://127.0.0.1:8000) or the [API reference](http://127.0.0.1:8000/docs). Press Ctrl+C to stop. On subsequent runs, only the server command is needed.

The repository includes the [authored scenarios](data/scenarios.tsv), [training template](training.ipynb) and [aggregate reports](reports/). Raw messages, trained weights, generated notebooks, checkpoints and credentials stay local. Generated notebooks contain data or model weights. Keep them private and back up executed copies before rebuilding. Tests that require optional inference dependencies or private adapters are skipped when unavailable.

## Benchmark results

Both [LoRA](reports/lora.json) and [QLoRA](reports/qlora.json) used the same Llama 3.2 3B Instruct revision and the same split fingerprint as the [local baselines](reports/local.json). Each adapter trained for two epochs on 24,000 messages on a Tesla T4. The [comparison](reports/comparison.json) includes per-language results.

| Model | Public macro-F1 | False positives | Missed positives | Challenge macro-F1 |
|---|---:|---:|---:|---:|
| Complement Naive Bayes | 95.37% | 195 | 139 | 59.20% |
| Logistic regression | 96.93% | 119 | 102 | 64.94% |
| Llama 3.2 3B with QLoRA | 97.99% | 84 | 61 | 81.46% |
| Llama 3.2 3B with LoRA | 98.04% | 69 | 72 | 77.66% |

| Adapter | Validation cutoff | Public precision | Public recall | Training time | Peak PyTorch allocation |
|---|---:|---:|---:|---:|---:|
| QLoRA | 0.14 | 96.96% | 97.78% | 2 h 41 min | 3.56 GiB |
| LoRA | 0.18 | 97.48% | 97.38% | 1 h 39 min | 6.20 GiB |

On 7,946 mixed spam/scam messages, LoRA made four fewer errors overall. It produced 15 fewer false alarms and missed 11 more positives than QLoRA. LoRA took 38.2% less training time, excluding evaluation. QLoRA used 42.6% less peak GPU memory. On the separate challenge, QLoRA caught 21 of 27 suspicious messages and LoRA caught 19. Both produced four false alarms.

The challenge covers 18 scenarios in three language variants. The public Hindi subset contains only 21 positives and the Hinglish subset only 16 negatives. One run per method cannot establish a consistent advantage, generalization to real financial fraud or the effect of tuning relative to an untuned Llama model.

## Dashboard and FastAPI

- **Scanner** starts with a synthetic KYC example evaluated by logistic regression. Choose an available model, enter a message of up to 5,000 characters and press Scan message or Command/Ctrl + Enter. Risk and matched keywords incorporate rules. The model label and score are separate. Download a JSON report using the arrow in the assessment card.
- **History** retains up to 50 scans in browser memory including the original text. Clear it or reload to remove personal entries. The server does not write messages to disk. Exported JSON omits the original message but includes matched terms. Avoid entering real credentials or financial identifiers.
- **Benchmarks** compare saved results by evaluation set and language. They do not reflect the messages entered in the UI.

The API serves GET /api/models, POST /api/scan and GET /api/benchmarks. It binds to loopback using the command above. Keep it private. There is no user authentication.

```sh
curl http://127.0.0.1:8000/api/scan -H 'Content-Type: application/json' -d '{"model":"logistic","text":"Bank login karte waqt screen share karo"}'
```

### Enable the adapter models in the dashboard

This step is optional. Train the adapters using the Kaggle workflow below and download the resulting ZIPs first. The API uses locally cached base weights only. The adapter ZIPs alone are insufficient. Keep build/finguard-qlora.zip and build/finguard-lora.zip in place, then use a Hugging Face account approved for the pinned Llama checkpoint. The download requires several GB of free space.

```sh
.venv/bin/python -m pip install -r inference-requirements.txt -r dashboard-requirements.txt
.venv/bin/python setup_adapters.py
```

The setup command uses the local Hugging Face login if available. Otherwise it prompts privately for an approved read token and uses it only for this download. It checks both adapters on a sample message and prints each backend and cutoff. Both share the same cache.

Restart the server and refresh the dashboard. The first adapter scan loads Llama into memory. Only one adapter is kept loaded at a time. If a model is unavailable, the UI displays its setup requirement. It never substitutes a baseline for a selected Llama model.

## Command line and data sources

```sh
.venv/bin/python finguard.py scan "Bank login karte waqt screen share karo"
```

Omit the example text to enter a message interactively. Use only trusted local joblib artifacts.

Training checks SHA-256 digests for two pinned inputs and reuses local downloads. The [ScamShield corpus](https://huggingface.co/datasets/hindavipatil/scamshield-dataset) supplies 85,680 rows, including machine-generated material. Its dataset card lists MIT. The [English and Hinglish dataset curated by Anuj Bolewar](https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset) supplies 3,787 rows under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both draw on UCI SMS Spam. The positive label combines spam and suspected scams. These labels do not establish verified financial fraud.

## Scan with the trained adapter

After saving build/finguard-qlora.zip, run `.venv/bin/python make_scan.py`. For your VS Code connection to Kaggle, open **build/scan.ipynb** with an Internet-enabled GPU kernel. It contains the verified QLoRA adapter, tokenizer and scanner code. Keep the notebook private. Run all cells once, supply the Hugging Face token at the hidden prompt and then edit just the final message cell. Shut down this kernel before training so it releases GPU memory. Only use synthetic examples on a remote kernel.

For local inference, install the optional dependencies and authenticate on this machine with an account approved for Meta Llama 3.2 3B Instruct. The first scan downloads the pinned base model. Its weights are separate from the adapter ZIP.

```sh
.venv/bin/python -m pip install -r inference-requirements.txt
.venv/bin/hf auth login
.venv/bin/python finguard.py scan --model qlora "Bank login karte waqt screen share karo"
```

The default scanner remains logistic regression. Select qlora, lora or nb explicitly. The adapter backend reads build/finguard-qlora.zip or build/finguard-lora.zip by default. Use --adapter to supply another trusted run ZIP. It restores the binary score head and the saved validation threshold (0.14 for this QLoRA run). Text normalization, the 256-token cap and class ordering match training. Rules examine the entire normalized message even when the model truncates it. Scores are uncalibrated.

CUDA QLoRA uses NF4 with double quantization. Apple Silicon uses FP16 on MPS when the recommended GPU working set is at least 7 GiB. On smaller Macs, auto mode uses CPU in the checkpoint dtype to limit memory pressure. Explicit CPU mode also uses the checkpoint dtype. These fallbacks need more memory and can give different scores. The published metrics apply to the T4 evaluation. Use --device cpu to bypass MPS. Rebuild the private scanner notebook using `.venv/bin/python make_scan.py` after scanner changes.

## Standalone LoRA comparison

Use **build/lora.ipynb** in a fresh Kaggle T4 kernel with Internet and the same gated model access. Run all cells. The notebook starts from the same pinned Llama base with a new classification head and an unquantized backbone. It keeps the original seed, rank, dropout, learning rate, batch size, two epochs and validation cutoff selection procedure. It only resumes a matching LoRA checkpoint. The completed QLoRA notebook and ZIP stay separate.

Download **finguard-lora.zip** and **comparison.json** from /kaggle/working. Save the ZIP in build/. The local command below regenerates reports/comparison.json from the archive, checking the model revision, sample counts and split fingerprint before reporting LoRA minus QLoRA macro-F1 in percentage points. The comparison includes baseline and per-language scores, measured training time and peak allocation. See the [completed comparison](reports/comparison.json).

```sh
.venv/bin/python compare_runs.py
.venv/bin/python finguard.py scan --model lora "Send your OTP to unlock your account"
```

To regenerate the comparison notebook from the VS Code template and completed reports run `.venv/bin/python make_lora.py`. Back up executed notebooks before rebuilding them.

## Data and evaluation

- Pool all source partitions to deduplicate across datasets. This creates a new benchmark with different splits from the publishers. Apply Unicode normalization, case folding, whitespace cleanup and masking of digit strings, URLs and emails. Messages may still contain personal information. Keep generated bundles private.
- Collapse exact normalized duplicates and exclude 21 conflicting keys. Original source tags are retained from the first matching row with priority for Synthetic_Tier_C. Language tags come from ScamShield or our authored examples. The 87 remaining Bolewar messages have no per-row language tags.
- Group connected neighbors using the top 32 character 4-gram TF-IDF cosine matches above 0.80 per message, excluding features in over 5% of documents. This limits memory but can miss variants. The grouping index sees all texts solely for split construction. Predictive vectorizers fit on training only.
- Reserve authored challenge examples and exclude their matching public groups. Keep public groups containing identified synthetic or authored training material in training. Partition remaining groups with five stratified group folds and seed 42. Three folds go to training, one to validation and one to test.
- [Authored scenarios](data/scenarios.tsv) cover SMS, email, WhatsApp, social media, investment ads, bank notices, crypto, support and marketplaces. Each of 36 scenarios has English, Hindi and Hinglish versions. Eighteen scenarios augment training and 18 separate scenarios form a balanced challenge.
- [EDA](reports/eda.json) records 81,437 eligible messages before selection. The 40,000-message working set keeps all Hindi, Hinglish, untagged and authored messages. Sample remaining English messages without replacement in proportion to their label counts within each split using seed 42. This preserves group isolation and increases representation of the smaller languages.
- Training has 24,000 messages, validation has 8,000, public testing has 7,946 and the challenge has 54. Overall 25,818 messages are labeled benign and 14,182 positive.
- Select each model's cutoff by validation macro-F1 on a 0.01 grid. [Local results](reports/local.json) include public test language slices, challenge slices, confusion counts, Brier score, average precision and the exact split fingerprint.

| Model | Public macro-F1 | Precision | Recall | False-positive rate | Challenge macro-F1 | Challenge recall |
|---|---:|---:|---:|---:|---:|---:|
| Complement Naive Bayes | 0.954 | 93.03% | 94.93% | 3.75% | 0.592 | 55.56% |
| Logistic regression | 0.969 | 95.69% | 96.28% | 2.29% | 0.649 | 44.44% |

English accounts for 6,779 public test messages. Logistic regression macro-F1 was 0.967 in English, 0.880 in Hindi (913 messages) and 0.983 in Hinglish (235 messages). Logistic regression missed 15 of 27 suspicious challenge messages. Reserve fresh, independently annotated financial messages for confirmatory testing and keep translations and campaigns grouped. Repeat across seeds before claiming improvements.

The scanner uses logistic regression as the default. Its confidence is the uncalibrated score for the model label. A validation cutoff below 0.5 can produce a positive label below 50% confidence. Category evidence shows normalized keyword matches. Rules can raise a benign prediction to review. They may also match educational warnings. The model scores above exclude these rules. Severity, categories and advice have no measured accuracy. Never rely on a low score to authorize a transaction. See the [FTC phishing guidance](https://consumer.ftc.gov/articles/how-recognize-and-avoid-phishing-scams).

## Local VS Code notebook with Kaggle compute

1. Start a [Kaggle Jupyter Server](https://www.kaggle.com/docs/notebooks) with Internet and a GPU enabled. Copy the private VS Code URL from its connection panel.
2. Open **build/vscode.ipynb** locally. In [VS Code’s kernel picker](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management), choose **Select Another Kernel → Existing Jupyter Server**, paste the URL and choose the remote Python kernel. Keep the URL private.
3. Run all cells. The first code cell checks for a Kaggle GPU and stages the embedded bundle. The hidden prompt accepts a Hugging Face read token for Llama. No notebook upload or Kaggle secret is needed.
4. Download remote checkpoints from **/kaggle/working/checkpoints** and the final **/kaggle/working/finguard-qlora.zip** via the Kaggle file browser. If VS Code disconnects, reconnect to the same server and check for an active training process before rerunning. For recovery use the same instructions as the browser workflow below.

## Kaggle GPU experiment

1. Import **build/kaggle.ipynb** into a private Kaggle notebook. The embedded bundle includes 40,000 messages and the local baseline metrics. Keep the notebook and outputs private.
2. Select a T4 accelerator and enable Internet. Only GPU 0 is used. Enable the Kaggle secret HF_TOKEN with a read token from a Hugging Face account approved for [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct).
3. Run all cells. MODE defaults to qlora. Change it to lora for a separate experiment. The setup checks the embedded data fingerprint, then tests access and runs a smoke test. The training cell saves a checkpoint every 100 optimizer updates and at epoch boundaries.
4. Download the .pt from /kaggle/working/checkpoints during long runs. After evaluation save the notebook version with outputs or download /kaggle/working/finguard-qlora.zip and the separate checkpoint. Working files are temporary. The zip contains adapter weights, tokenizer, environment versions, metrics and local comparisons.
5. To resume, attach your own previous notebook output or a private dataset containing the original .pt as input. Keep its filename unchanged. Set REQUIRE_RESUME to True in setup. The notebook selects the furthest matching checkpoint under /kaggle/input or /kaggle/working/checkpoints. The trainer verifies model revision, split digest, mode, microbatch size and precision. A Colab T4 checkpoint should use another T4. Without a checkpoint the default starts fresh.

Regenerate both notebook bundles with `.venv/bin/python -c 'from finguard import package; package()'` after GPU code changes. Keep the local split and metrics files together.

## Colab GPU experiment

Request access to [Meta Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) on Hugging Face. Once approved, enter your read token in the hidden VS Code prompt. The setup cell reuses HF_TOKEN if already set in the kernel environment. To replace it, restart the kernel and run all cells again.

Open **build/colab.ipynb** in VS Code, select your Colab CUDA kernel and run all cells in a fresh runtime. It embeds the prepared bundle and writes finguard.zip in the runtime. Alternatively open **training.ipynb** in browser Colab and upload **finguard.zip** when prompted. Rebuild via the local train command after changing code or data. Do not upload private communications.

The notebook uses the runtime PyTorch/CUDA stack and installs the packages in cloud.txt. The notebook runs QLoRA by default and adds LoRA when total GPU memory is at least 14 GiB. This heuristic does not guarantee a fit. Each mode starts a new Python process. Smoke checks run one optimizer update before full training. The base is [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) at the immutable revision in gpu.py. Both modes train a binary classification head plus rank-8 query/value adapters with alpha 16, dropout 0.05, AdamW at 1e-4, seed 42, effective batch size 16, 256-token cap and two epochs. QLoRA uses NF4 double quantization. Long messages may be truncated.

Gradient checkpointing reduces activation memory. Every 100 optimizer updates and at epoch boundaries the trainer saves trainable weights, optimizer, scaler, RNG states and progress. To survive a runtime reset, set checkpoint_dir to a mounted persistent directory before training. On restart select the interrupted mode in modes and resume_modes, for example modes = ["qlora"] and resume_modes = {"qlora"}. Use the same bundle, precision and microbatch size. The default local runtime checkpoint path is temporary.

Save **fin-results.zip** from the runtime before disconnecting. It contains adapters, tokenizer, package versions, metrics, elapsed training time, peak allocated GPU memory, trainable parameter counts and macro-F1 differences against each baseline. Match split fingerprints before comparing runs. Hardware and library differences may affect reproducibility.
