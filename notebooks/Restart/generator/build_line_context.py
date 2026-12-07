import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Line-level log anomaly detection with block context (HDFS_v1, version E7, 2026-11-13; see CHANGELOG.md)

Data: the original **LogHub HDFS_v1** benchmark (Xu et al. 2009; 11.2 million log lines, 575,061 blocks with official
block labels), from Zenodo (DOI 10.5281/zenodo.8196385). A stratified sample of `N_BLOCKS` complete blocks
(default 20,000) keeps training fast while keeping the real anomaly rate (about 2.9 %).

**What is classified:** one **log line** at a time. The official label belongs to the block, so every line inherits
the label of its block. Because a single line often looks the same in normal and anomalous blocks, the model also
sees the **other lines of the same block** as context. The input is a sentence pair:

`(log line, summary of its block)`, e.g. `("Receiving block BLK src: /IP dest: /IP", "1x ... ; 3x Receiving block ...")`

How the text is prepared:
1. Block IDs, IP addresses and long numeric IDs are replaced by `BLK`, `IP`, `N`, so the model cannot memorise
   individual blocks or machines (this caused the leakage in the earlier random line split).
2. The `INFO component:` prefix is dropped (WARN/ERROR are kept); identical lines in a block are one sample with a
   `count`, so results can still be reported per real log line.
3. The block summary lists each message type once with its count; only the context is truncated if too long.

Evaluation: **5-fold cross-validation split by block** - all lines of a block are in the same fold, so no line is
tested by a model that saw its block. 10 % of training blocks are held out for checkpoint and threshold selection,
anomalies are oversampled in training only. Results are reported per log line (with context), per block, and for
**isolated lines** (no context, as when a user uploads unrelated single lines).

Change `MODEL_KEY` for another model. Script version: `MODEL_KEY=distilbert python train_line_context.py`
Secrets come from environment variables (`HF_TOKEN`, `WANDB_API_KEY`) or a prompt. **Never paste tokens into a cell.**
""")

code(r"""
!pip install -q transformers datasets accelerate scikit-learn sentencepiece protobuf wandb huggingface_hub matplotlib
""")

md("## Configuration")
code(r"""
import os

MODEL_KEY = os.environ.get("MODEL_KEY", "distilbert")   # deberta, roberta, bert, distilbert, electra, albert

MODELS = {
    "deberta":    {"checkpoint": "microsoft/deberta-v3-base",          "lr": 2e-5, "precision": "fp32"},
    "roberta":    {"checkpoint": "FacebookAI/roberta-base",            "lr": 3e-5, "precision": "auto"},
    "bert":       {"checkpoint": "google-bert/bert-base-uncased",      "lr": 3e-5, "precision": "auto"},
    "distilbert": {"checkpoint": "distilbert/distilbert-base-uncased", "lr": 5e-5, "precision": "auto"},
    "electra":    {"checkpoint": "google/electra-base-discriminator",  "lr": 5e-5, "precision": "auto"},
    "albert":     {"checkpoint": "albert/albert-base-v2",              "lr": 3e-5, "precision": "auto"},
}
MODEL_NAME    = MODELS[MODEL_KEY]["checkpoint"]
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", MODELS[MODEL_KEY]["lr"]))
PRECISION     = os.environ.get("PRECISION", MODELS[MODEL_KEY]["precision"])   # auto | bf16 | fp16 | fp32

# ---- Data -------------------------------------------------------------------
DATASET_NAME = "LogHub HDFS_v1"
HDFS_URL     = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
HDFS_MD5     = "76a24b4d9a6164d543fb275f89773260"
DATA_DIR     = os.environ.get("DATA_DIR", "./data")     # the zip is downloaded once and reused
N_BLOCKS     = int(os.environ.get("N_BLOCKS", 20000))   # blocks sampled (stratified) from 575,061
KEEP_ORDER   = os.environ.get("KEEP_ORDER", "0") == "1"   # for the block context   # 0 = count each message type once (short input);
                                                        # 1 = time order with consecutive repeats collapsed
TUNE_THRESHOLD = True  # choose the decision threshold on each fold's validation blocks (never on test)
SEED         = 42
N_FOLDS      = 5
FOLDS_TO_RUN = os.environ.get("FOLDS", "all")   # "all" or e.g. "0" / "0,1" for a quick look
VAL_FRACTION = 0.10     # of each fold's training blocks, for checkpoint selection
KEEP_FOLD0_MODEL = os.environ.get("KEEP_FOLD0_MODEL", "1") == "1"   # keep fold 0's best model for explanations
KEEP_FOLD_CHECKPOINTS = os.environ.get("KEEP_FOLD_CHECKPOINTS", "0") == "1"   # 0 = delete each fold's checkpoints after the fold
OVERSAMPLE   = True     # anomalous blocks, training part only
MAX_LENGTH   = None     # None = choose from the block-length distribution (capped at 512)

# ---- Training (test always uses ALL lines of the test blocks) ---------------------------------------------------------------
BATCH_SIZE    = 16
EPOCHS        = float(os.environ.get("EPOCHS", 2))
TRAIN_LINES_PER_BLOCK = int(os.environ.get("TRAIN_LINES_PER_BLOCK", 2))   # distinct lines per block used for training
WARMUP_RATIO  = 0.06

# ---- Outputs ----------------------------------------------------------------
RUN_NAME    = f"{MODEL_KEY}-hdfs-linectx-{SEED}"
OUTPUT_DIR  = f"./results_{RUN_NAME}"
USE_WANDB   = os.environ.get("USE_WANDB", "1") == "1"
PUSH_TO_HUB = os.environ.get("PUSH_TO_HUB", "0") == "1"   # PUSH_TO_HUB=1: train a final model on all blocks and push it
HUB_REPO    = os.environ.get("HUB_REPO", f"Dumi2025/hdfs-line-anomaly-{MODEL_NAME.split('/')[-1]}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(MODEL_NAME, LEARNING_RATE, RUN_NAME)
""")

md("## Environment and run card")
code(r"""
import sys, json, time, platform, datetime, random, re
import numpy as np, pandas as pd
import torch, transformers, datasets, sklearn

def detect_platform():
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return "Google Colab"
    if "RUNPOD_POD_ID" in os.environ:
        return "RunPod"
    return platform.node()

# TF32 matrix maths on Ampere/Ada/Blackwell GPUs: much faster fp32 (DeBERTa), same numeric range, no NaN risk
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
run_card = {
    "run_name": RUN_NAME, "task": "line-level classification with block context",
    "date": datetime.datetime.now().isoformat(timespec="seconds"),
    "model": MODEL_NAME, "platform": detect_platform(), "gpu": gpu,
    "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                 "transformers": transformers.__version__, "datasets": datasets.__version__,
                 "scikit-learn": sklearn.__version__, "numpy": np.__version__},
}
print(json.dumps(run_card, indent=2))
""")

md("## Secrets")
code(r"""
from getpass import getpass

def get_secret(name):
    try:
        from google.colab import userdata
        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name]
    interactive = "ipykernel" in sys.modules or (sys.stdin is not None and sys.stdin.isatty())
    if not interactive:
        raise RuntimeError(f"{name} is not set. Add it as an environment variable (or set USE_WANDB=0).")
    return getpass(f"{name}: ")

if USE_WANDB:
    try:
        key = get_secret("WANDB_API_KEY") or ""
    except Exception:
        key = ""
    if len(key.strip()) < 40:
        # Missing or invalid key: continue without W&B instead of crashing (results are still saved locally)
        print("WARNING: no valid WANDB_API_KEY - continuing WITHOUT Weights & Biases logging.")
        USE_WANDB = False
        os.environ.pop("WANDB_API_KEY", None)
        os.environ["WANDB_DISABLED"] = "true"
    else:
        os.environ["WANDB_API_KEY"] = key.strip()
        os.environ["WANDB_PROJECT"] = "log-anomaly-detection"
print("W&B logging:", USE_WANDB)
if PUSH_TO_HUB:
    from huggingface_hub import login
    login(token=get_secret("HF_TOKEN"))
""")

md("## 1. Download HDFS_v1 (LogHub) and collect the lines of each sampled block")
code(r"""
import urllib.request, zipfile, io, hashlib, collections

os.makedirs(DATA_DIR, exist_ok=True)
zip_path = f"{DATA_DIR}/HDFS_v1.zip"
if not os.path.exists(zip_path):
    print("downloading HDFS_v1.zip (186.6 MB) ...")
    urllib.request.urlretrieve(HDFS_URL, zip_path)
md5 = hashlib.md5(open(zip_path, "rb").read()).hexdigest()
assert md5 == HDFS_MD5, f"checksum mismatch ({md5}) - delete {zip_path} and run again"
print("HDFS_v1.zip OK")

zf = zipfile.ZipFile(zip_path)
names = zf.namelist()
log_name = [n for n in names if n.endswith("HDFS.log")][0]
label_name = [n for n in names if n.endswith("anomaly_label.csv")][0]

# Official block labels, then a stratified random sample of blocks (keeps the real anomaly rate)
labels_all = pd.read_csv(zf.open(label_name))
labels_all["label"] = (labels_all["Label"] == "Anomaly").astype(int)
from sklearn.model_selection import train_test_split as _tts
sample = labels_all if N_BLOCKS >= len(labels_all) else _tts(
    labels_all, train_size=N_BLOCKS, stratify=labels_all.label, random_state=SEED)[0]
wanted = dict(zip(sample.BlockId, sample.label))

# Stream the 1.5 GB log once and keep only lines of the sampled blocks (in time order)
HEADER = re.compile(r"^\d{6} \d{6} \d+ (\w+) ([^:]+): (.*)$")
BLK = re.compile(r"blk_-?\d+")
def mask(t):
    t = BLK.sub("BLK", t)
    t = re.sub(r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "IP", t)
    t = re.sub(r"\d{6,}", "N", t)          # sizes, job / task IDs and other long numbers
    return t

msgs = collections.defaultdict(list)
n_lines = 0
with zf.open(log_name) as fh:
    for raw in io.TextIOWrapper(fh, encoding="utf-8", errors="replace"):
        n_lines += 1
        ids = set(BLK.findall(raw))
        ids = [b for b in ids if b in wanted]
        if not ids:
            continue
        m = HEADER.match(raw.strip())
        # compact message: drop the "INFO component:" prefix (same for every line); keep a marker
        # only for non-INFO levels such as WARN or ERROR
        text = ((m.group(3) if m.group(1) == "INFO" else f"{m.group(1)}: {m.group(3)}") if m else raw.strip())
        text = mask(text)
        for b in ids:
            msgs[b].append(text)
print(f"read {n_lines:,} log lines")

def block_text(block_msgs):
    if KEEP_ORDER:
        # time order with consecutive repeats collapsed, e.g. "3x Receiving block ..."
        out, prev, c = [], None, 0
        for m in block_msgs + [None]:
            if m == prev:
                c += 1; continue
            if prev is not None:
                out.append(f"{c}x {prev}")
            prev, c = m, 1
        return " ; ".join(out)
    counts = pd.Series(block_msgs).value_counts().sort_index()
    return " ; ".join(f"{c}x {m}" for m, c in counts.items())

blocks = pd.DataFrame({
    "block": list(msgs.keys()),
    "text": [block_text(v) for v in msgs.values()],
    "label": [wanted[b] for b in msgs.keys()],
    "n_lines": [len(v) for v in msgs.values()],
})

run_card["data"] = {
    "dataset": "LogHub HDFS_v1 (Xu et al. 2009), Zenodo DOI 10.5281/zenodo.8196385",
    "log_lines_total": n_lines,
    "blocks_total": int(len(labels_all)), "anomalous_blocks_total": int(labels_all.label.sum()),
    "blocks_sampled": int(len(sample)), "blocks": int(len(blocks)),
    "anomalous_blocks": int(blocks.label.sum()),
    "anomaly_rate": round(float(blocks.label.mean()), 4),
    "lines_per_block": {"median": float(blocks.n_lines.median()), "max": int(blocks.n_lines.max())},
    "line_order_kept": KEEP_ORDER,
}
print(json.dumps(run_card["data"], indent=2))
print("\nExample normal block:\n", blocks[blocks.label == 0].text.iloc[0][:700])
print("\nExample anomalous block:\n", blocks[blocks.label == 1].text.iloc[0][:700])
""")

md("## 2. One sample per log message, with its block as context")
code(r"""
# Every block contributes one sample per distinct message type (masked), each paired with the
# block summary as context. Label = the official label of the block (inherited by its lines).
# `count` = how many log lines in the block have this message, so results can be reported per real log line.
rows = []
for b, ms in msgs.items():
    context = block_text(ms)
    vc = pd.Series(ms).value_counts()
    for m, c in vc.items():
        rows.append((b, m, context, wanted[b], int(c)))
lines = pd.DataFrame(rows, columns=["block", "line", "context", "label", "count"])
run_card["data"]["line_samples"] = {
    "distinct_line_samples": len(lines), "log_lines_represented": int(lines["count"].sum()),
    "samples_per_block_median": float(lines.groupby("block").size().median()),
}
print(json.dumps(run_card["data"]["line_samples"], indent=2))
print(lines[lines.label == 1].head(3)[["line", "context"]].to_string(max_colwidth=120))
""")

md("## 3. Tokeniser: (line, context) pairs")
code(r"""
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
smp = lines.sample(min(3000, len(lines)), random_state=SEED)
lengths = [len(x) for x in tokenizer(smp.line.tolist(), smp.context.tolist(), truncation=False)["input_ids"]]
if MAX_LENGTH is None:
    MAX_LENGTH = min(512, max(64, int(np.ceil(np.percentile(lengths, 99) * 1.1 / 8) * 8)))
run_card["data"]["token_length"] = {"p50": int(np.percentile(lengths, 50)), "p99": int(np.percentile(lengths, 99)),
                                    "max_seen": int(max(lengths)), "max_length_used": MAX_LENGTH,
                                    "share_truncated": round(float(np.mean(np.array(lengths) > MAX_LENGTH)), 4)}
print(run_card["data"]["token_length"])

def to_ds(d, with_context=True):
    ctx = d.context.tolist() if with_context else ["(no other lines available)"] * len(d)
    enc = tokenizer(d.line.tolist(), ctx, truncation="only_second", max_length=MAX_LENGTH)
    enc["labels"] = d.label.astype(int).tolist()
    return Dataset.from_dict(dict(enc))

collator = DataCollatorWithPadding(tokenizer=tokenizer)
""")

md("## 4. Helpers: sampling, metrics, threshold, NaN guard")
code(r"""
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             average_precision_score, confusion_matrix)
from transformers import TrainerCallback

def train_rows(block_ids, seed=SEED):
    # up to TRAIN_LINES_PER_BLOCK distinct messages per training block (keeps training time manageable)
    d = lines[lines.block.isin(block_ids)]
    return d.groupby("block", group_keys=False).apply(
        lambda g: g.sample(min(len(g), TRAIN_LINES_PER_BLOCK), random_state=seed))

def oversample_minority(d, seed=SEED):
    majority_label = d["label"].value_counts().idxmax()
    majority, minority = d[d.label == majority_label], d[d.label != majority_label]
    multiplier, remainder = divmod(len(majority), len(minority))
    rng = random.Random(seed)
    extra = minority.iloc[rng.sample(range(len(minority)), remainder)]
    return pd.concat([majority] + [minority] * multiplier + [extra]).sample(frac=1.0, random_state=seed)

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def scores(labels, probs, preds, weights=None):
    p, r, f, _ = precision_recall_fscore_support(labels, preds, labels=[1], zero_division=0, sample_weight=weights)
    out = {"accuracy": accuracy_score(labels, preds, sample_weight=weights), "precision_anomaly": float(p[0]),
           "recall_anomaly": float(r[0]), "f1_anomaly": float(f[0])}
    if len(set(labels)) == 2:
        out["roc_auc"] = roc_auc_score(labels, probs, sample_weight=weights)
        out["pr_auc"] = average_precision_score(labels, probs, sample_weight=weights)
    return out

def best_threshold(labels, probs, weights=None):
    # threshold that maximises anomaly-class F1 on the given (validation) samples
    # Ties: with confident models many thresholds give the same validation F1; pick the tied threshold
    # closest to 0.5 (not the lowest one, which over-flags on the test set).
    w = np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=float)
    cands = np.unique(np.append(np.round(probs, 4), 0.5))
    f1s = []
    for t in cands:
        pr = probs >= t
        tp = w[(labels == 1) & pr].sum(); fp = w[(labels == 0) & pr].sum(); fn = w[(labels == 1) & ~pr].sum()
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    f1s = np.array(f1s)
    tied = cands[f1s >= f1s.max() - 1e-9]
    return float(tied[np.argmin(np.abs(tied - 0.5))])

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits = np.asarray(logits, dtype=np.float64)
    bad = int((~np.isfinite(logits).all(axis=1)).sum())
    if bad:
        print(f"WARNING: {bad} NaN/inf predictions - training has diverged.")
        return {"nonfinite_predictions": bad, "f1_anomaly": 0.0}
    probs = softmax(logits)[:, 1]
    return {**scores(labels, probs, logits.argmax(axis=1)), "nonfinite_predictions": 0}

def warmup_steps_for(n_train):
    total_steps = int(np.ceil(n_train / BATCH_SIZE) * EPOCHS)
    return max(1, int(WARMUP_RATIO * total_steps))

class StopOnNaN(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        loss = (logs or {}).get("loss")
        if loss is not None and not np.isfinite(loss):
            state.diverged = True; control.should_training_stop = True
        return control
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if (metrics or {}).get("eval_nonfinite_predictions", 0) > 0:
            state.diverged = True; control.should_training_stop = True
        return control
""")

md("## 5. 5-fold cross-validation, split by block")
code(r"""
import inspect
from sklearn.model_selection import StratifiedKFold, train_test_split
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed

has_gpu = torch.cuda.is_available()
if PRECISION == "auto":
    use_bf16 = has_gpu and torch.cuda.is_bf16_supported(); use_fp16 = has_gpu and not use_bf16
else:
    use_bf16 = has_gpu and PRECISION == "bf16"; use_fp16 = has_gpu and PRECISION == "fp16"
precision_name = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
eval_key = ("eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
            else "evaluation_strategy")
print("precision:", precision_name, "| learning rate:", LEARNING_RATE)

blk = lines.groupby("block").label.max().reset_index()
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(blk, blk.label))
fold_ids = range(N_FOLDS) if FOLDS_TO_RUN == "all" else [int(x) for x in FOLDS_TO_RUN.split(",")]

def predict(trainer, d, with_context=True):
    out = trainer.predict(to_ds(d, with_context))
    return softmax(np.asarray(out.predictions, dtype=np.float64))[:, 1]

all_preds, fold_results = [], []
for k in fold_ids:
    tr_idx, te_idx = folds[k]
    tr_blocks, te_blocks = blk.iloc[tr_idx], blk.iloc[te_idx]
    tr_b, va_b = train_test_split(tr_blocks, test_size=VAL_FRACTION, stratify=tr_blocks.label, random_state=SEED)
    assert not (set(tr_b.block) & set(te_blocks.block)) and not (set(va_b.block) & set(te_blocks.block))

    train_df = train_rows(set(tr_b.block))
    val_df = train_rows(set(va_b.block))
    test_df = lines[lines.block.isin(set(te_blocks.block))].reset_index(drop=True)   # ALL messages of test blocks
    train_bal = oversample_minority(train_df) if OVERSAMPLE else train_df

    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label={0: "Normal", 1: "Anomaly"}, label2id={"Normal": 0, "Anomaly": 1}).float()
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/fold{k}", run_name=f"{RUN_NAME}-fold{k}",
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=64,
        learning_rate=LEARNING_RATE, optim="adamw_torch", num_train_epochs=EPOCHS,
        warmup_steps=warmup_steps_for(len(train_bal)),
        bf16=use_bf16, fp16=use_fp16, logging_steps=50, save_strategy="epoch", **{eval_key: "epoch"},
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="f1_anomaly",
        greater_is_better=True, report_to=["wandb"] if USE_WANDB else [], seed=SEED)
    if USE_WANDB:
        os.environ["WANDB_RUN_GROUP"] = RUN_NAME
    trainer = Trainer(model=model, args=args, train_dataset=to_ds(train_bal), eval_dataset=to_ds(val_df),
                      data_collator=collator, compute_metrics=compute_metrics, callbacks=[StopOnNaN()])
    t0 = time.time(); trainer.train(); minutes = (time.time() - t0) / 60
    if getattr(trainer.state, "diverged", False):
        raise RuntimeError(f"Fold {k} diverged (NaN). Lower LEARNING_RATE or use PRECISION=fp32.")

    # threshold chosen on validation samples only
    thr = best_threshold(val_df.label.values, predict(trainer, val_df)) if TUNE_THRESHOLD else 0.5

    probs = predict(trainer, test_df)                         # line + block context
    probs_alone = predict(trainer, test_df, with_context=False)   # the same line with no context
    y, w = test_df.label.values, test_df["count"].values
    res = {"fold": k, "test_blocks": len(te_blocks), "test_anomalous_blocks": int(te_blocks.label.sum()),
           "test_log_lines": int(w.sum()), "train_minutes": round(minutes, 1),
           "best_checkpoint": trainer.state.best_model_checkpoint, "threshold": round(float(thr), 4),
           **scores(y, probs, (probs >= thr).astype(int), w),
           "isolated_line": {m: round(float(v), 4) for m, v in
                             scores(y, probs_alone, (probs_alone >= thr).astype(int), w).items()}}
    fold_results.append(res); print(json.dumps(res, indent=2))
    all_preds.append(pd.DataFrame({"fold": k, "block": test_df.block, "line": test_df.line, "count": w,
                                   "label": y, "prob_anomaly": probs, "pred": (probs >= thr).astype(int),
                                   "prob_isolated": probs_alone, "pred_isolated": (probs_alone >= thr).astype(int),
                                   "threshold": thr}))
    if USE_WANDB:
        import wandb
        if wandb.run is not None:
            wandb.run.summary.update({f"test/{m}": v for m, v in res.items() if isinstance(v, (int, float))})
            wandb.finish()
    if k == 0 and KEEP_FOLD0_MODEL:
        # best model of fold 0 (weights only, no optimizer state): it has never seen fold 0's test blocks,
        # so it can explain test errors honestly (BERTViz / Captum) without retraining
        trainer.save_model(f"{OUTPUT_DIR}/fold0_model"); tokenizer.save_pretrained(f"{OUTPUT_DIR}/fold0_model")
    del trainer, model
    if not KEEP_FOLD_CHECKPOINTS:   # results are saved; checkpoints are several GB each and fill the disk
        import shutil; shutil.rmtree(f"{OUTPUT_DIR}/fold{k}", ignore_errors=True)
    if has_gpu:
        torch.cuda.empty_cache()

preds_df = pd.concat(all_preds, ignore_index=True)
preds_df.to_csv(f"{OUTPUT_DIR}/line_predictions.csv", index=False)
""")

md("## 6. Results over all folds (every block tested once)")
code(r"""
import matplotlib.pyplot as plt

fr = pd.DataFrame(fold_results)
y, s, p, w = preds_df.label.values, preds_df.prob_anomaly.values, preds_df.pred.values, preds_df["count"].values

def cm_weighted(y, p, w):
    return [[int(w[(y == 0) & (p == 0)].sum()), int(w[(y == 0) & (p == 1)].sum())],
            [int(w[(y == 1) & (p == 0)].sum()), int(w[(y == 1) & (p == 1)].sum())]]

# bootstrap over BLOCKS (lines of a block are not independent)
per_block = preds_df.assign(tp=w * ((y == 1) & (p == 1)), fp=w * ((y == 0) & (p == 1)),
                            fn=w * ((y == 1) & (p == 0))).groupby("block")[["tp", "fp", "fn"]].sum().values
rng = np.random.default_rng(SEED); boot = []
for _ in range(2000):
    t = per_block[rng.integers(0, len(per_block), len(per_block))].sum(axis=0)
    boot.append(2 * t[0] / (2 * t[0] + t[1] + t[2]) if t[0] else 0.0)

run_card["training"] = {"method": "full fine-tuning", "input": "log line + block context (sentence pair)",
                        "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
                        "train_lines_per_block": TRAIN_LINES_PER_BLOCK, "warmup_ratio": WARMUP_RATIO,
                        "optimizer": "adamw_torch", "precision": precision_name,
                        "threshold": "tuned on validation per fold" if TUNE_THRESHOLD else 0.5,
                        "total_train_minutes": round(float(fr.train_minutes.sum()), 1)}
run_card["cross_validation"] = {
    "folds_run": list(fr.fold), "per_fold": fold_results,
    "mean": {m: round(float(fr[m].mean()), 4) for m in ["f1_anomaly", "precision_anomaly", "recall_anomaly", "accuracy"]},
    "std":  {m: round(float(fr[m].std(ddof=0)), 4) for m in ["f1_anomaly", "precision_anomaly", "recall_anomaly"]},
}
run_card["test_pooled_per_log_line"] = {
    **scores(y, s, p, w), "log_lines": int(w.sum()), "anomalous_log_lines": int(w[y == 1].sum()),
    "f1_anomaly_ci95_block_bootstrap": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
    "confusion_matrix_lines": cm_weighted(y, p, w)}
p5 = (s >= 0.5).astype(int)   # same predictions with the fixed default threshold 0.5
run_card["test_pooled_per_log_line_at_0.5"] = {**scores(y, s, p5, w), "confusion_matrix_lines": cm_weighted(y, p5, w)}
pa = preds_df.pred_isolated.values
run_card["test_pooled_isolated_line"] = {**scores(y, preds_df.prob_isolated.values, pa, w),
                                         "confusion_matrix_lines": cm_weighted(y, pa, w)}
# block view: a block counts as detected if any of its lines is flagged
bv = preds_df.groupby("block").agg(label=("label", "max"), pred=("pred", "max"), prob=("prob_anomaly", "max"))
run_card["test_pooled_per_block"] = {**scores(bv.label.values, bv.prob.values, bv.pred.values),
                                     "confusion_matrix": confusion_matrix(bv.label, bv.pred, labels=[0, 1]).tolist()}

print(fr[["fold", "threshold", "f1_anomaly", "precision_anomaly", "recall_anomaly", "train_minutes"]].to_string(index=False))
for name in ["test_pooled_per_log_line", "test_pooled_per_log_line_at_0.5", "test_pooled_per_block", "test_pooled_isolated_line"]:
    print(f"\n{name}:"); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in run_card[name].items()}, indent=2))

cm = np.array(run_card["test_pooled_per_log_line"]["confusion_matrix_lines"])
fig, ax = plt.subplots(figsize=(4, 4)); ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center")
ax.set_xticks([0, 1], ["Normal", "Anomaly"]); ax.set_yticks([0, 1], ["Normal", "Anomaly"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{MODEL_KEY} - log lines (with context)")
fig.tight_layout(); fig.savefig(f"{OUTPUT_DIR}/confusion_lines.png", dpi=200); plt.show()

with open(f"{OUTPUT_DIR}/run_card.json", "w") as f:
    json.dump(run_card, f, indent=2, default=str)
print("saved", f"{OUTPUT_DIR}/run_card.json")
""")

md(r"""
## Output
`results_<model>-hdfs-linectx-42/` contains `run_card.json` (settings, per-fold results, pooled results per log
line, per block and for isolated lines, with a block-bootstrap 95 % CI), `line_predictions.csv` (every test
message with its block, count, label, prediction with and without context) and `confusion_lines.png`.
Fold checkpoints are in `fold*/` and can be deleted afterwards.
""")


md(r"""
## 7. Final model on all blocks (optional, `PUSH_TO_HUB=1`)
The fold models only measure accuracy. The model for the application is trained once more on all blocks
(10 % held out for epoch and threshold selection). Its expected accuracy is the cross-validation result above.
""")
code(r"""
if PUSH_TO_HUB:
    tr_b, va_b = train_test_split(blk, test_size=VAL_FRACTION, stratify=blk.label, random_state=SEED)
    train_df, val_df = train_rows(set(tr_b.block)), train_rows(set(va_b.block))
    train_bal = oversample_minority(train_df) if OVERSAMPLE else train_df
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label={0: "Normal", 1: "Anomaly"}, label2id={"Normal": 0, "Anomaly": 1}).float()
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/final", run_name=f"{RUN_NAME}-final",
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=64,
        learning_rate=LEARNING_RATE, optim="adamw_torch", num_train_epochs=EPOCHS,
        warmup_steps=warmup_steps_for(len(train_bal)),
        bf16=use_bf16, fp16=use_fp16, logging_steps=50, save_strategy="epoch", **{eval_key: "epoch"},
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="f1_anomaly",
        greater_is_better=True, report_to=["wandb"] if USE_WANDB else [], seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=to_ds(train_bal), eval_dataset=to_ds(val_df),
                      data_collator=collator, compute_metrics=compute_metrics, callbacks=[StopOnNaN()])
    trainer.train()
    if getattr(trainer.state, "diverged", False):
        raise RuntimeError("Final model diverged (NaN); nothing pushed.")
    # fixed 0.5 by default: tuned thresholds were unstable across folds (scores are almost always ~0 or ~1)
    final_thr = float(os.environ.get("FINAL_THRESHOLD", 0.5))
    trainer.model.config.anomaly_threshold = float(final_thr)
    trainer.model.config.input_format = "pair: (masked log line, block summary 'Nx message ; ...')"
    run_card["final_model_threshold"] = float(final_thr)
    final_dir = f"{OUTPUT_DIR}/final_model"
    trainer.save_model(final_dir); tokenizer.save_pretrained(final_dir)

    pl, iso = run_card["test_pooled_per_log_line"], run_card["test_pooled_isolated_line"]
    card = "\n".join([
        "---", f"base_model: {MODEL_NAME}", "pipeline_tag: text-classification",
        "tags:", "- log-anomaly-detection", "- hdfs", f"- {MODEL_KEY}", "---", "",
        f"# {MODEL_NAME.split('/')[-1]} for line-level HDFS log anomaly detection with block context", "",
        "**Input:** a sentence pair `(log line, block summary)`. Block IDs, IPs and long numbers are replaced by "
        "`BLK`, `IP`, `N`; the block summary lists each message of the block once with its count (`3x message ; ...`).  ",
        "**Labels:** 0 = Normal, 1 = Anomaly (official HDFS_v1 block label, inherited by each line).  ",
        f"**Data:** [LogHub HDFS_v1](https://doi.org/10.5281/zenodo.8196385), {run_card['data']['blocks']} sampled blocks.", "",
        f"## Expected accuracy ({N_FOLDS}-fold cross-validation by block, per log line)",
        "| Metric | With block context | Isolated line |", "|---|---|---|",
        *[f"| {m} | {pl[m]:.4f} | {iso[m]:.4f} |" for m in ["f1_anomaly", "precision_anomaly", "recall_anomaly", "roc_auc"] if m in pl],
        f"| F1 95 % CI (block bootstrap) | {pl['f1_anomaly_ci95_block_bootstrap']} | |",
        f"| Decision threshold | {final_thr:.4f} (`anomaly_threshold` in config.json) | |", "",
        f"Full fine-tuning, {EPOCHS} epochs, batch {BATCH_SIZE}, lr {LEARNING_RATE}, {precision_name}, "
        f"{run_card['gpu']} ({run_card['platform']}), run `{RUN_NAME}`, {run_card['date']}.", ""])
    with open(f"{final_dir}/README.md", "w") as f:
        f.write(card)
    from huggingface_hub import ModelCard
    commit = trainer.model.push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: final model")
    tokenizer.push_to_hub(HUB_REPO)
    ModelCard(card).push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: model card")
    run_card["hub"] = {"repo": HUB_REPO, "commit": str(getattr(commit, "oid", commit))}
    with open(f"{OUTPUT_DIR}/run_card.json", "w") as f:
        json.dump(run_card, f, indent=2, default=str)
    print("pushed to https://huggingface.co/" + HUB_REPO)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open("line_context_finetuning.ipynb", "w"), indent=1)
py = ['"""Line-level log anomaly detection with block context on HDFS_v1 (script version of line_context_finetuning.ipynb).',
      'Install once: pip install -U transformers datasets accelerate scikit-learn sentencepiece protobuf wandb huggingface_hub matplotlib',
      'Run:          MODEL_KEY=distilbert python train_line_context.py      (FOLDS=0 for a single quick fold)',
      '"""', 'import matplotlib', 'matplotlib.use("Agg")', '']
for c in cells:
    if c["cell_type"] == "code":
        ls = [l for l in c["source"].split("\n") if not l.lstrip().startswith("!")]
        if any(l.strip() for l in ls):
            py.append("\n".join(ls)); py.append("")
    else:
        py.append("\n".join("# " + l for l in c["source"].split("\n"))); py.append("")
open("train_line_context.py", "w").write("\n".join(py))
print("cells:", len(cells))
