"""Block-level log anomaly detection on HDFS_v1 (script version of block_finetuning_hdfs.ipynb).
Install once: pip install -U transformers datasets accelerate scikit-learn sentencepiece protobuf wandb huggingface_hub matplotlib
Run:          MODEL_KEY=distilbert python train_block_hdfs.py      (FOLDS=0 for a single quick fold)
"""
import matplotlib
matplotlib.use("Agg")

# # Block-level log anomaly detection with encoder models (HDFS_v1, version 2026-11-09e)
# 
# Data: the original **LogHub HDFS_v1** benchmark (Xu et al. 2009; 11.2 million log lines, 575,061 blocks with official
# block labels), downloaded from Zenodo (DOI 10.5281/zenodo.8196385). A stratified random sample of `N_BLOCKS`
# complete blocks (default 20,000) keeps training fast while preserving the real anomaly rate (about 2.9 %).
# 
# The ground-truth label belongs to a **block**, so this notebook classifies **whole blocks**: each sample is one
# block, built from all of its log lines.
# 
# How a block is turned into text:
# 1. Block IDs, IP addresses and long numeric IDs are replaced by placeholders (`BLK`, `IP`, `N`),
#    so the model cannot recognise individual blocks or machines.
# 2. Identical messages are counted and listed once, e.g. `3x Receiving block BLK src: IP dest: IP`.
#    This keeps the text short and keeps the signals that matter: which messages occur and how often.
# 3. Messages keep their time order; consecutive repeats are collapsed into one entry with a count.
# 
# Evaluation: **5-fold cross-validation by block** (stratified). Every block is tested exactly once by a model
# that never saw it. Inside each fold, 10 % of the training blocks are held out for checkpoint selection, and
# anomalous blocks are oversampled in the training part only.
# 
# The final model, trained on all blocks, is pushed to `Dumi2025/log-anomaly-block-<base model>` (only with `PUSH_TO_HUB=1`).
# 
# Change `MODEL_KEY` for another model. Script version: `MODEL_KEY=distilbert python train_block_hdfs.py`
# Secrets come from environment variables (`HF_TOKEN`, `WANDB_API_KEY`) or a prompt. **Never paste tokens into a cell.**

# ## Configuration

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
KEEP_ORDER   = True     # HDFS.log is in time order, so the message order can be kept
SEED         = 42
N_FOLDS      = 5
FOLDS_TO_RUN = os.environ.get("FOLDS", "all")   # "all" or e.g. "0" / "0,1" for a quick look
VAL_FRACTION = 0.10     # of each fold's training blocks, for checkpoint selection
OVERSAMPLE   = True     # anomalous blocks, training part only
MAX_LENGTH   = None     # None = choose from the block-length distribution (capped at 512)

# ---- Training ---------------------------------------------------------------
BATCH_SIZE    = 16
EPOCHS        = float(os.environ.get("EPOCHS", 3))
WARMUP_RATIO  = 0.06

# ---- Outputs ----------------------------------------------------------------
RUN_NAME    = f"{MODEL_KEY}-hdfs-block-{SEED}"
OUTPUT_DIR  = f"./results_{RUN_NAME}"
USE_WANDB   = os.environ.get("USE_WANDB", "1") == "1"
PUSH_TO_HUB = os.environ.get("PUSH_TO_HUB", "0") == "1"   # PUSH_TO_HUB=1: train a final model on all blocks and push it
HUB_REPO    = os.environ.get("HUB_REPO", f"Dumi2025/hdfs-block-anomaly-{MODEL_NAME.split('/')[-1]}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(MODEL_NAME, LEARNING_RATE, RUN_NAME)

# ## Environment and run card

import sys, json, time, platform, datetime, random, re
import numpy as np, pandas as pd
import torch, transformers, datasets, sklearn

def detect_platform():
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return "Google Colab"
    if "RUNPOD_POD_ID" in os.environ:
        return "RunPod"
    return platform.node()

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
run_card = {
    "run_name": RUN_NAME, "task": "block-level classification",
    "date": datetime.datetime.now().isoformat(timespec="seconds"),
    "model": MODEL_NAME, "platform": detect_platform(), "gpu": gpu,
    "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                 "transformers": transformers.__version__, "datasets": datasets.__version__,
                 "scikit-learn": sklearn.__version__, "numpy": np.__version__},
}
print(json.dumps(run_card, indent=2))

# ## Secrets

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

# ## 1. Download HDFS_v1 (LogHub) and build one sample per block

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
        text = f"{m.group(1)} {m.group(2)}: {m.group(3)}" if m else raw.strip()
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

# ## 2. Tokeniser and input length

from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
lengths = [len(x) for x in tokenizer(blocks.text.sample(min(3000, len(blocks)), random_state=SEED).tolist(),
                                    truncation=False)["input_ids"]]
if MAX_LENGTH is None:
    MAX_LENGTH = min(512, max(64, int(np.ceil(np.percentile(lengths, 99) * 1.1 / 8) * 8)))
run_card["data"]["token_length"] = {"p50": int(np.percentile(lengths, 50)), "p99": int(np.percentile(lengths, 99)),
                                    "max_seen": int(max(lengths)), "max_length_used": MAX_LENGTH,
                                    "share_truncated": round(float(np.mean(np.array(lengths) > MAX_LENGTH)), 4)}
print(run_card["data"]["token_length"])

def to_ds(d):
    ds = Dataset.from_pandas(d[["text", "label"]].reset_index(drop=True))
    ds = ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LENGTH), batched=True)
    return ds.remove_columns(["text"]).rename_column("label", "labels")

collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ## 3. Helpers: oversampling, metrics, NaN guard

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             average_precision_score, confusion_matrix)
from transformers import TrainerCallback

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

def scores(labels, probs, preds):
    p, r, f, _ = precision_recall_fscore_support(labels, preds, labels=[1], zero_division=0)
    out = {"accuracy": accuracy_score(labels, preds), "precision_anomaly": float(p[0]),
           "recall_anomaly": float(r[0]), "f1_anomaly": float(f[0])}
    if len(set(labels)) == 2:
        out["roc_auc"] = roc_auc_score(labels, probs)
        out["pr_auc"] = average_precision_score(labels, probs)
    return out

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
    # transformers 5.x removed `warmup_ratio`; convert the ratio into a number of steps (works in every version)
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

# ## 4. 5-fold cross-validation by block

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

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(blocks, blocks.label))
fold_ids = range(N_FOLDS) if FOLDS_TO_RUN == "all" else [int(x) for x in FOLDS_TO_RUN.split(",")]

all_preds, fold_results = [], []
for k in fold_ids:
    train_idx, test_idx = folds[k]
    train_all, test_df = blocks.iloc[train_idx], blocks.iloc[test_idx]
    train_df, val_df = train_test_split(train_all, test_size=VAL_FRACTION, stratify=train_all.label,
                                        random_state=SEED)
    assert not (set(train_df.block) & set(test_df.block)) and not (set(val_df.block) & set(test_df.block))
    train_bal = oversample_minority(train_df) if OVERSAMPLE else train_df

    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label={0: "Normal", 1: "Anomaly"}, label2id={"Normal": 0, "Anomaly": 1}).float()

    fold_dir = f"{OUTPUT_DIR}/fold{k}"
    args = TrainingArguments(
        output_dir=fold_dir, run_name=f"{RUN_NAME}-fold{k}",
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=64,
        learning_rate=LEARNING_RATE, optim="adamw_torch", num_train_epochs=EPOCHS, warmup_steps=warmup_steps_for(len(train_bal)),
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

    out = trainer.predict(to_ds(test_df))
    probs = softmax(np.asarray(out.predictions, dtype=np.float64))[:, 1]
    preds = (probs >= 0.5).astype(int)
    res = {"fold": k, "test_blocks": len(test_df), "test_anomalous_blocks": int(test_df.label.sum()),
           "train_minutes": round(minutes, 1), "best_checkpoint": trainer.state.best_model_checkpoint,
           **scores(test_df.label.values, probs, preds)}
    fold_results.append(res); print(json.dumps(res, indent=2))
    all_preds.append(pd.DataFrame({"fold": k, "block": test_df.block.values, "label": test_df.label.values,
                                   "pred": preds, "prob_anomaly": probs, "n_lines": test_df.n_lines.values,
                                   "text": test_df.text.values}))
    if USE_WANDB:
        import wandb
        if wandb.run is not None:
            wandb.run.summary.update({f"test/{m}": v for m, v in res.items() if isinstance(v, (int, float))})
            wandb.finish()
    del trainer, model
    if has_gpu:
        torch.cuda.empty_cache()

preds_df = pd.concat(all_preds, ignore_index=True)
preds_df.to_csv(f"{OUTPUT_DIR}/block_predictions.csv", index=False)

# ## 5. Results over all folds (every block tested once)

import matplotlib.pyplot as plt

fr = pd.DataFrame(fold_results)
y, p, s = preds_df.label.values, preds_df.pred.values, preds_df.prob_anomaly.values
pooled = scores(y, s, p)
cm = confusion_matrix(y, p, labels=[0, 1])

# bootstrap 95 % CI for the pooled anomaly F1
rng = np.random.default_rng(SEED); n = len(y); boot = []
for _ in range(2000):
    i = rng.integers(0, n, n)
    tp = ((y[i] == 1) & (p[i] == 1)).sum(); fp = ((y[i] == 0) & (p[i] == 1)).sum(); fn = ((y[i] == 1) & (p[i] == 0)).sum()
    boot.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)

run_card["training"] = {"method": "full fine-tuning", "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
                        "epochs": EPOCHS, "warmup_ratio": WARMUP_RATIO, "optimizer": "adamw_torch",
                        "precision": precision_name, "checkpoint_selection": "best validation f1_anomaly per fold",
                        "total_train_minutes": round(float(fr.train_minutes.sum()), 1)}
run_card["cross_validation"] = {
    "folds_run": list(fr.fold), "per_fold": fold_results,
    "mean": {m: round(float(fr[m].mean()), 4) for m in ["f1_anomaly", "precision_anomaly", "recall_anomaly", "accuracy"]},
    "std":  {m: round(float(fr[m].std(ddof=0)), 4) for m in ["f1_anomaly", "precision_anomaly", "recall_anomaly"]},
}
run_card["test_pooled"] = {**pooled, "blocks": int(n), "anomalous_blocks": int(y.sum()),
                           "f1_anomaly_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                                               round(float(np.percentile(boot, 97.5)), 4)],
                           "confusion_matrix": cm.tolist()}
print(fr[["fold", "f1_anomaly", "precision_anomaly", "recall_anomaly", "accuracy", "train_minutes"]].to_string(index=False))
print(json.dumps(run_card["test_pooled"], indent=2))

fig, ax = plt.subplots(figsize=(4, 4)); ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center")
ax.set_xticks([0, 1], ["Normal", "Anomaly"]); ax.set_yticks([0, 1], ["Normal", "Anomaly"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{MODEL_KEY} - blocks, {len(fr)} folds")
fig.tight_layout(); fig.savefig(f"{OUTPUT_DIR}/confusion_blocks.png", dpi=200); plt.show()

with open(f"{OUTPUT_DIR}/run_card.json", "w") as f:
    json.dump(run_card, f, indent=2, default=str)
print("saved", f"{OUTPUT_DIR}/run_card.json")

# ## 6. Final model on all blocks (pushed to the Hugging Face Hub)
# The fold models are only for measuring accuracy. The model for the application is trained once more on **all**
# blocks (10 % held out to pick the best epoch) with the same settings. Its expected accuracy is the
# cross-validation result above, which is written into the model card.

if PUSH_TO_HUB:
    train_df, val_df = train_test_split(blocks, test_size=VAL_FRACTION, stratify=blocks.label, random_state=SEED)
    train_bal = oversample_minority(train_df) if OVERSAMPLE else train_df
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label={0: "Normal", 1: "Anomaly"}, label2id={"Normal": 0, "Anomaly": 1}).float()
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/final", run_name=f"{RUN_NAME}-final",
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=64,
        learning_rate=LEARNING_RATE, optim="adamw_torch", num_train_epochs=EPOCHS, warmup_steps=warmup_steps_for(len(train_bal)),
        bf16=use_bf16, fp16=use_fp16, logging_steps=50, save_strategy="epoch", **{eval_key: "epoch"},
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="f1_anomaly",
        greater_is_better=True, report_to=["wandb"] if USE_WANDB else [], seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=to_ds(train_bal), eval_dataset=to_ds(val_df),
                      data_collator=collator, compute_metrics=compute_metrics, callbacks=[StopOnNaN()])
    trainer.train()
    if getattr(trainer.state, "diverged", False):
        raise RuntimeError("Final model diverged (NaN); nothing pushed.")

    final_dir = f"{OUTPUT_DIR}/final_model"
    trainer.save_model(final_dir); tokenizer.save_pretrained(final_dir)

    cv, pooled = run_card["cross_validation"], run_card["test_pooled"]
    def f4(x):
        return f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"
    card = "\n".join([
        "---",
        f"base_model: {MODEL_NAME}",
        "datasets:", "- loghub/HDFS_v1",
        "pipeline_tag: text-classification",
        "tags:", "- log-anomaly-detection", "- hdfs", "- block-level", f"- {MODEL_KEY}",
        "---", "",
        f"# {MODEL_NAME.split('/')[-1]} for block-level HDFS log anomaly detection", "",
        f"**Base model:** [{MODEL_NAME}](https://huggingface.co/{MODEL_NAME})  ",
        "**Task:** classify a whole HDFS **block** (all its log lines) as Normal (0) or Anomaly (1).  ",
        "**Dataset:** [LogHub HDFS_v1](https://doi.org/10.5281/zenodo.8196385) (Xu et al. 2009), stratified sample - "
        f"{run_card['data']['blocks']} blocks, {run_card['data']['anomalous_blocks']} anomalous.", "",
        "## Input format",
        "All log lines of one block; block IDs, IP addresses and long numeric IDs replaced by `BLK`, `IP`, `N`; "
        "consecutive identical messages collapsed into counts, in time order, joined with ` ; `, e.g. "
        "`1x IP:writeBlock BLK received exception java.io.IOException ; 3x Receiving block BLK src: /IP dest: /IP`", "",
        f"## Expected accuracy ({N_FOLDS}-fold cross-validation by block, every block tested once)",
        "| Metric | Value |", "|---|---|",
        f"| F1 (anomaly), pooled | {f4(pooled['f1_anomaly'])} (95 % CI {pooled['f1_anomaly_ci95'][0]}-{pooled['f1_anomaly_ci95'][1]}) |",
        f"| Precision (anomaly) | {f4(pooled['precision_anomaly'])} |",
        f"| Recall (anomaly) | {f4(pooled['recall_anomaly'])} |",
        f"| F1 per fold, mean +/- std | {f4(cv['mean']['f1_anomaly'])} +/- {f4(cv['std']['f1_anomaly'])} |", "",
        "## Training",
        f"Full fine-tuning on all blocks (10 % held out for epoch selection), {EPOCHS} epochs, batch {BATCH_SIZE}, "
        f"learning rate {LEARNING_RATE}, {precision_name}, anomalous blocks oversampled in training only. "
        f"Hardware: {run_card['gpu']} ({run_card['platform']}). Run `{RUN_NAME}`, {run_card['date']}.", ""])
    with open(f"{final_dir}/README.md", "w") as f:
        f.write(card)

    from huggingface_hub import ModelCard
    commit = trainer.model.push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: final model on all blocks")
    tokenizer.push_to_hub(HUB_REPO)
    ModelCard(card).push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: model card")
    run_card["hub"] = {"repo": HUB_REPO, "commit": str(getattr(commit, "oid", commit))}
    with open(f"{OUTPUT_DIR}/run_card.json", "w") as f:
        json.dump(run_card, f, indent=2, default=str)
    if USE_WANDB:
        import wandb
        if wandb.run is not None:
            wandb.finish()
    print("pushed to https://huggingface.co/" + HUB_REPO)

# ## Output
# `results_<model>-block-42/` contains `run_card.json` (data counts, settings, per-fold and pooled results with a
# 95 % confidence interval), `block_predictions.csv` (every block with its fold, label, prediction and probability)
# and `confusion_blocks.png`. Fold checkpoints are in `fold*/` and can be deleted afterwards.
