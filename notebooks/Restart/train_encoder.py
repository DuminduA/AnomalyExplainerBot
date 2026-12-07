"""Encoder fine-tuning for log anomaly detection (script version of encoder_finetuning.ipynb).

Install once:  pip install -U transformers datasets accelerate evaluate scikit-learn sentencepiece protobuf wandb huggingface_hub matplotlib
Run:           MODEL_KEY=deberta python train_encoder.py
Needs env vars HF_TOKEN (write) and WANDB_API_KEY, or USE_WANDB=0 / PUSH_TO_HUB=0.
"""
import matplotlib
matplotlib.use("Agg")

# # Encoder fine-tuning for log anomaly detection (version 2026-11-07c)
# 
# Fine-tunes one encoder model (DeBERTa, RoBERTa, BERT, DistilBERT, ELECTRA, ALBERT) on the
# HDFS-derived dataset `Prasasthy/trainforother` as a binary Normal/Anomaly classifier.
# 
# **To train a different model, change `MODEL_KEY` in the Configuration cell.** Everything else stays the same,
# so every encoder is trained with an identical pipeline and the results are directly comparable.
# 
# Pipeline (in this order):
# 1. Load the dataset and (optionally) remove exact duplicate rows.
# 2. Split **first** into train / validation / test (stratified, seed 42).
# 3. Oversample the anomaly class **in the training split only**.
# 4. Tokenise, fine-tune the full model, keep the checkpoint with the best anomaly-class F1 on validation.
# 5. Evaluate once on the untouched test split.
# 6. Save a `run_card.json` with every fact needed for the thesis (platform, GPU, versions, data counts,
#    hyperparameters, training time, chosen checkpoint, test metrics).
# 
# Secrets (Hugging Face / Weights & Biases) are read from Colab *Secrets*, environment variables, or a prompt.
# **Never paste tokens into a cell.**
# 
# **Run all encoders on one RunPod pod (cheapest):** open a terminal in Jupyter and run
# ```bash
# for m in roberta deberta bert distilbert; do
#   MODEL_KEY=$m jupyter nbconvert --to notebook --execute encoder_finetuning.ipynb \
#     --ExecutePreprocessor.timeout=-1 --output run_$m.ipynb
# done
# ```
# Each model writes its own `results_<model>-anomaly-42/` folder with `run_card.json`.
# W&B logging and pushing to the Hub are on by default: set `HF_TOKEN` (a *write* token) and
# `WANDB_API_KEY` as pod environment variables first, or set `USE_WANDB=0` / `PUSH_TO_HUB=0` to switch them off.
# The same code is also available as `train_encoder.py` (`MODEL_KEY=deberta python train_encoder.py`).

# ## Configuration

import os

# ---- Choose the model -------------------------------------------------------
MODEL_KEY = os.environ.get("MODEL_KEY", "deberta")   # one of: deberta, roberta, bert, distilbert, electra, albert

# Base checkpoint, default learning rate and training precision per model.
# (DeBERTa-v3 and ALBERT are usually unstable at 5e-5, so they get lower rates.
#  DeBERTa-v3 produces NaN in mixed precision, so it trains in full fp32.)
MODELS = {
    "deberta":    {"checkpoint": "microsoft/deberta-v3-base",          "lr": 2e-5, "precision": "fp32"},
    "roberta":    {"checkpoint": "FacebookAI/roberta-base",            "lr": 5e-5, "precision": "auto"},
    "bert":       {"checkpoint": "google-bert/bert-base-uncased",      "lr": 5e-5, "precision": "auto"},
    "distilbert": {"checkpoint": "distilbert/distilbert-base-uncased", "lr": 5e-5, "precision": "auto"},
    "electra":    {"checkpoint": "google/electra-base-discriminator",  "lr": 5e-5, "precision": "auto"},
    "albert":     {"checkpoint": "albert/albert-base-v2",              "lr": 3e-5, "precision": "auto"},
}
MODEL_NAME    = MODELS[MODEL_KEY]["checkpoint"]
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", MODELS[MODEL_KEY]["lr"]))
PRECISION     = os.environ.get("PRECISION", MODELS[MODEL_KEY]["precision"])   # auto | bf16 | fp16 | fp32

# ---- Data -------------------------------------------------------------------
DATASET_NAME   = "Prasasthy/trainforother"
SEED           = 42
DEDUPLICATE    = True    # drop exact duplicate (text, label) rows before splitting
VAL_FRACTION   = 0.10
TEST_FRACTION  = 0.10
OVERSAMPLE     = True    # oversample anomalies in the TRAIN split only
MAX_LENGTH     = None    # None = choose automatically from the token-length distribution (capped at 512)

# Optional: an extra fixed test file (CSV with columns `text`, `label`), e.g. the 500-line thesis test set
EXTERNAL_TEST_CSV = None

# ---- Training (same values as the deployed RoBERTa unless noted) --------------
BATCH_SIZE     = 32
GRAD_ACCUM     = 1
MAX_STEPS      = 10_000
WARMUP_STEPS   = 100
LOGGING_STEPS  = 100
EVAL_STEPS     = 1_000
SAVE_STEPS     = 1_000

# ---- Outputs ----------------------------------------------------------------
RUN_NAME    = f"{MODEL_KEY}-anomaly-{SEED}"
OUTPUT_DIR  = f"./results_{RUN_NAME}"
USE_WANDB   = os.environ.get("USE_WANDB", "1") == "1"     # set USE_WANDB=0 to switch off
PUSH_TO_HUB = os.environ.get("PUSH_TO_HUB", "1") == "1"   # set PUSH_TO_HUB=0 to switch off
# Repo name includes the full base model name, e.g. Dumi2025/log-anomaly-detection-deberta-v3-base
HUB_REPO    = os.environ.get("HUB_REPO", f"Dumi2025/log-anomaly-detection-{MODEL_NAME.split('/')[-1]}")

print(MODEL_NAME, LEARNING_RATE, RUN_NAME)

# ## Environment and run card

import os, sys, json, time, platform, datetime, random
import numpy as np
import torch, transformers, datasets, accelerate, sklearn

def detect_platform():
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return "Google Colab"
    if "RUNPOD_POD_ID" in os.environ:
        return "RunPod"
    return platform.node()

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
gpu_mem = (round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
           if torch.cuda.is_available() else None)

run_card = {
    "run_name": RUN_NAME,
    "date": datetime.datetime.now().isoformat(timespec="seconds"),
    "model": MODEL_NAME,
    "platform": detect_platform(),
    "gpu": gpu,
    "gpu_memory_gb": gpu_mem,
    "versions": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "accelerate": accelerate.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
    },
}
print(json.dumps(run_card, indent=2))

# ## Secrets (W&B logging and pushing to the Hub)

from getpass import getpass

def get_secret(name):
    try:
        from google.colab import userdata   # Colab: add it under the key icon "Secrets"
        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name]
    interactive = "ipykernel" in sys.modules or (sys.stdin is not None and sys.stdin.isatty())
    if not interactive:
        raise RuntimeError(f"{name} is not set. Add it as a pod environment variable "
                           f"(or set USE_WANDB=0 / PUSH_TO_HUB=0).")
    return getpass(f"{name}: ")

if USE_WANDB:
    os.environ["WANDB_API_KEY"] = get_secret("WANDB_API_KEY")
    os.environ["WANDB_PROJECT"] = "log-anomaly-detection"
if PUSH_TO_HUB:
    from huggingface_hub import login
    login(token=get_secret("HF_TOKEN"))

# ## 1. Load data and remove duplicates

import pandas as pd
from datasets import load_dataset

raw = load_dataset(DATASET_NAME)["train"].to_pandas()[["text", "label"]]
counts_raw = raw["label"].value_counts().to_dict()
n_raw = len(raw)

n_dup = int(raw.duplicated(subset=["text", "label"]).sum())
df = raw.drop_duplicates(subset=["text", "label"]).reset_index(drop=True) if DEDUPLICATE else raw

# The same text should never carry both labels; report it if it does.
conflicting = int(df.groupby("text")["label"].nunique().gt(1).sum())

run_card["data"] = {
    "dataset": DATASET_NAME,
    "rows_raw": n_raw,
    "class_counts_raw": {int(k): int(v) for k, v in counts_raw.items()},
    "exact_duplicates_found": n_dup,
    "deduplicated": DEDUPLICATE,
    "rows_after_dedup": len(df),
    "texts_with_conflicting_labels": conflicting,
}
print(json.dumps(run_card["data"], indent=2))

# ## 2. Split first: train / validation / test (stratified)

from sklearn.model_selection import train_test_split

train_df, temp_df = train_test_split(
    df, test_size=VAL_FRACTION + TEST_FRACTION, stratify=df["label"], random_state=SEED)
val_df, test_df = train_test_split(
    temp_df, test_size=TEST_FRACTION / (VAL_FRACTION + TEST_FRACTION),
    stratify=temp_df["label"], random_state=SEED)

def counts(d):
    return {int(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}

# Leakage check: no log line may appear in more than one split.
overlap = {
    "train_val":  len(set(train_df.text) & set(val_df.text)),
    "train_test": len(set(train_df.text) & set(test_df.text)),
    "val_test":   len(set(val_df.text) & set(test_df.text)),
}
run_card["data"]["split"] = {
    "train": counts(train_df), "validation": counts(val_df), "test": counts(test_df),
    "text_overlap_between_splits": overlap,
}
print(json.dumps(run_card["data"]["split"], indent=2))

# ## 3. Oversample anomalies in the training split only

def oversample_minority(d, seed=SEED):
    # Repeat the minority class until both classes have the same size
    # (whole copies plus a random remainder), then shuffle.
    majority_label = d["label"].value_counts().idxmax()
    majority = d[d.label == majority_label]
    minority = d[d.label != majority_label]
    multiplier, remainder = divmod(len(majority), len(minority))
    rng = random.Random(seed)
    extra = minority.iloc[rng.sample(range(len(minority)), remainder)]
    balanced = pd.concat([majority] + [minority] * multiplier + [extra])
    return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)

train_bal = oversample_minority(train_df) if OVERSAMPLE else train_df
run_card["data"]["oversampling"] = {
    "applied": OVERSAMPLE, "applied_to": "train split only",
    "train_before": counts(train_df), "train_after": counts(train_bal),
}
print(json.dumps(run_card["data"]["oversampling"], indent=2))

# ## 4. Tokenise

from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if MAX_LENGTH is None:
    sample = train_df.text.sample(min(5000, len(train_df)), random_state=SEED).tolist()
    lengths = [len(x) for x in tokenizer(sample, truncation=False)["input_ids"]]
    p99 = int(np.percentile(lengths, 99))
    MAX_LENGTH = min(512, max(32, int(np.ceil(p99 * 1.1 / 8) * 8)))
    run_card["data"]["token_length"] = {"p50": int(np.percentile(lengths, 50)), "p99": p99, "max_seen": max(lengths)}
run_card["data"]["max_length"] = MAX_LENGTH
print("max_length =", MAX_LENGTH)

def to_ds(d):
    ds = Dataset.from_pandas(d[["text", "label"]].reset_index(drop=True))
    ds = ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LENGTH), batched=True)
    return ds.remove_columns(["text"]).rename_column("label", "labels")

train_ds, val_ds, test_ds = to_ds(train_bal), to_ds(val_df), to_ds(test_df)
collator = DataCollatorWithPadding(tokenizer=tokenizer)   # dynamic padding per batch

# ## 5. Model

from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2,
    id2label={0: "Normal", 1: "Anomaly"}, label2id={"Normal": 0, "Anomaly": 1})
# Newer transformers versions may load weights in their stored (half) precision.
# Always keep the master weights in fp32; mixed precision is applied by the Trainer.
model = model.float()
print("weights dtype:", next(model.parameters()).dtype)

# Sanity check: one forward pass on a training batch must give finite outputs.
_dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(_dev).eval()
_batch = collator([train_ds[i] for i in range(min(16, len(train_ds)))])
_batch = {k: v.to(_dev) for k, v in _batch.items() if k != "labels"}
with torch.no_grad():
    _out = model(**_batch).logits
if not torch.isfinite(_out).all():
    raise RuntimeError("The untrained model already produces NaN/inf outputs - "
                       "this is a loading/precision problem, not a training problem.")
print("sanity check: untrained model outputs are finite")
model.train()

n_params = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
run_card["model_parameters"] = {"total": n_params, "trainable": n_train}
print(f"{n_params:,} parameters, {n_train:,} trainable ({100 * n_train / n_params:.1f}%)")

# ## 6. Metrics

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score)

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits = np.asarray(logits, dtype=np.float64)
    bad = int((~np.isfinite(logits).all(axis=1)).sum())
    if bad:
        # The model produced NaN/inf outputs: report it instead of crashing.
        print(f"WARNING: {bad} of {len(logits)} predictions are NaN/inf - training has diverged.")
        return {"nonfinite_predictions": bad, "f1_anomaly": 0.0}
    probs = softmax(logits)[:, 1]
    preds = logits.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, labels=[1], zero_division=0)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision_anomaly": float(p[0]),
        "recall_anomaly": float(r[0]),
        "f1_anomaly": float(f[0]),
        "roc_auc": roc_auc_score(labels, probs),
        "pr_auc": average_precision_score(labels, probs),
        "nonfinite_predictions": 0,
    }

# ## 7. Train

import inspect
from transformers import TrainingArguments, Trainer, set_seed

set_seed(SEED)
has_gpu = torch.cuda.is_available()
if PRECISION == "auto":
    use_bf16 = has_gpu and torch.cuda.is_bf16_supported()
    use_fp16 = has_gpu and not use_bf16
else:
    use_bf16 = has_gpu and PRECISION == "bf16"
    use_fp16 = has_gpu and PRECISION == "fp16"
print("precision:", "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
      "| learning rate:", LEARNING_RATE)

from transformers import TrainerCallback

class StopOnNaN(TrainerCallback):
    # Stop as soon as the loss or the validation outputs become NaN/inf,
    # so a diverged run does not keep using GPU time.
    def on_log(self, args, state, control, logs=None, **kwargs):
        loss = (logs or {}).get("loss")
        if loss is not None and not np.isfinite(loss):
            print(f"STOPPING: training loss is {loss} at step {state.global_step}.")
            state.diverged = True
            control.should_training_stop = True
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if (metrics or {}).get("eval_nonfinite_predictions", 0) > 0:
            print(f"STOPPING: NaN/inf validation outputs at step {state.global_step}.")
            state.diverged = True
            control.should_training_stop = True
        return control

# The argument was renamed in newer transformers versions.
eval_key = ("eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
            else "evaluation_strategy")

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    run_name=RUN_NAME,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=64,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    optim="adamw_torch",
    max_steps=MAX_STEPS,
    warmup_steps=WARMUP_STEPS,
    bf16=use_bf16,
    fp16=use_fp16,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    eval_steps=EVAL_STEPS,
    **{eval_key: "steps"},
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1_anomaly",
    greater_is_better=True,
    report_to=["wandb"] if USE_WANDB else [],
    seed=SEED,
)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=collator, compute_metrics=compute_metrics,
                  callbacks=[StopOnNaN()])

t0 = time.time()
train_result = trainer.train()
train_seconds = time.time() - t0
if getattr(trainer.state, "diverged", False):
    raise RuntimeError("Training diverged (NaN). Try a lower LEARNING_RATE for this model; "
                       "nothing was saved or pushed.")

run_card["training"] = {
    "method": "full fine-tuning",
    "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
    "max_steps": MAX_STEPS, "warmup_steps": WARMUP_STEPS, "optimizer": "adamw_torch",
    "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
    "eval_every_steps": EVAL_STEPS,
    "epochs_completed": round(train_result.metrics.get("epoch", float("nan")), 3),
    "training_time_minutes": round(train_seconds / 60, 1),
    "checkpoint_selection": "best validation f1_anomaly",
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "best_validation_f1_anomaly": trainer.state.best_metric,
}
print(json.dumps(run_card["training"], indent=2))

# ## 8. Evaluate once on the held-out test split

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, precision_recall_curve

def evaluate_split(ds, name, texts=None):
    out = trainer.predict(ds)
    preds = out.predictions.argmax(axis=1)
    labels = out.label_ids
    probs = softmax(out.predictions)[:, 1]

    # Save every prediction for later error analysis
    pred_df = pd.DataFrame({"label": labels, "pred": preds, "prob_anomaly": probs})
    if texts is not None:
        pred_df.insert(0, "text", list(texts))
    pred_df.to_csv(f"{OUTPUT_DIR}/{name}_predictions.csv", index=False)

    # ROC and precision-recall curves
    fpr, tpr, _ = roc_curve(labels, probs)
    prec, rec, _ = precision_recall_curve(labels, probs)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    axes[0].plot(fpr, tpr); axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC")
    axes[1].plot(rec, prec)
    axes[1].set_xlabel("Recall (anomaly)"); axes[1].set_ylabel("Precision (anomaly)"); axes[1].set_title("Precision-recall")
    fig.suptitle(f"{MODEL_KEY} - {name}"); fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/curves_{name}.png", dpi=200); plt.show()

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    print(f"--- {name} ---")
    print(classification_report(labels, preds, target_names=["Normal", "Anomaly"], digits=4, zero_division=0))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["Normal", "Anomaly"]); ax.set_yticks([0, 1], ["Normal", "Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{MODEL_KEY} - {name}")
    fig.tight_layout(); fig.savefig(f"{OUTPUT_DIR}/confusion_{name}.png", dpi=200); plt.show()
    m = {k.replace("test_", ""): float(v) for k, v in out.metrics.items()
         if any(s in k for s in ["accuracy", "precision", "recall", "f1", "auc"])}
    m["confusion_matrix"] = cm.tolist()
    return m

run_card["test"] = evaluate_split(test_ds, "test", texts=test_df.text)

if EXTERNAL_TEST_CSV:
    ext = pd.read_csv(EXTERNAL_TEST_CSV)[["text", "label"]]
    run_card["external_test"] = {"file": EXTERNAL_TEST_CSV, "counts": counts(ext),
                                 **evaluate_split(to_ds(ext), "external_test", texts=ext.text)}

# ## 9. Inference speed and model size (one log line at a time, as in the deployed app)

def measure_latency(model, device, texts, n=200, warmup=20):
    model.to(device).eval()
    times = []
    with torch.no_grad():
        for i, t in enumerate(texts[: n + warmup]):
            inputs = tokenizer(t, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(**inputs)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(times)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "lines_measured": len(times)}

sample_texts = test_df.text.sample(min(220, len(test_df)), random_state=SEED).tolist()
speed = {}
if torch.cuda.is_available():
    speed["gpu"] = {"device": gpu, **measure_latency(trainer.model, "cuda", sample_texts)}
speed["cpu"] = {"device": platform.processor() or platform.machine(),
                "threads": torch.get_num_threads(),
                **measure_latency(trainer.model, "cpu", sample_texts, n=100)}
if torch.cuda.is_available():
    trainer.model.to("cuda")

size_mb = sum(p.numel() * p.element_size() for p in trainer.model.parameters()) / 1024**2
run_card["inference"] = {
    "batch": "single log line per call",
    "speed": speed,
    "model_size_mb_fp32": round(size_mb, 1),
    "note": "CPU timing is on the training machine; re-measure on the deployment VM for the thesis.",
}
print(json.dumps(run_card["inference"], indent=2))

# ## 10. Save model and run card (and optionally push to the Hub)

final_dir = f"{OUTPUT_DIR}/final_model"
trainer.save_model(final_dir)          # this is the best checkpoint, loaded at the end of training
tokenizer.save_pretrained(final_dir)

def model_card(rc):
    t, d, tr = rc.get("test", {}), rc["data"], rc["training"]
    def fmt(x):
        return f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"
    return f'''---
base_model: {MODEL_NAME}
datasets:
- {DATASET_NAME}
pipeline_tag: text-classification
tags:
- log-anomaly-detection
- hdfs
- {MODEL_KEY}
metrics:
- f1
- precision
- recall
---

# {MODEL_NAME.split('/')[-1]} fine-tuned for log anomaly detection

**Base model:** [{MODEL_NAME}](https://huggingface.co/{MODEL_NAME})
**Task:** binary classification of single HDFS log lines (0 = Normal, 1 = Anomaly)
**Dataset:** [{DATASET_NAME}](https://huggingface.co/datasets/{DATASET_NAME})

## Data
- Exact duplicates removed: {d["deduplicated"]} ({d["exact_duplicates_found"]} found)
- Split 80/10/10 (stratified, seed {SEED}) before any balancing
- Anomalies oversampled in the training split only
- Max sequence length: {d["max_length"]} tokens

## Training
- Full fine-tuning, {tr["max_steps"]} steps, batch {tr["batch_size"]}, learning rate {tr["learning_rate"]}, {tr["optimizer"]}
- Precision: {tr["precision"]}; hardware: {rc["gpu"]} ({rc["platform"]})
- Checkpoint: best validation anomaly-class F1 ({tr["best_checkpoint"]})

## Test results (held-out split)
| Metric | Value |
|---|---|
| Accuracy | {fmt(t.get("accuracy"))} |
| Precision (anomaly) | {fmt(t.get("precision_anomaly"))} |
| Recall (anomaly) | {fmt(t.get("recall_anomaly"))} |
| F1 (anomaly) | {fmt(t.get("f1_anomaly"))} |
| ROC-AUC | {fmt(t.get("roc_auc"))} |
| PR-AUC | {fmt(t.get("pr_auc"))} |

Run name: `{rc["run_name"]}`, trained {rc["date"]}.
'''

with open(f"{final_dir}/README.md", "w") as f:
    f.write(model_card(run_card))

if PUSH_TO_HUB:
    from huggingface_hub import ModelCard
    commit = trainer.model.push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: best val f1_anomaly")
    tokenizer.push_to_hub(HUB_REPO)
    ModelCard(model_card(run_card)).push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: model card")
    run_card["hub"] = {"repo": HUB_REPO, "commit": str(getattr(commit, "oid", commit))}
    print("pushed to https://huggingface.co/" + HUB_REPO)

with open(f"{OUTPUT_DIR}/run_card.json", "w") as f:
    json.dump(run_card, f, indent=2)
print(json.dumps(run_card, indent=2))

# ## What to copy into the thesis
# `run_card.json` holds everything Chapter 5 needs for this model: base checkpoint, platform and GPU,
# library versions, data counts before/after deduplication and oversampling, max token length,
# hyperparameters, precision, training time, the selected checkpoint, model size and inference speed.
# The `test` block, `test_predictions.csv`, the confusion matrix and the ROC/PR curves belong to the
# Evaluation chapter. Download the whole `results_*` folder before the session ends
# (the `final_model/` subfolder is large; skip it if the model was pushed to the Hub).
