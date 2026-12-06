import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# LLM (QLoRA) line-level log anomaly detection with block context (HDFS_v1, version L7, 2026-11-13; see CHANGELOG.md)

Same task, data, folds, oversampling and metrics as `line_context_finetuning.ipynb` (encoders), so the results are
directly comparable. Only the model and the fine-tuning method differ:

* Models: **Llama 2 7B**, **Mistral 7B v0.3**, **Falcon 7B** with a classification head.
* **QLoRA** (settings from the earlier LLM notebooks): base model loaded in 4-bit NF4 with double quantisation,
  bf16 compute; LoRA r = 64, alpha = 128, dropout 0.05 on all linear layers (except `lm_head`); gradient
  checkpointing; pad token = EOS; learning rate 2e-4 with warm-up.
* Input: `("Log line: <line>", "Block context: <block summary>")`, only the context is truncated.

Evaluation: cross-validation split by block. `FOLDS` = `0` (default) runs fold 0 only, which has the same test
blocks as the encoders' fold 0; `FOLDS=all` runs all 5 folds. Inference time per line and GPU memory are recorded
for the cost comparison. `PUSH_TO_HUB=1` trains the final adapter on all blocks and pushes it.

Llama 2 and Mistral are gated: accept their licences on Hugging Face (as Dumi2025) first; `HF_TOKEN` is needed.
Script version: `MODEL_KEY=llama2 python train_llm_line_context.py`. **Never paste tokens into a cell.**
""")

code(r"""
!pip install -q transformers datasets accelerate scikit-learn sentencepiece protobuf wandb huggingface_hub matplotlib peft bitsandbytes
""")

md("## Configuration")
code(r"""
import os

MODEL_KEY = os.environ.get("MODEL_KEY", "llama2")   # llama2, llama3, mistral, falcon

MODELS = {
    "llama2":  {"checkpoint": "meta-llama/Llama-2-7b-hf"},
    "llama3":  {"checkpoint": "meta-llama/Meta-Llama-3-8B"},
    "mistral": {"checkpoint": "mistralai/Mistral-7B-v0.3"},
    "falcon":  {"checkpoint": "tiiuae/falcon-7b"},
}
MODEL_NAME    = MODELS[MODEL_KEY]["checkpoint"]
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", 2e-4))
PRECISION     = "bf16_if_supported"   # 4-bit weights, bf16 (else fp16) compute

# ---- QLoRA (same as the earlier LLM notebooks) ---------------------------------
LORA_R, LORA_ALPHA, LORA_DROPOUT = 64, 128, 0.05
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", 2))   # effective batch = BATCH_SIZE * GRAD_ACCUM = 16, as for the encoders
RUN_ISOLATED = os.environ.get("RUN_ISOLATED", "1") == "1"   # second test pass without context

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
FOLDS_TO_RUN = os.environ.get("FOLDS", "0")     # "0" = fold 0 only (default for LLMs), "all" = 5 folds
VAL_FRACTION = 0.10     # of each fold's training blocks, for checkpoint selection
KEEP_FOLD0_MODEL = os.environ.get("KEEP_FOLD0_MODEL", "1") == "1"   # keep fold 0's best model for explanations
KEEP_FOLD_CHECKPOINTS = os.environ.get("KEEP_FOLD_CHECKPOINTS", "0") == "1"   # 0 = delete each fold's checkpoints after the fold
OVERSAMPLE   = True     # anomalous blocks, training part only
OVERSAMPLE_RATIO = float(os.environ.get("OVERSAMPLE_RATIO", 1))   # normal:anomaly after oversampling (1 = balanced, 3 = 3:1)
MAX_LENGTH   = None     # None = choose from the block-length distribution (capped at 512)

# ---- Training (test always uses ALL lines of the test blocks) ---------------------------------------------------------------
BATCH_SIZE    = int(os.environ.get("BATCH_SIZE", 8))
EPOCHS        = float(os.environ.get("EPOCHS", 1))
TRAIN_LINES_PER_BLOCK = int(os.environ.get("TRAIN_LINES_PER_BLOCK", 1))   # distinct lines per block used for training
WARMUP_RATIO  = 0.06

# ---- Outputs ----------------------------------------------------------------
RUN_NAME    = f"{MODEL_KEY}-qlora-hdfs-linectx-{SEED}"
OUTPUT_DIR  = f"./results_{RUN_NAME}"
USE_WANDB   = os.environ.get("USE_WANDB", "1") == "1"
PUSH_TO_HUB = os.environ.get("PUSH_TO_HUB", "0") == "1"   # PUSH_TO_HUB=1: train a final model on all blocks and push it
HUB_REPO    = os.environ.get("HUB_REPO", f"Dumi2025/hdfs-line-anomaly-{MODEL_NAME.split('/')[-1]}-qlora")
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
# Hugging Face login is always needed here (Llama 2 and Mistral are gated models)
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
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token     # as in the earlier LLM notebooks
tokenizer.padding_side = "right"

def first_txt(lines_):
    return ["Log line: " + x for x in lines_]
def second_txt(ctx):
    return ["Block context: " + x for x in ctx]
smp = lines.sample(min(3000, len(lines)), random_state=SEED)
lengths = [len(x) for x in tokenizer(first_txt(smp.line), second_txt(smp.context), truncation=False)["input_ids"]]
if MAX_LENGTH is None:
    MAX_LENGTH = min(512, max(64, int(np.ceil(np.percentile(lengths, 99) * 1.1 / 8) * 8)))
run_card["data"]["token_length"] = {"p50": int(np.percentile(lengths, 50)), "p99": int(np.percentile(lengths, 99)),
                                    "max_seen": int(max(lengths)), "max_length_used": MAX_LENGTH,
                                    "share_truncated": round(float(np.mean(np.array(lengths) > MAX_LENGTH)), 4)}
print(run_card["data"]["token_length"])

def to_ds(d, with_context=True):
    ctx = d.context.tolist() if with_context else ["(no other lines available)"] * len(d)
    enc = tokenizer(first_txt(d.line), second_txt(ctx), truncation="only_second", max_length=MAX_LENGTH)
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
    target = max(len(minority), int(len(majority) / OVERSAMPLE_RATIO))   # minority size after oversampling
    multiplier, remainder = divmod(target, len(minority))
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
    total_steps = int(np.ceil(n_train / (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS)
    return max(1, int(WARMUP_RATIO * total_steps))

def load_qlora_model():
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    compute = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute)
    m = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label={0: "Normal", 1: "Anomaly"}, label2id={"Normal": 0, "Anomaly": 1},
        quantization_config=bnb, dtype=compute, device_map={"": 0})
    m.config.pad_token_id = tokenizer.pad_token_id
    m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      bias="none", target_modules="all-linear")   # all linear layers except the output head
    m = get_peft_model(m, lora)
    m.print_trainable_parameters()
    return m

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
precision_name = "4-bit NF4 weights, " + ("bf16" if (has_gpu and torch.cuda.is_bf16_supported()) else "fp16") + " compute"
use_bf16 = has_gpu and torch.cuda.is_bf16_supported(); use_fp16 = has_gpu and not use_bf16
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
    model = load_qlora_model()
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/fold{k}", run_name=f"{RUN_NAME}-fold{k}",
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=16, gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE, optim="paged_adamw_8bit", num_train_epochs=EPOCHS,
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

    if has_gpu:
        torch.cuda.synchronize()
    t1 = time.time()
    probs = predict(trainer, test_df)                         # line + block context
    if has_gpu:
        torch.cuda.synchronize()
    ms_per_line = 1000 * (time.time() - t1) / len(test_df)
    probs_alone = predict(trainer, test_df, with_context=False) if RUN_ISOLATED else np.full(len(test_df), np.nan)
    y, w = test_df.label.values, test_df["count"].values
    res = {"fold": k, "test_blocks": len(te_blocks), "test_anomalous_blocks": int(te_blocks.label.sum()),
           "test_log_lines": int(w.sum()), "train_minutes": round(minutes, 1), "inference_ms_per_sample": round(ms_per_line, 2),
           "gpu_peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if has_gpu else None,
           "best_checkpoint": trainer.state.best_model_checkpoint, "threshold": round(float(thr), 4),
           **scores(y, probs, (probs >= thr).astype(int), w),
           "isolated_line": ({m: round(float(v), 4) for m, v in
                             scores(y, probs_alone, (probs_alone >= thr).astype(int), w).items()} if RUN_ISOLATED else None)}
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
    import gc; gc.collect()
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

run_card["training"] = {"method": f"QLoRA (4-bit NF4, LoRA r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}, all linear layers)",
                        "gradient_accumulation": GRAD_ACCUM, "oversample_ratio_normal_to_anomaly": OVERSAMPLE_RATIO, "trainable_parameters": None,
                        "input": "log line + block context (sentence pair)",
                        "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
                        "train_lines_per_block": TRAIN_LINES_PER_BLOCK, "warmup_ratio": WARMUP_RATIO,
                        "optimizer": "paged_adamw_8bit", "precision": precision_name,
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
run_card["test_pooled_isolated_line"] = ({**scores(y, preds_df.prob_isolated.values, pa, w),
                                          "confusion_matrix_lines": cm_weighted(y, pa, w)} if RUN_ISOLATED else None)
run_card["cost"] = {"train_minutes_per_fold": round(float(fr.train_minutes.mean()), 1),
                    "inference_ms_per_sample": round(float(fr.inference_ms_per_sample.mean()), 2),
                    "gpu_peak_memory_gb": float(fr.gpu_peak_memory_gb.max()) if has_gpu else None}
# block view: a block counts as detected if any of its lines is flagged
bv = preds_df.groupby("block").agg(label=("label", "max"), pred=("pred", "max"), prob=("prob_anomaly", "max"))
run_card["test_pooled_per_block"] = {**scores(bv.label.values, bv.prob.values, bv.pred.values),
                                     "confusion_matrix": confusion_matrix(bv.label, bv.pred, labels=[0, 1]).tolist()}

print(fr[["fold", "threshold", "f1_anomaly", "precision_anomaly", "recall_anomaly", "train_minutes"]].to_string(index=False))
for name in ["test_pooled_per_log_line", "test_pooled_per_log_line_at_0.5", "test_pooled_per_block", "test_pooled_isolated_line"]:
    if run_card[name] is None:
        continue
    print(f"\n{name}:"); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in run_card[name].items()}, indent=2))
print("\ncost:", run_card["cost"])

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
`results_<model>-qlora-hdfs-linectx-42/` contains `run_card.json` (settings, per-fold results, pooled results per log
line, per block and for isolated lines, with a block-bootstrap 95 % CI), `line_predictions.csv` (every test
message with its block, count, label, prediction with and without context) and `confusion_lines.png`.
Fold checkpoints are in `fold*/` and can be deleted afterwards.
""")


md(r"""
## 7. Final adapter on all blocks (optional, `PUSH_TO_HUB=1`)
The fold models only measure accuracy. The model for the application is trained once more on all blocks
(10 % held out for epoch and threshold selection). Its expected accuracy is the cross-validation result above.
""")
code(r"""
if PUSH_TO_HUB:
    tr_b, va_b = train_test_split(blk, test_size=VAL_FRACTION, stratify=blk.label, random_state=SEED)
    train_df, val_df = train_rows(set(tr_b.block)), train_rows(set(va_b.block))
    train_bal = oversample_minority(train_df) if OVERSAMPLE else train_df
    set_seed(SEED)
    model = load_qlora_model()
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/final", run_name=f"{RUN_NAME}-final",
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=16, gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE, optim="paged_adamw_8bit", num_train_epochs=EPOCHS,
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
    anomaly_cfg = {"anomaly_threshold": float(final_thr), "base_model": MODEL_NAME,
                   "input_format": "pair: ('Log line: ' + masked line, 'Block context: ' + block summary 'Nx message ; ...')",
                   "quantization": "4-bit NF4, double quant", "lora": {"r": LORA_R, "alpha": LORA_ALPHA}}
    run_card["final_model_threshold"] = float(final_thr)
    final_dir = f"{OUTPUT_DIR}/final_model"
    trainer.save_model(final_dir); tokenizer.save_pretrained(final_dir)   # LoRA adapter + classification head
    with open(f"{final_dir}/anomaly_config.json", "w") as f:
        json.dump(anomaly_cfg, f, indent=2)

    pl = run_card["test_pooled_per_log_line"]
    iso = run_card["test_pooled_isolated_line"] or {}
    n_eval = "all 5 folds" if FOLDS_TO_RUN == "all" else f"fold(s) {FOLDS_TO_RUN} of {N_FOLDS}"
    card = "\n".join([
        "---", f"base_model: {MODEL_NAME}", "pipeline_tag: text-classification",
        "tags:", "- log-anomaly-detection", "- hdfs", f"- {MODEL_KEY}", "---", "",
        f"# {MODEL_NAME.split('/')[-1]} (QLoRA adapter) for line-level HDFS log anomaly detection with block context", "",
        f"LoRA adapter + classification head for `{MODEL_NAME}` loaded in 4-bit NF4. Load with "
        "`peft.AutoPeftModelForSequenceClassification.from_pretrained(repo, quantization_config=...)`; "
        "the decision threshold and input format are in `anomaly_config.json`.", "",
        "**Input:** a sentence pair `(log line, block summary)`. Block IDs, IPs and long numbers are replaced by "
        "`BLK`, `IP`, `N`; the block summary lists each message of the block once with its count (`3x message ; ...`).  ",
        "**Labels:** 0 = Normal, 1 = Anomaly (official HDFS_v1 block label, inherited by each line).  ",
        f"**Data:** [LogHub HDFS_v1](https://doi.org/10.5281/zenodo.8196385), {run_card['data']['blocks']} sampled blocks.", "",
        f"## Expected accuracy (cross-validation by block, {n_eval}, per log line)",
        "| Metric | With block context | Isolated line |", "|---|---|---|",
        *[f"| {m} | {pl[m]:.4f} | {iso.get(m, float('nan')):.4f} |" for m in ["f1_anomaly", "precision_anomaly", "recall_anomaly", "roc_auc"] if m in pl],
        f"| F1 95 % CI (block bootstrap) | {pl['f1_anomaly_ci95_block_bootstrap']} | |",
        f"| Decision threshold | {final_thr:.4f} (`anomaly_threshold` in anomaly_config.json) | |", "",
        f"QLoRA (r={LORA_R}, alpha={LORA_ALPHA}), {EPOCHS} epoch(s), effective batch {BATCH_SIZE * GRAD_ACCUM}, "
        f"lr {LEARNING_RATE}, {precision_name}, "
        f"{run_card['gpu']} ({run_card['platform']}), run `{RUN_NAME}`, {run_card['date']}.", ""])
    with open(f"{final_dir}/README.md", "w") as f:
        f.write(card)
    from huggingface_hub import ModelCard
    commit = trainer.model.push_to_hub(HUB_REPO, commit_message=f"{RUN_NAME}: final model")
    tokenizer.push_to_hub(HUB_REPO)
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=f"{final_dir}/anomaly_config.json", path_in_repo="anomaly_config.json",
                        repo_id=HUB_REPO, commit_message=f"{RUN_NAME}: threshold and input format")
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
json.dump(nb, open("llm_line_context_finetuning.ipynb", "w"), indent=1)
py = ['"""LLM (QLoRA) line-level log anomaly detection with block context on HDFS_v1 (script version of llm_line_context_finetuning.ipynb).',
      'Install once: pip install transformers datasets accelerate scikit-learn sentencepiece protobuf wandb huggingface_hub matplotlib peft bitsandbytes',
      'Run:          MODEL_KEY=llama2 python train_llm_line_context.py      (FOLDS=all for 5 folds)',
      '"""', 'import matplotlib', 'matplotlib.use("Agg")', '']
for c in cells:
    if c["cell_type"] == "code":
        ls = [l for l in c["source"].split("\n") if not l.lstrip().startswith("!")]
        if any(l.strip() for l in ls):
            py.append("\n".join(ls)); py.append("")
    else:
        py.append("\n".join("# " + l for l in c["source"].split("\n"))); py.append("")
open("train_llm_line_context.py", "w").write("\n".join(py))
print("cells:", len(cells))
