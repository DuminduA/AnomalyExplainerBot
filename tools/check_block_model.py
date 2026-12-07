"""
Parity check for the block-context model in the app.

1. The app's preprocessing gives the same block summaries as the demo answer key.
2. The app's tokenisation gives the same input IDs as the call used in training (to_ds()).
3. The final model classifies the 7 demo blocks (never seen in training) like the answer key.
4. On 300 line samples from training blocks, the final model agrees with the cross-validation
   predictions in line_predictions.csv (same blocks, fold models). The final model was trained on
   these blocks, so it should agree closely, but not exactly.

Run from the project folder:  python tools/check_block_model.py [path/to/line_predictions.csv]
"""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "anomaly_detecter_model"))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from preprocessing import parse_upload

REPO, MAX_LENGTH = "Dumi2025/hdfs-line-anomaly-roberta-base-lr2e-5", 376
tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForSequenceClassification.from_pretrained(REPO).eval()
tau = float(model.config.anomaly_threshold)

def prob(line, ctx):
    enc = tok(line, ctx, truncation="only_second", max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        return F.softmax(model(**enc).logits.double(), -1)[0, 1].item()

# 1 + 2 + 3: demo data
lines = open("demo_data/hdfs_demo.log").read().splitlines()
parsed = parse_upload(lines)
key = {r["block_id"]: r for r in csv.DictReader(open("demo_data/hdfs_demo_answer_key.csv"))}
ok_sum = ok_ids = ok_lab = 0
print(f"threshold {tau}\n")
for b, blk in parsed.blocks.items():
    ok_sum += blk.summary == key[b]["block_summary"]
    msgs = list(dict.fromkeys(blk.messages))
    app_ids = tok(msgs[0], blk.summary, truncation="only_second", max_length=MAX_LENGTH)["input_ids"]
    train_ids = tok([msgs[0]], [blk.summary], truncation="only_second", max_length=MAX_LENGTH)["input_ids"][0]
    ok_ids += app_ids == train_ids
    probs = [prob(m, blk.summary) for m in msgs]
    pred = "Anomaly" if max(probs) >= tau else "Normal"
    ok_lab += pred == key[b]["label"]
    print(f"{key[b]['case'][:2]} {b:28s} expected {key[b]['label']:7s} got {pred:7s} "
          f"max p={max(probs):.4f} min p={min(probs):.4f} ({len(msgs)} messages)")
n = len(parsed.blocks)
print(f"\nsummaries identical {ok_sum}/{n}, input IDs identical {ok_ids}/{n}, block labels correct {ok_lab}/{n}")

# 4: agreement with cross-validation predictions
path = sys.argv[1] if len(sys.argv) > 1 else None
if path and os.path.exists(path):
    import random
    rows = list(csv.DictReader(open(path)))
    # rebuild the context of each block from its samples (each distinct message with its count)
    by_block = {}
    for r in rows:
        by_block.setdefault(r["block"], []).append(r)
    random.seed(0)
    anom = [b for b, rs in by_block.items() if rs[0]["label"] == "1"]
    norm = [b for b, rs in by_block.items() if rs[0]["label"] == "0"]
    chosen = random.sample(anom, 30) + random.sample(norm, 70)
    agree = total = 0; diffs = []
    for b in chosen:
        rs = by_block[b]
        ctx = " ; ".join(f"{r['count']}x {r['line']}" for r in sorted(rs, key=lambda r: r["line"]))
        for r in rs[:3]:
            p = prob(r["line"], ctx)
            agree += int(p >= tau) == int(float(r["prob_anomaly"]) >= tau); total += 1
            diffs.append(abs(p - float(r["prob_anomaly"])))
    diffs.sort()
    print(f"\nagreement with CV predictions on {total} samples: {agree/total:.1%}; "
          f"median |p_final - p_cv| = {diffs[len(diffs)//2]:.4f}")
