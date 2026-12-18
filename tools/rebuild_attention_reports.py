"""
Recompute the stored attention reports after a change to explainer/attention_report.py.

The report is built from the full attention, which is not stored, so each stored pair is run
through the model again (same input as at upload). Only the attention_report field is updated;
the classification and the reduced attention for BertViz stay as they are.

Run from the project folder, with MongoDB running:
    python manage.py shell -c "exec(open('tools/rebuild_attention_reports.py').read())"
By default only the thesis example block is rebuilt. Set BLOCK = None to rebuild every stored pair
(slow: one model run per pair on the CPU; progress is printed every 20 pairs).
"""
from anomaly_detecter_model.anomaly_detection_roberta_model import AnomalyDetectionRobertaModel
from explainer.attention_report import build_attention_report
from visualization.models import ModelAttentions

BLOCK = "blk_5023638450367348379"     # only this block (the thesis example); set to None to rebuild all
SHOW = "blk_5023638450367348379"      # print the new reports of this block (the thesis example)

model = AnomalyDetectionRobertaModel()
pairs = ModelAttentions.objects(block_id=BLOCK) if BLOCK else ModelAttentions.objects()
total = pairs.count()
print(f"rebuilding {total} attention reports", flush=True)
done = 0
for pair in pairs:
    result = model.classify_pair(pair.log, pair.summary)
    if result["input_ids"] != list(pair.input_ids):
        print(f"skipped {pair.block_id} / {pair.log[:40]}: input differs from the stored one")
        continue
    tokens = model.tokenizer.convert_ids_to_tokens(result["input_ids"])
    segments = model.segments(result["input_ids"])
    pair.attention_report = build_attention_report(result["attentions"], tokens, segments)
    pair.save()
    done += 1
    if done % 20 == 0:
        print(f"... {done} of {total} done", flush=True)
    if pair.block_id == SHOW:
        print(f"\n=== {pair.log}\n{pair.attention_report}")
print(f"rebuilt {done} attention reports")
