"""
BertViz views for ONE (line, block summary) pair at a time, built from the reduced attention
stored at classification (line tokens plus the context tokens the line attends to most).
Building views for many pairs in one page made the page very large and slow.
"""
import re

from bertviz import head_view, model_view

from visualization.models import ModelAttentions


def block_pairs(anomaly_finder_id, block_id):
    """All pairs of a block, highest probability first (order used for Previous / Next)."""
    pairs = ModelAttentions.objects.filter(anomaly_finder_id=anomaly_finder_id, block_id=block_id)
    return sorted(pairs, key=lambda r: (-r.prob, r.log))


def select_pair(anomaly_finder_id, pair_id=None, block_id=None):
    """The requested pair; otherwise the first pair of the block; otherwise the most likely anomaly."""
    pairs = ModelAttentions.objects.filter(anomaly_finder_id=anomaly_finder_id)
    if pair_id:
        try:
            found = pairs.filter(id=pair_id).first()
        except Exception:          # malformed id
            found = None
        if found:
            return found
    if block_id:
        in_block = block_pairs(anomaly_finder_id, block_id)
        if in_block:
            return in_block[0]
    ranked = sorted(pairs, key=lambda r: -r.prob)
    return ranked[0] if ranked else None


def neighbours(pair):
    """Previous and next pair of the same block, and the position of this pair."""
    pairs = block_pairs(pair.anomaly_finder_id, pair.block_id)
    ids = [str(p.id) for p in pairs]
    i = ids.index(str(pair.id))
    prev_id = ids[i - 1] if i > 0 else None
    next_id = ids[i + 1] if i < len(ids) - 1 else None
    return prev_id, next_id, i + 1, len(ids)


def standout_layers(pair):
    """Layers listed under 'Standout layers' in the attention report, most focused first."""
    section = pair.attention_report.split("Standout layers", 1)[-1].split("\n\n", 1)[0]
    return [int(n) for n in re.findall(r"layer (\d+)", section)]


def build_views(pair, all_layers=False):
    attentions = pair.get_attention_tensors()
    tokens = list(pair.tokens)
    b_start = next((i for i, s in enumerate(pair.segments) if s == "context"), None)
    layers = standout_layers(pair)
    first_layer = layers[0] if layers else 0
    head = head_view(attentions, tokens, sentence_b_start=b_start, layer=first_layer, html_action="return")
    model = model_view(attentions, tokens, sentence_b_start=b_start, display_mode="light", html_action="return",
                       include_layers=None if all_layers else (layers[:3] or [first_layer]))
    return head._repr_html_(), model._repr_html_(), layers[:3]


def token_counts(pair):
    """Number of line tokens and context tokens shown, and the context tokens of the full pair."""
    from anomaly_detecter_model.anomaly_detection_roberta_model import AnomalyDetectionRobertaModel
    full = AnomalyDetectionRobertaModel().segments(pair.input_ids)
    n_line = sum(s == "line" for s in pair.segments)
    n_ctx_shown = sum(s == "context" for s in pair.segments)
    return n_line, n_ctx_shown, sum(s == "context" for s in full)
