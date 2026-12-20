"""
Token attributions with Layer Integrated Gradients for (masked line, block summary) pairs.

Attributions are computed on demand, the first time a pair is shown or asked about, and cached
in CaptumAttentionData, so each pair of an upload is attributed at most once.
"""
import html as html_lib
import os

import torch
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients
from django.utils.safestring import mark_safe

from anomaly_detecter_model.anomaly_detection_roberta_model import AnomalyDetectionRobertaModel
from explainer.attention_report import clean_token, is_word
from explainer.warmup import once_per_key, warm
from visualization.models import CaptumAttentionData, ModelAttentions

N_STEPS = 200   # Captum default is 50; with 50 the convergence delta was 7-24 % of the score difference
INTERNAL_BATCH_SIZE = 2     # limits memory: the backward pass of ~400-token inputs is large on a CPU

# leave CPU capacity for the web server and the database
torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) - 1)))

model_class = AnomalyDetectionRobertaModel()
model = model_class.model
tokenizer = model_class.tokenizer


TARGET = "logit_diff"


def forward_func(input_ids, attention_mask=None):
    """Logit of Anomaly minus logit of Normal. Unlike the probability it does not saturate at p = 1,
    so Integrated Gradients does not flatten out along the path."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return logits[:, 1] - logits[:, 0]


def baseline_for(input_ids):
    """Same pair with every non-special token replaced by <pad>: keeps length and structure, removes content."""
    special = set(tokenizer.all_special_ids)
    return torch.tensor([[t if t in special else tokenizer.pad_token_id for t in input_ids[0].tolist()]])


def compute_attribution(pair):
    """pair: a ModelAttentions record (one distinct block/message of an upload)."""
    inputs = model_class.encode(pair.log, pair.summary)
    input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
    ids = input_ids[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)
    segments = model_class.segments(ids)

    lig = LayerIntegratedGradients(forward_func, model.roberta.embeddings)
    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline_for(input_ids),
        additional_forward_args=(attention_mask,),
        return_convergence_delta=True,
        n_steps=N_STEPS,
        internal_batch_size=INTERNAL_BATCH_SIZE,
    )
    per_token = attributions.sum(dim=-1).squeeze(0)
    delta_val = float(delta.item() if isinstance(delta, torch.Tensor) else delta)
    output_diff = float(per_token.sum().item()) - delta_val      # F(x) - F(x') of the forward function
    per_token = per_token / torch.norm(per_token)
    values = per_token.detach().tolist()

    line_abs = sum(abs(v) for v, s in zip(values, segments) if s == "line")
    all_abs = sum(abs(v) for v, s in zip(values, segments) if s != "special")
    line_share = line_abs / all_abs if all_abs else 0.0

    record = CaptumAttentionData(
        anomaly_finder_id=pair.anomaly_finder_id,
        block_id=pair.block_id,
        log=pair.log,
        tokens=[clean_token(t) for t in tokens],
        raw_tokens=tokens,
        segments=segments,
        target=TARGET,
        n_steps=N_STEPS,
        output_diff=output_diff,
        attributions=values,
        line_share=line_share,
        delta=delta_val,
        pred_class=pair.pred,
        pred_prob=pair.prob,
    )
    record.save()
    return record


def cached_attribution(pair):
    return CaptumAttentionData.objects.filter(
        anomaly_finder_id=pair.anomaly_finder_id, block_id=pair.block_id, log=pair.log, target=TARGET, n_steps=N_STEPS).first()


def attribution_key(pair):
    return (pair.anomaly_finder_id, pair.block_id, pair.log)


def get_attribution(pair):
    """Cached attributions, or computed now. If a warm-up of the same pair is running, wait for it."""
    return once_per_key(attribution_key(pair), lambda: cached_attribution(pair), lambda: compute_attribution(pair))


def warm_attribution(session_key, pair):
    """Start computing the attributions of pair in the background (see explainer/warmup.py)."""
    return warm(session_key, attribution_key(pair), lambda: cached_attribution(pair), lambda: compute_attribution(pair))


def words(attribution):
    """Merge sub-word tokens into words: [(word, attribution, segment)], special tokens left out.
    A RoBERTa token that starts with the word-start marker (or follows a special token) starts a new word."""
    out = []
    prev_special = True
    for raw, value, seg in zip(attribution.raw_tokens, attribution.attributions, attribution.segments):
        if seg == "special":
            prev_special = True
            continue
        text = raw.replace("Ġ", " ").replace("Ċ", " ")
        if prev_special or raw.startswith("Ġ") or not out or out[-1][2] != seg:
            out.append([text.strip(), value, seg])
        else:
            out[-1][0] += text
            out[-1][1] += value
        prev_special = False
    return [(w, v, s) for w, v, s in out if w]


def top_tokens(attribution, k=5):
    """The k words that push most towards Anomaly and the k that push most towards Normal."""
    items = [x for x in words(attribution) if is_word(x[0])]
    pos = [x for x in sorted(items, key=lambda x: x[1], reverse=True) if x[1] > 0][:k]
    neg = [x for x in sorted(items, key=lambda x: x[1]) if x[1] < 0][:k]
    return pos, neg


def _render_words(items, scale):
    spans = []
    for word, value, _ in items:
        alpha = min(1.0, abs(value) / scale) * 0.75 if scale else 0
        colour = f"rgba(46, 160, 67, {alpha:.2f})" if value > 0 else f"rgba(215, 58, 73, {alpha:.2f})"
        spans.append(f'<span class="w" style="background:{colour}" title="{value:+.3f}">{html_lib.escape(word)}</span>')
    return " ".join(spans)


def render_attribution(attribution):
    """Line and block context as two rows of words, coloured by their attribution."""
    items = words(attribution)
    scale = max((abs(v) for _, v, _ in items), default=0)
    line = [x for x in items if x[2] == "line"]
    context = [x for x in items if x[2] == "context"]
    return mark_safe(
        '<div class="attr-legend"><span class="sw pos"></span> towards Anomaly '
        '<span class="sw neg"></span> towards Normal &middot; stronger colour = larger effect &middot; '
        'hover a word for its value</div>'
        f'<div class="attr-row"><div class="attr-label">Log line</div><div class="attr-text">{_render_words(line, scale)}</div></div>'
        f'<div class="attr-row"><div class="attr-label">Block context</div><div class="attr-text">{_render_words(context, scale)}</div></div>'
    )


def visualize_pair_attribution(pair):
    """Attribution of ONE pair (computed once, then cached) and its HTML."""
    attribution = get_attribution(pair)
    return attribution, render_attribution(attribution)
