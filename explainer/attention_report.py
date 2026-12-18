"""
Attention report and reduced attention view for one (line, block summary) pair.

The report condenses the full attention of the model (12 layers x 12 heads x n x n) into a few
findings that are passed to the chatbot. It is computed during classification, while the full
matrices are still in memory. Only a reduced copy of the matrices is stored for the BertViz views.
"""
import re

import numpy as np

EPS = 1e-9


def is_word(name):
    """True for tokens worth reporting: at least two characters and a letter or digit (not '.', ':', '/')."""
    name = name.strip()
    return len(name) > 1 and re.search(r"[A-Za-z0-9]", name) is not None


def clean_token(tok):
    return tok.replace("Ġ", "").replace("Ċ", "\\n") or tok


def reduce_attention(attentions, segments, n_context):
    """
    Keep all line tokens and the n_context context tokens that receive the most attention from
    the line tokens, averaged over all layers and heads. Returns the kept positions (in order)
    and the attention cut to them [layers, heads, kept, kept] (not rescaled).
    """
    line_pos = [i for i, s in enumerate(segments) if s == "line"]
    ctx_pos = [i for i, s in enumerate(segments) if s == "context"]
    if line_pos and ctx_pos:
        received = attentions[:, :, line_pos, :].mean(axis=(0, 1, 2))   # attention each token receives from the line
        top_ctx = sorted(ctx_pos, key=lambda j: received[j], reverse=True)[:n_context]
    else:
        top_ctx = ctx_pos[:n_context]
    kept = sorted(line_pos + top_ctx)
    reduced = attentions[:, :, kept, :][:, :, :, kept]
    return kept, reduced


def build_attention_report(attentions, tokens, segments, top_k=5, theta=0.3):
    """
    attentions: array [layers, heads, n, n]; tokens and segments: one entry per position.
    Implements the four findings of the attention report (thesis Section 6.4).
    """
    L, H, n, _ = attentions.shape
    S = [i for i, s in enumerate(segments) if s != "special"]
    names = [clean_token(t) for t in tokens]

    # 1. attention received by each token, averaged over layers, heads and attending tokens
    received = attentions.mean(axis=(0, 1, 2))
    reportable = [j for j in S if is_word(names[j])]      # punctuation draws attention but carries no meaning
    top_tokens = sorted(reportable, key=lambda j: received[j], reverse=True)[:top_k]

    # 2. entropy of each head over the non-special tokens (low = focused head).
    # Each row is rescaled to add up to one over these tokens first. Without this, a head that puts
    # most of its attention on <s> or </s> keeps only small values for the other tokens and gets a
    # low entropy, so it looks focused although it is resting on a special token.
    sub = attentions[:, :, :, S]
    sub = sub / (sub.sum(axis=-1, keepdims=True) + EPS)
    entropy = -(sub * np.log(sub + EPS)).sum(axis=-1).mean(axis=-1)        # [L, H]
    heads = sorted(((l, h, entropy[l, h]) for l in range(L) for h in range(H)), key=lambda x: x[2])[:top_k]

    # 3. focus of each layer = mean inverse entropy of its heads
    focus = (1.0 / (entropy + EPS)).mean(axis=1)                            # [L]
    layers = sorted(range(L), key=lambda l: focus[l], reverse=True)[:top_k]

    # 4. heads that give a large share of their attention to a special token
    bias = []
    for name in dict.fromkeys(tokens[i] for i, s in enumerate(segments) if s == "special"):
        t = tokens.index(name)
        share = attentions[:, :, :, t].mean(axis=-1)                        # [L, H]
        over = [(l, h, share[l, h]) for l in range(L) for h in range(H) if share[l, h] > theta]
        if over:
            strongest = sorted(over, key=lambda x: x[2], reverse=True)[:3]
            bias.append(f"- {len(over)} of {L * H} heads give more than {theta:.0%} of their attention to "
                        f"'{name}'; strongest: " + ", ".join(f"layer {l} head {h} ({v:.2f})" for l, h, v in strongest))

    report = ["Top attended tokens:"]
    report += [f'- "{names[j]}" ({segments[j]}): {received[j]:.3f}' for j in top_tokens]
    report.append("\nMost focused heads (low entropy):")
    report += [f"- layer {l} head {h} (entropy: {e:.3f})" for l, h, e in heads]
    report.append("\nStandout layers (high focus):")
    report += [f"- layer {l} (focus score: {focus[l]:.3f})" for l in layers]
    if bias:
        report.append("\nSpecial token bias (do not rely on these heads):")
        report += bias
    return "\n".join(report)
