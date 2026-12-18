from datetime import datetime

import torch
import numpy as np
from mongoengine import Document, ListField, StringField, IntField, DateTimeField, DynamicField, FloatField, BinaryField


class AnomalyFinderId(Document):
    uid = StringField(unique=True)
    created_at = DateTimeField(default=datetime.now())
    session_id = StringField()
    user = StringField()


class CaptumAttentionData(Document):
    """Cached Captum (Layer Integrated Gradients) result for one log line of an analysis."""
    anomaly_finder_id = StringField()
    block_id = StringField()
    log = StringField()
    tokens = ListField(StringField())
    raw_tokens = ListField(StringField())   # tokenizer tokens with the word-start marker, for merging into words
    segments = ListField(StringField())     # 'special' / 'line' / 'context' per token
    target = StringField(default="probability")   # what was attributed: 'logit_diff' (current) or 'probability' (old)
    n_steps = IntField(default=50)          # Integrated Gradients steps; results with other step counts are not reused
    output_diff = FloatField()              # F(input) - F(baseline), the total the attributions should add up to
    line_share = FloatField()               # share of the absolute attribution that falls on the line
    attributions = ListField(FloatField())  # normalised attribution per token
    delta = FloatField()                    # convergence delta of the integration
    pred_class = IntField()
    pred_prob = FloatField()
    created_at = DateTimeField(default=datetime.now)


class ModelAttentions(Document):
    """
    Classification of one distinct (block, masked message) pair of an upload, with what the
    explanations need. Attention is stored reduced to the line tokens and the context tokens
    the line attends to most, as float16, because the full matrices of a pair do not fit in
    one MongoDB document.
    """
    anomaly_finder_id = StringField()
    block_id = StringField()
    block_number = IntField()                # 1, 2, ... in upload order; used instead of the block ID towards OpenAI
    log = StringField()                      # masked log message (the line part of the pair)
    summary = StringField()                  # block summary (the context part of the pair)
    line_indices = ListField(IntField())     # positions in the upload that carry this message in this block
    prob = FloatField()
    pred = IntField()
    threshold = FloatField()
    input_ids = ListField(IntField())        # full pair, for recomputing attributions
    tokens = ListField(StringField())        # kept tokens (reduced view)
    segments = ListField(StringField())      # 'special' / 'line' / 'context' per kept token
    attn_shape = ListField(IntField())       # [layers, heads, kept, kept]
    attn_f16 = BinaryField()
    attention_report = StringField()         # computed from the full attention at classification
    created_at = DateTimeField(default=datetime.now)

    def get_attention_tensors(self):
        """Tuple of [1, heads, kept, kept] tensors, one per layer, as BertViz expects."""
        arr = np.frombuffer(self.attn_f16, dtype=np.float16).reshape(self.attn_shape).astype(np.float32)
        return tuple(torch.from_numpy(arr[l]).unsqueeze(0) for l in range(arr.shape[0]))
