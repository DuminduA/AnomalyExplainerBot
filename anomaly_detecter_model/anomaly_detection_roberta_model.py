import os
import logging

import torch
import torch.nn.functional as F
from django.conf import settings
from transformers import AutoTokenizer, RobertaForSequenceClassification

# Disable GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

logger = logging.getLogger(__name__)


class AnomalyDetectionRobertaModel:
    """
    RoBERTa classifier for (masked log line, block summary) pairs.
    The decision threshold is read from the model's config.json (anomaly_threshold).
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AnomalyDetectionRobertaModel, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.repository_id = settings.ANOMALY_MODEL_REPO
        self.max_length = settings.ANOMALY_MODEL_MAX_LENGTH
        token = settings.HUGGING_FACE_WRITE_API_KEY
        self.hf_token = token if token and token != 'test' else None
        self.model = self._load_model()
        self.tokenizer = self._load_tokenizer()
        self.threshold = float(getattr(self.model.config, "anomaly_threshold", 0.5))
        self._initialized = True

    def _load_model(self):
        model = RobertaForSequenceClassification.from_pretrained(self.repository_id, token=self.hf_token)
        model.to("cpu")
        model.eval()
        return model

    def _load_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.repository_id, token=self.hf_token)

    def encode(self, line, summary):
        """Same call as to_ds() in the training script: pair input, only the summary is truncated."""
        return self.tokenizer(line, summary, truncation="only_second", max_length=self.max_length,
                              return_tensors="pt")

    def segments(self, input_ids):
        """Label every position as 'special', 'line' or 'context' (<s> line </s></s> summary </s>)."""
        sep = self.tokenizer.sep_token_id
        seps = [i for i, t in enumerate(input_ids) if t == sep]
        labels = []
        for i, t in enumerate(input_ids):
            if t in self.tokenizer.all_special_ids:
                labels.append("special")
            elif seps and i < seps[0]:
                labels.append("line")
            else:
                labels.append("context")
        return labels

    def classify_pair(self, line, summary, with_attention=True):
        """Return the probability of Anomaly, the prediction, and (optionally) the attentions."""
        inputs = self.encode(line, summary)
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=with_attention)
        prob = F.softmax(outputs.logits.double(), dim=-1)[0, 1].item()
        result = {
            "prob": prob,
            "pred": int(prob >= self.threshold),
            "input_ids": inputs["input_ids"][0].tolist(),
        }
        if with_attention:
            # [layers, heads, seq, seq]
            result["attentions"] = torch.stack([a[0] for a in outputs.attentions]).numpy()
        return result
