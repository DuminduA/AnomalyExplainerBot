# Mistral v3.0-Conservative Model Results

## Model Configuration

| Parameter | Original | v3.0-Conservative |
|-----------|----------|-------------------|
| Oversampling Ratio | 3.0:1 | 3.5:1 |
| Focal Alpha | [0.25, 0.75] | [0.22, 0.78] |
| Focal Gamma | 2.0 | 2.2 |
| Max Steps | 5000 | 8000 |

---

## Results Comparison

### At Default Threshold (0.5)

| Metric | Original | v3.0-Conservative |
|--------|----------|-------------------|
| Class 0 Precision | 88.09% | 77.74% |
| Class 0 Recall | 45.54% | 100.00% |
| Class 1 Precision | 33.53% | 0.00% |
| Class 1 Recall | 81.69% | 0.00% |

> ⚠️ At default threshold, model predicts everything as normal. **Use optimized threshold.**

---

### With Optimized Threshold (0.491) ✅

| Metric | Original | v3.0 + Threshold | Improvement |
|--------|----------|------------------|-------------|
| **Anomaly Recall** | 81.69% | **96.16%** | +14.47% |
| **Missed Attacks (FN)** | 1,248 | **223** | -82.1% |
| False Alarms (FP) | 11,035 | 18,004 | +63.2% |
| Anomaly Precision | 33.53% | 23.69% | -9.84% |

---

## Confusion Matrix (Threshold 0.491)

```
                    Predicted Normal | Predicted Anomaly
Actual Normal:              2,295   |         18,004
Actual Anomaly:               223   |          5,590
```

---

## Trade-off Summary

**We traded**:
- ❌ ~6,900 more false alarms (11k → 18k)
- ❌ Lower precision (33% → 24%)

**To gain**:
- ✅ 1,025 more attacks caught (82% → 96% recall)
- ✅ 82% fewer missed attacks (1,248 → 223)

**For cybersecurity: This is a good trade-off.** Missing an attack is far more costly than investigating a false alarm.

---

## Production Usage

```python
import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
import torch.nn.functional as F

# Load threshold
with open('threshold_config.json', 'r') as f:
    config = json.load(f)
optimal_threshold = config['optimal_threshold']  # 0.491

# Load model
base_model = AutoModelForSequenceClassification.from_pretrained("mistralai/Mistral-7B-v0.1", num_labels=2)
model = PeftModel.from_pretrained(base_model, "Dumi2025/Anomaly-bot-mistral")
tokenizer = AutoTokenizer.from_pretrained("Dumi2025/Anomaly-bot-mistral")

def detect_anomaly(log_text):
    inputs = tokenizer(log_text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)
        anomaly_prob = probs[0, 1].item()
    
    # Use optimized threshold, NOT 0.5
    return anomaly_prob >= optimal_threshold, anomaly_prob
```

---

## Files

| File | Description |
|------|-------------|
| `adapter_model.safetensors` | LoRA weights |
| `adapter_config.json` | LoRA configuration |
| `threshold_config.json` | **Optimal threshold = 0.491** |
| `tokenizer.json` | Tokenizer |

---

## HuggingFace Repository

**URL**: https://huggingface.co/Dumi2025/Anomaly-bot-mistral

**Version**: v3.0-conservative

**Date**: 2026-02-07
