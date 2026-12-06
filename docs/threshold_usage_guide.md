# Using Optimized Threshold in Production

## What is the Threshold Config?

After training, the script now generates `threshold_config.json` which contains the optimal decision threshold for anomaly detection.

**Default behavior**: Model uses 0.5 threshold (if probability > 0.5 → classify as anomaly)  
**Optimized behavior**: Use lower threshold (e.g., 0.3) to catch 95%+ of anomalies

---

## How to Use in Production

### Loading the Threshold

```python
import json

# Load the saved threshold configuration
with open('mistral_results/threshold_config.json', 'r') as f:
    threshold_config = json.load(f)

optimal_threshold = threshold_config['optimal_threshold']
print(f"Using threshold: {optimal_threshold:.4f}")
print(f"Expected recall: {threshold_config['recall_at_optimal']:.1%}")
```

### Applying in Classification

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import torch.nn.functional as F

# Load model
model = AutoModelForSequenceClassification.from_pretrained("Dumi2025/Anomaly-bot-mistral")
tokenizer = AutoTokenizer.from_pretrained("Dumi2025/Anomaly-bot-mistral")

# Load optimal threshold
with open('threshold_config.json', 'r') as f:
    optimal_threshold = json.load(f)['optimal_threshold']

def classify_log(log_text, threshold=optimal_threshold):
    """
    Classify a log entry as normal (0) or anomaly (1).
    
    Args:
        log_text: The log message to classify
        threshold: Decision threshold (lower = more sensitive to anomalies)
    
    Returns:
        prediction: 0 (normal) or 1 (anomaly)
        confidence: Probability that it's an anomaly
    """
    inputs = tokenizer(log_text, return_tensors="pt", truncation=True, padding=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
        anomaly_prob = probs[0, 1].item()  # Probability of Class 1 (anomaly)
    
    # Use optimized threshold instead of 0.5
    prediction = 1 if anomaly_prob >= threshold else 0
    
    return prediction, anomaly_prob

# Example usage
log = "Failed login attempt from 192.168.1.100 - invalid credentials"
prediction, confidence = classify_log(log)

if prediction == 1:
    print(f"⚠️  ANOMALY DETECTED (confidence: {confidence:.2%})")
else:
    print(f"✓ Normal log (anomaly probability: {confidence:.2%})")
```

---

## Threshold Trade-offs

### Conservative (threshold = 0.5, default)
- ✓ Fewer false alarms
- ❌ Miss ~18% of attacks
- **Use case**: Low-stakes applications

### Balanced (threshold = 0.3-0.4)
- ✓ Catch ~90-95% of attacks
- ⚠️ Moderate false alarms (acceptable)
- **Use case**: General security monitoring

### Aggressive (threshold = 0.2-0.25)
- ✓ Catch 95-99% of attacks
- ❌ Many false alarms (need automation)
- **Use case**: Critical infrastructure, high-security environments

---

## Adjusting the Threshold

You can manually adjust the threshold based on your tolerance:

```python
# For maximum security (catch almost all attacks)
classify_log(log, threshold=0.20)  # 98%+ recall, many false alarms

# For balanced approach
classify_log(log, threshold=0.35)  # 92-95% recall, moderate false alarms

# For minimal false alarms
classify_log(log, threshold=0.50)  # 80-85% recall, fewer false alarms
```

---

## Monitoring in Production

Track these metrics to tune your threshold:

```python
def evaluate_production_logs(logs, labels, threshold):
    """Evaluate performance on production data."""
    predictions = [classify_log(log, threshold)[0] for log in logs]
    
    tp = sum((p == 1 and l == 1) for p, l in zip(predictions, labels))  # True Positives
    fp = sum((p == 1 and l == 0) for p, l in zip(predictions, labels))  # False Positives
    fn = sum((p == 0 and l == 1) for p, l in zip(predictions, labels))  # False Negatives
    tn = sum((p == 0 and l == 0) for p, l in zip(predictions, labels))  # True Negatives
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    print(f"Recall (attacks caught): {recall:.1%}")
    print(f"Precision (alarm accuracy): {precision:.1%}")
    print(f"False Negatives (missed attacks): {fn}")
    print(f"False Positives (false alarms): {fp}")
    
    return recall, precision, fn, fp
```

**Recommended**: Start with the saved `optimal_threshold`, monitor for 1-2 weeks, then adjust based on real-world performance.
