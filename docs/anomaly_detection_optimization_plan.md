# Anomaly Detection Optimization Plan

## Current Results Analysis

### Confusion Matrix Breakdown
```
                  Predicted Normal | Predicted Anomaly
Actual Normal:         9,229       |     11,035        <- 11k false alarms
Actual Anomaly:        1,248       |      5,567        <- 1,248 MISSED threats!
```

### Critical Metrics
- **Class 1 (Anomaly) Recall**: 81.69% ✗ **Missing 18% of attacks!**
- **Class 1 Precision**: 33.53% ✗ 66% of alarms are false positives
- **False Negatives**: 1,248 / 6,815 = 18.31% ⚠️ **UNACCEPTABLE for security**
- **False Positives**: 11,035 / 20,264 = 54.45% (high but manageable)

---

## Problem: Cybersecurity Requires High Recall

> [!CAUTION]
> In cybersecurity, **missing one real attack (false negative) is worse than 100 false alarms (false positives)**. Your current 18% false negative rate means nearly 1 in 5 attacks go undetected.

**Trade-off**: You need to sacrifice precision (accept more false alarms) to achieve >95% recall (catch nearly all attacks).

---

## Recommended Optimizations (Priority Order)

### 🎯 Strategy 1: Adjust Decision Threshold (Quickest Win)

**Current**: Model uses 0.5 threshold (if probability > 0.5 → anomaly)  
**Optimize**: Lower to 0.3 or 0.2 to catch more anomalies

#### Implementation

Add threshold tuning after training:

```python
def find_optimal_threshold(trainer, eval_dataset, target_recall=0.95):
    """Find threshold that achieves target recall for anomaly class."""
    import numpy as np
    from sklearn.metrics import precision_recall_curve
    
    # Get predictions
    predictions = trainer.predict(eval_dataset)
    logits = predictions.predictions
    labels = predictions.label_ids
    
    # Get probabilities for anomaly class (Class 1)
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    
    # Calculate precision-recall curve
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    
    # Find threshold that achieves target recall
    idx = np.argmax(recalls >= target_recall)
    optimal_threshold = thresholds[idx]
    optimal_precision = precisions[idx]
    optimal_recall = recalls[idx]
    
    logger = logging.getLogger()
    logger.info(f"\n{'='*60}")
    logger.info(f"THRESHOLD OPTIMIZATION")
    logger.info(f"{'='*60}")
    logger.info(f"Target Recall: {target_recall:.2%}")
    logger.info(f"Optimal Threshold: {optimal_threshold:.4f}")
    logger.info(f"Achieved Recall: {optimal_recall:.2%}")
    logger.info(f"Precision at this threshold: {optimal_precision:.2%}")
    logger.info(f"{'='*60}\n")
    
    return optimal_threshold, optimal_precision, optimal_recall
```

**Expected Impact**: 
- Recall: 81.69% → **95-98%** ✓
- Precision: 33.53% → **20-25%** (more false alarms, but acceptable)
- False Negatives: 1,248 → **~150-350** ✓

---

### 🔥 Strategy 2: Increase Focal Loss Weight for Anomalies

**Current**: `focal_alpha = [0.25, 0.75]` (3:1 ratio favoring anomalies)  
**Optimize**: `focal_alpha = [0.15, 0.85]` or `[0.10, 0.90]` (9:1 ratio)

#### [MODIFY] [training_mistral.py](file:///Users/duminduakalanka/PycharmProjects/AnomalyExplainerBot/training_mistral.py)

Change lines ~450-451:
```python
# Give much more weight to anomaly class
focal_alpha = [0.10, 0.90]  # 90% weight to anomalies
focal_gamma = 3.0  # Increased from 2.0 for harder focus
```

**Expected Impact**: Model will prioritize learning anomaly patterns more aggressively.

---

### 📊 Strategy 3: More Aggressive Oversampling

**Current**: `target_ratio=3.0` (3:1 majority:minority)  
**Optimize**: `target_ratio=1.5` or `target_ratio=1.0` (balanced or near-balanced)

#### [MODIFY] [training_mistral.py](file:///Users/duminduakalanka/PycharmProjects/AnomalyExplainerBot/training_mistral.py)

Change line ~316:
```python
# More aggressive balancing
balanced_dataset = balance_dataset(
    preprocessed_dataset['train'], 
    target_ratio=1.5,  # Changed from 3.0
    strategy='oversample'
)
```

**Expected Impact**: Model sees anomaly examples more frequently during training.

---

### ⚖️ Strategy 4: Cost-Sensitive Loss (Advanced)

Assign explicit costs to different error types:
- **False Negative (FN) cost**: 10x (missing an attack is very bad)
- **False Positive (FP) cost**: 1x (false alarm is annoying but acceptable)

#### Implementation

Add to `FocalLoss` class:

```python
class CostSensitiveFocalLoss(nn.Module):
    """Focal Loss with explicit cost for false negatives."""
    
    def __init__(self, fn_cost=10.0, fp_cost=1.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.fn_cost = fn_cost  # Cost of missing an anomaly
        self.fp_cost = fp_cost  # Cost of false alarm
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        # Apply costs based on error type
        probs = F.softmax(inputs, dim=-1)
        pred_class = torch.argmax(probs, dim=-1)
        
        # Penalize false negatives heavily (predict 0 when actual is 1)
        fn_mask = (pred_class == 0) & (targets == 1)
        # Penalize false positives normally (predict 1 when actual is 0)
        fp_mask = (pred_class == 1) & (targets == 0)
        
        costs = torch.ones_like(focal_loss)
        costs[fn_mask] = self.fn_cost
        costs[fp_mask] = self.fp_cost
        
        focal_loss = focal_loss * costs
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
```

---

### 📈 Strategy 5: Ensemble with Threshold Voting

Train multiple models with different thresholds and use voting:
- Model predicts anomaly if **any** model in ensemble votes anomaly
- Maximizes recall at expense of precision

---

## Recommended Implementation Order

### Phase 1: Quick Wins (Immediate)
1. ✅ **Implement threshold tuning** (Strategy 1) - Add after training
2. ✅ **Run threshold optimization** with `target_recall=0.95`
3. ✅ **Evaluate on validation set** with new threshold

### Phase 2: Retrain with Better Parameters
1. ✅ **Increase focal alpha** to `[0.10, 0.90]` (Strategy 2)
2. ✅ **Increase focal gamma** to `3.0`
3. ✅ **More aggressive oversampling** to `target_ratio=1.5` (Strategy 3)
4. ✅ **Retrain model** with new parameters

### Phase 3: Advanced (If Still Not Satisfied)
1. ✅ **Implement cost-sensitive loss** (Strategy 4)
2. ✅ **Train with FN cost = 15-20x**
3. ✅ **Consider ensemble approach** (Strategy 5)

---

## Expected Results After Optimizations

| Metric | Current | After Threshold | After Retrain | Target |
|--------|---------|-----------------|---------------|--------|
| **Anomaly Recall** | 81.69% | 95-98% | 96-99% | >95% |
| **Anomaly Precision** | 33.53% | 20-25% | 25-35% | >20% |
| **False Negatives** | 1,248 | ~150-350 | ~70-270 | <200 |
| **False Positives** | 11,035 | ~15,000 | ~13,000 | Acceptable |

---

## Cost-Benefit Analysis for Security Teams

### Current Model (81.69% Recall)
- ❌ Missing **~1,248 attacks** per validation set
- ✓ Only **11,035 false alarms** to investigate
- **Risk**: High - 18% of attacks go undetected

### Optimized Model (95%+ Recall)
- ✓ Missing only **~150-350 attacks** (13% reduction)
- ❌ **~15,000 false alarms** to investigate (36% increase)
- **Risk**: Low - <5% of attacks go undetected

> [!IMPORTANT]
> For cybersecurity, investigating 15,000 false alarms is cheaper than dealing with one successful attack. **Prioritize recall over precision**.

---

## Implementation Code Changes

### Add Threshold Tuning Function

Add after the `compute_metrics` function (around line 207):

```python
def find_optimal_threshold(trainer, eval_dataset, target_recall=0.95):
    """Find threshold that achieves target recall for anomaly class."""
    import numpy as np
    from sklearn.metrics import precision_recall_curve, auc
    
    logger = logging.getLogger()
    logger.info("Finding optimal classification threshold...")
    
    # Get predictions
    predictions = trainer.predict(eval_dataset)
    logits = predictions.predictions
    labels = predictions.label_ids
    
    # Get probabilities for anomaly class (Class 1)
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    
    # Calculate precision-recall curve
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    
    # Find threshold that achieves target recall
    valid_indices = recalls >= target_recall
    if not any(valid_indices):
        logger.warning(f"Cannot achieve {target_recall:.1%} recall. Using best available.")
        idx = np.argmax(recalls)
    else:
        idx = np.argmax(valid_indices)
    
    optimal_threshold = thresholds[idx] if idx < len(thresholds) else 0.5
    optimal_precision = precisions[idx]
    optimal_recall = recalls[idx]
    
    # Calculate metrics at this threshold
    preds_adjusted = (probs >= optimal_threshold).astype(int)
    cm = confusion_matrix(labels, preds_adjusted)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"THRESHOLD OPTIMIZATION FOR ANOMALY DETECTION")
    logger.info(f"{'='*60}")
    logger.info(f"Target Recall: {target_recall:.2%}")
    logger.info(f"Optimal Threshold: {optimal_threshold:.4f} (default was 0.5)")
    logger.info(f"Achieved Recall: {optimal_recall:.2%}")
    logger.info(f"Precision at threshold: {optimal_precision:.2%}")
    logger.info(f"\nConfusion Matrix with Optimized Threshold:")
    logger.info(f"\n{cm}")
    logger.info(f"\nFalse Negatives (Missed Attacks): {cm[1,0]}")
    logger.info(f"False Positives (False Alarms): {cm[0,1]}")
    logger.info(f"{'='*60}\n")
    
    return optimal_threshold, optimal_precision, optimal_recall, probs
```

### Update fine_tune Function

Add threshold tuning after training (around line 493):

```python
logger.info(f"Verification Performance: {trainer.evaluate()}")

# Find optimal threshold for high recall
logger.info("\n" + "="*60)
logger.info("OPTIMIZING DECISION THRESHOLD FOR ANOMALY DETECTION")
logger.info("="*60)
optimal_threshold, opt_precision, opt_recall, probs = find_optimal_threshold(
    trainer, 
    valid_dataset, 
    target_recall=0.95  # Aim for 95% anomaly detection rate
)

# Save threshold for inference
import json
threshold_config = {
    'optimal_threshold': float(optimal_threshold),
    'precision': float(opt_precision),
    'recall': float(opt_recall),
    'target_recall': 0.95
}
with open(os.path.join(output_dir, 'threshold_config.json'), 'w') as f:
    json.dump(threshold_config, f, indent=2)
    
logger.info(f"Saved optimal threshold configuration to {output_dir}/threshold_config.json")
```

---

## Next Steps

1. **Immediate**: Add threshold tuning code and re-evaluate current model
2. **Short-term**: Retrain with adjusted focal loss parameters
3. **Long-term**: Consider cost-sensitive loss if still not meeting requirements
