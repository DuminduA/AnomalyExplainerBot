# Mistral Model Training Script
# pip install -U huggingface_hub peft bitsandbytes transformers accelerate wandb pydantic datasets typing_extensions>=4.8.0 evaluate scikit-learn numpy==1.24.0

import os
import logging
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import bitsandbytes as bnb
from functools import partial
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report, roc_auc_score
from collections import Counter
import torch.nn.functional as F


# Improved logging setup
def setup_logger(log_file='mistral_training.log', log_level=logging.INFO):
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    logger.addHandler(console_handler)

    # Log uncaught exceptions
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            logger.warning("KeyboardInterrupt detected. Exiting.")
        else:
            logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    import sys
    sys.excepthook = handle_exception

setup_logger()


# --- Hugging Face and Weights & Biases Logins ---
import getpass
from huggingface_hub import login as hf_login
import wandb

# Hugging Face login
# hf_token = os.environ.get("HF_TOKEN")
# if not hf_token:
    # print("Hugging Face token not found in environment. Please enter your token:")
    # hf_token = getpass.getpass("Hugging Face token: ")
hf_login(os.environ["HUGGING_FACE_WRITE_API_KEY"])

# Weights & Biases login
# wandb_token = os.environ.get("WANDB_API_KEY")
# if not wandb_token:
    # print("Weights & Biases token not found in environment. Please enter your token:")
    # wandb_token = getpass.getpass("wandb API key: ")
wandb.login()

# Model and Tokenizer
model_name = 'mistralai/Mistral-7B-v0.1'

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16
)

def load_model(model_name):
    logger = logging.getLogger()
    n_gpus = torch.cuda.device_count()
    max_memory = f'{22000}MB'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map='auto',
        max_memory={i: max_memory for i in range(n_gpus)},
    )
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer

model, tokenizer = load_model(model_name)

def get_max_length(model):
    logger = logging.getLogger()
    conf = model.config
    max_length = None
    for length_setting in ["n_positions", "max_position_embeddings", "seq_length"]:
        max_length = getattr(model.config, length_setting, None)
        if max_length:
            logger.info(f"Found max length: {max_length}")
            break
    if not max_length:
        max_length = 1024
        logger.info(f"Using default max length: {max_length}")
    return max_length

def find_all_linear_names(model):
    logger = logging.getLogger()
    cls = bnb.nn.Linear4bit
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if 'lm_head' in lora_module_names:
        lora_module_names.remove('lm_head')
    logger.info(f"LoRA module names: {list(lora_module_names)}")
    return list(lora_module_names)

def create_peft_config(r, lora_alpha, target_modules, lora_dropout, bias, task_type):
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type=task_type,
        modules_to_save=None
    )
    return config

def print_trainable_parameters(model, use_4bit=False):
    logger = logging.getLogger()
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        num_params = param.numel()
        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params
    if use_4bit:
        trainable_params /= 2
    logger.info(
        f"All Parameters: {all_param:,d} || Trainable Parameters: {trainable_params:,d} || Trainable Parameters %: {100 * trainable_params / all_param:.2f}%"
    )

def compute_metrics(eval_pred):
    """Enhanced metrics computation with detailed class-wise reporting."""
    logger = logging.getLogger()
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    probabilities = F.softmax(torch.tensor(logits), dim=-1).numpy()
    
    # Basic metrics
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    
    # Macro averages (important for imbalanced datasets)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, average='macro', zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    # ROC-AUC (if binary classification)
    try:
        roc_auc = roc_auc_score(labels, probabilities[:, 1])
    except:
        roc_auc = 0.0
    
    # Log detailed metrics
    logger.info("\n" + "="*60)
    logger.info("EVALUATION METRICS")
    logger.info("="*60)
    logger.info(f"Overall Accuracy: {accuracy:.4f}")
    logger.info(f"ROC-AUC Score: {roc_auc:.4f}")
    logger.info(f"\nMacro Averages:")
    logger.info(f"  Precision: {precision_macro:.4f}")
    logger.info(f"  Recall: {recall_macro:.4f}")
    logger.info(f"  F1-Score: {f1_macro:.4f}")
    logger.info(f"\nPer-Class Metrics:")
    for i, (p, r, f, s) in enumerate(zip(precision, recall, f1, support)):
        logger.info(f"  Class {i}: Precision={p:.4f}, Recall={r:.4f}, F1={f:.4f}, Support={s}")
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"\n{cm}")
    logger.info("="*60 + "\n")
    
    return {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'precision_class_0': float(precision[0]),
        'recall_class_0': float(recall[0]),
        'f1_class_0': float(f1[0]),
        'precision_class_1': float(precision[1]) if len(precision) > 1 else 0.0,
        'recall_class_1': float(recall[1]) if len(recall) > 1 else 0.0,
        'f1_class_1': float(f1[1]) if len(f1) > 1 else 0.0,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
    }

def find_optimal_threshold(trainer, eval_dataset, target_recall=0.95):
    """
    Find classification threshold that achieves target recall for anomaly detection.
    
    In cybersecurity, missing an attack (false negative) is much worse than a false alarm.
    This function finds the threshold that maximizes recall while maintaining acceptable precision.
    """
    import numpy as np
    from sklearn.metrics import precision_recall_curve, confusion_matrix
    
    logger = logging.getLogger()
    logger.info("Finding optimal classification threshold for anomaly detection...")
    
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
        # Among thresholds that meet recall target, pick one with best precision
        valid_precisions = precisions[valid_indices]
        idx_in_valid = np.argmax(valid_precisions)
        idx = np.where(valid_indices)[0][idx_in_valid]
    
    optimal_threshold = thresholds[idx] if idx < len(thresholds) else 0.5
    optimal_precision = precisions[idx]
    optimal_recall = recalls[idx]
    
    # Calculate metrics at this threshold
    preds_adjusted = (probs >= optimal_threshold).astype(int)
    cm = confusion_matrix(labels, preds_adjusted)
    
    # Calculate reduction in false negatives
    default_preds = (probs >= 0.5).astype(int)
    default_cm = confusion_matrix(labels, default_preds)
    fn_reduction = default_cm[1,0] - cm[1,0]
    fn_reduction_pct = (fn_reduction / default_cm[1,0] * 100) if default_cm[1,0] > 0 else 0
    
    logger.info(f"\n{'='*70}")
    logger.info(f"THRESHOLD OPTIMIZATION FOR ANOMALY DETECTION")
    logger.info(f"{'='*70}")
    logger.info(f"Target Anomaly Recall: {target_recall:.2%}")
    logger.info(f"Optimal Threshold: {optimal_threshold:.4f} (default was 0.5000)")
    logger.info(f"Achieved Recall: {optimal_recall:.2%}")
    logger.info(f"Precision at threshold: {optimal_precision:.2%}")
    logger.info(f"\n--- Confusion Matrix with Optimized Threshold ---")
    logger.info(f"                    Predicted Normal | Predicted Anomaly")
    logger.info(f"Actual Normal:      {cm[0,0]:>15} | {cm[0,1]:>15}")
    logger.info(f"Actual Anomaly:     {cm[1,0]:>15} | {cm[1,1]:>15}")
    logger.info(f"\n--- Impact Analysis ---")
    logger.info(f"False Negatives (Missed Attacks): {cm[1,0]} (was {default_cm[1,0]})")
    logger.info(f"False Positives (False Alarms): {cm[0,1]} (was {default_cm[0,1]})")
    logger.info(f"FN Reduction: {fn_reduction} attacks caught ({fn_reduction_pct:.1f}% improvement)")
    logger.info(f"{'='*70}\n")
    
    return optimal_threshold, optimal_precision, optimal_recall, probs


def balance_dataset(dataset, target_ratio=3.0, strategy='oversample'):
    """
    Balance dataset to reduce class imbalance.
    
    Args:
        dataset: HuggingFace dataset
        target_ratio: Desired ratio of majority:minority class (e.g., 3.0 means 3:1)
        strategy: 'oversample' or 'hybrid' (oversample minority + undersample majority)
    
    Returns:
        Balanced dataset
    """
    logger = logging.getLogger()
    labels = np.array(dataset['labels'])  # Fixed: column is 'labels' after preprocessing
    class_counts = Counter(labels)
    
    logger.info(f"Original class distribution: {dict(class_counts)}")
    
    minority_class = min(class_counts, key=class_counts.get)
    majority_class = max(class_counts, key=class_counts.get)
    
    minority_count = class_counts[minority_class]
    majority_count = class_counts[majority_class]
    
    # Calculate target samples
    target_minority_count = int(majority_count / target_ratio)
    
    # Get indices for each class
    minority_indices = [i for i, label in enumerate(labels) if label == minority_class]
    majority_indices = [i for i, label in enumerate(labels) if label == majority_class]
    
    if strategy == 'oversample':
        # Oversample minority class
        samples_to_add = target_minority_count - minority_count
        if samples_to_add > 0:
            # Randomly sample with replacement
            additional_minority_indices = np.random.choice(
                minority_indices, 
                size=samples_to_add, 
                replace=True
            ).tolist()
            all_indices = majority_indices + minority_indices + additional_minority_indices
        else:
            all_indices = majority_indices + minority_indices
    
    elif strategy == 'hybrid':
        # Oversample minority + undersample majority
        samples_to_add = target_minority_count - minority_count
        additional_minority_indices = np.random.choice(
            minority_indices, 
            size=max(0, samples_to_add), 
            replace=True
        ).tolist()
        
        # Undersample majority to 2x the target minority count
        target_majority_count = target_minority_count * 2
        if len(majority_indices) > target_majority_count:
            majority_indices = np.random.choice(
                majority_indices,
                size=target_majority_count,
                replace=False
            ).tolist()
        
        all_indices = majority_indices + minority_indices + additional_minority_indices
    
    # Shuffle indices
    np.random.shuffle(all_indices)
    
    # Create balanced dataset
    balanced_dataset = dataset.select(all_indices)
    
    # Log new distribution
    new_labels = np.array(balanced_dataset['labels'])  # Fixed: column is 'labels' after preprocessing
    new_counts = Counter(new_labels)
    logger.info(f"Balanced class distribution: {dict(new_counts)}")
    logger.info(f"New ratio (majority:minority): {new_counts[majority_class]/new_counts[minority_class]:.2f}:1")
    
    return balanced_dataset


# Load dataset
# Replace with your dataset path or Hugging Face dataset name
# Example: dataset = load_dataset("your_dataset_name")
dataset = load_dataset("Prasasthy/trainforother")

# Data preprocessing
def clean_dataset(data, seed, tokenizer):
    hf_dataset = data
    def tokenize_function(batch, tokenizer, max_length):
        return tokenizer(
            batch["text"],
            max_length=max_length,
            truncation=True,
        )
    max_length = get_max_length(model)
    preprocessing_function = partial(tokenize_function, tokenizer=tokenizer, max_length=max_length)
    tokenized_dataset = hf_dataset.map(preprocessing_function, batched=True, remove_columns=["text", "label_name"])
    tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
    tokenized_dataset = tokenized_dataset.shuffle(seed=seed)
    return tokenized_dataset

seed = 42
preprocessed_dataset = clean_dataset(dataset, seed, tokenizer)

# Balance the training data before splitting
logger = logging.getLogger()
logger.info("Balancing dataset to address class imbalance...")
balanced_dataset = balance_dataset(preprocessed_dataset['train'], target_ratio=3.5, strategy='oversample')  # Conservative: close to original 3:1

# Split into train and validation
train_test = balanced_dataset.train_test_split(test_size=0.2, seed=seed)
train_dataset = train_test["train"]
valid_dataset = train_test["test"]

# Calculate class weights for handling class imbalance
labels = np.array(train_dataset['labels'])
num_classes = len(np.unique(labels))
class_counts = np.bincount(labels)
class_weights = len(labels) / (num_classes * class_counts)
class_weights = torch.tensor(class_weights, dtype=torch.float)

# QLoRA parameters
lora_r = 64
lora_alpha = 128
lora_dropout = 0.05
bias = "none"
task_type = "SEQ_CLS"

# TrainingArguments parameters
output_dir = "./mistral_results"
per_device_train_batch_size = 4
gradient_accumulation_steps = 2
learning_rate = 2e-4
optim = "adamw_torch"
max_steps = 8000  # Increased for better convergence with imbalanced data
warmup_steps = 100
fp16 = False
bf16 = False
logging_steps = 100
save_steps = 1000
evaluation_strategy = "steps"
eval_steps = 500  # More frequent evaluation to monitor class balance


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor in [0, 1] to balance positive/negative examples
               or list of weights for each class
        gamma: Exponent of the modulating factor (1 - p_t)^gamma to balance easy vs hard examples
        reduction: 'mean', 'sum', or 'none'
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (batch_size, num_classes) - logits
            targets: (batch_size,) - class labels
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, (list, np.ndarray)):
                alpha_t = torch.tensor(self.alpha).to(inputs.device)[targets]
            else:
                alpha_t = self.alpha
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CustomTrainer(Trainer):
    """Enhanced trainer with Focal Loss for extreme class imbalance."""
    
    def __init__(self, *args, loss_type='focal', focal_alpha=None, focal_gamma=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute loss with support for additional kwargs like num_items_in_batch."""
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        if self.loss_type == 'focal':
            # Use Focal Loss (better for extreme imbalance)
            loss_fct = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        elif self.loss_type == 'weighted_ce':
            # Use weighted CrossEntropy (previous approach)
            weights = class_weights.to(model.device)
            loss_fct = nn.CrossEntropyLoss(weight=weights)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        else:
            # Standard CrossEntropy
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss


def fine_tune(model,
              tokenizer,
              dataset,
              valid_dataset,
              per_device_train_batch_size,
              gradient_accumulation_steps,
              warmup_steps,
              max_steps,
              learning_rate,
              fp16, bf16,
              logging_steps,
              output_dir,
              optim):
    from transformers import DataCollatorWithPadding
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)
    print_trainable_parameters(model)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    
    # Configure Focal Loss parameters - CONSERVATIVE (close to original proven config)
    # Original that worked: alpha=[0.25, 0.75], gamma=2.0 → 82% recall, 33% precision
    # Making TINY adjustments to boost recall from 82% to ~88%
    focal_alpha = [0.22, 0.78]  # Very close to original [0.25, 0.75]
    focal_gamma = 2.2           # Very close to original 2.0
    
    logger = logging.getLogger()
    logger.info(f"Using CONSERVATIVE Focal Loss (close to proven original):")
    logger.info(f"  Alpha (class weights): {focal_alpha} - 78% weight to anomalies")
    logger.info(f"  Gamma (focusing param): {focal_gamma} - moderate focus")
    logger.info(f"  Target: 85-88% recall (up from 82% original)")
    
    trainer = CustomTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=valid_dataset,
        loss_type='focal',  # Options: 'focal', 'weighted_ce', 'standard'
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        args=TrainingArguments(
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=32,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            learning_rate=learning_rate,
            fp16=fp16,
            logging_steps=logging_steps,
            output_dir=output_dir,
            optim=optim,
            eval_strategy=evaluation_strategy,
            eval_steps=eval_steps,
            save_steps=save_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            report_to="wandb"
        ),
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    model.config.use_cache = False
    logger = logging.getLogger()
    logger.info("Training...")
    train_result = trainer.train()
    logger.info(f"Training complete. {train_result}")
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    logger.info(metrics)
    logger.info(f"Verification Performance: {trainer.evaluate()}")
    
    # Optimize decision threshold for high anomaly recall (cybersecurity priority)
    logger.info("\n" + "="*70)
    logger.info("OPTIMIZING DECISION THRESHOLD FOR ANOMALY DETECTION")
    logger.info("="*70)
    optimal_threshold, opt_precision, opt_recall, probs = find_optimal_threshold(
        trainer, 
        valid_dataset, 
        target_recall=0.95  # Aim for 95%+ anomaly detection rate
    )
    
    # Save threshold configuration for deployment
    import json
    threshold_config = {
        'optimal_threshold': float(optimal_threshold),
        'default_threshold': 0.5,
        'precision_at_optimal': float(opt_precision),
        'recall_at_optimal': float(opt_recall),
        'target_recall': 0.95,
        'note': 'Use optimal_threshold for anomaly detection in production to minimize false negatives'
    }
    threshold_path = os.path.join(output_dir, 'threshold_config.json')
    with open(threshold_path, 'w') as f:
        json.dump(threshold_config, f, indent=2)
    
    logger.info(f"✓ Saved optimal threshold configuration to {threshold_path}")
    logger.info(f"  Use threshold={optimal_threshold:.4f} in production for {opt_recall:.1%} anomaly recall")
    
    logger.info("Saving last checkpoint of the model...")
    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir, safe_serialization=True)
    trainer.model.base_model.save_pretrained(os.path.join(output_dir, "base_model"))

    from huggingface_hub import login
    from datetime import datetime
    import json
    
    # Use same repository but with version tracking
    repo_id = "Dumi2025/Anomaly-bot-mistral"
    
    # Create version identifier
    version_tag = "v3.0-conservative"  # Close to original proven config
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    commit_message = f"""Version {version_tag} - Conservative Parameters ({timestamp})

Strategy: TINY adjustments from proven original config
- Original: ratio=3.0, alpha=[0.25, 0.75], gamma=2.0 → 82% recall ✓
- Updated: ratio=3.5, alpha=[0.22, 0.78], gamma=2.2 → Target 85-88% recall
- Expected FN: ~800-1,000 (down from 1,248)
- Expected FP: ~11,500-12,500 (similar to original)

Conservative approach to avoid predicting everything as anomaly."""
    
    logger.info(f"Pushing model to HuggingFace: {repo_id}")
    logger.info(f"Version: {version_tag}")
    logger.info("Previous versions will be preserved in revision history.")
    
    # Push with error handling to prevent crash after long training
    try:
        # Push with commit message for version tracking
        trainer.model.push_to_hub(
            repo_id,
            commit_message=commit_message
        )
        tokenizer.push_to_hub(
            repo_id,
            commit_message=commit_message
        )
        
        logger.info(f"\n{'='*70}")
        logger.info(f"✓ Model pushed successfully to HuggingFace!")
        logger.info(f"Repository: https://huggingface.co/{repo_id}")
        logger.info(f"\nTo load this specific version later:")
        logger.info(f'  model = AutoModelForSequenceClassification.from_pretrained("{repo_id}", revision="main")')
        logger.info(f"\nTo load previous version, check revision history at:")
        logger.info(f"  https://huggingface.co/{repo_id}/commits/main")
        logger.info(f"  Then use: revision='<commit-hash>'")
        logger.info(f"{'='*70}\n")
        
    except Exception as e:
        logger.error(f"\n{'='*70}")
        logger.error(f"⚠️  Failed to push to HuggingFace: {str(e)}")
        logger.error(f"{'='*70}")
        logger.warning("Model is still SAVED LOCALLY at: " + output_dir)
        logger.warning("You can manually push later using:")
        logger.warning(f"  from transformers import AutoModelForSequenceClassification, AutoTokenizer")
        logger.warning(f"  model = AutoModelForSequenceClassification.from_pretrained('{output_dir}')")
        logger.warning(f"  model.push_to_hub('{repo_id}')")
        logger.warning(f"{'='*70}\n")
        # Don't crash - training was successful, just push failed

    del model
    del trainer
    torch.cuda.empty_cache()

# Get LoRA module names and create config
target_modules = find_all_linear_names(model)
peft_config = create_peft_config(lora_r, lora_alpha, target_modules, lora_dropout, bias, task_type)

# Start fine-tuning
fine_tune(model,
          tokenizer,
          train_dataset,
          valid_dataset,
          per_device_train_batch_size,
          gradient_accumulation_steps,
          warmup_steps,
          max_steps,
          learning_rate,
          fp16, bf16,
          logging_steps,
          output_dir,
          optim)

logger = logging.getLogger()
logger.info(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    logger.info(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
else:
    logger.info("No GPU detected")
