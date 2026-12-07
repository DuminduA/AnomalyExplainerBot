#!/usr/bin/env python3
"""
Script to test different model versions from HuggingFace and identify the original good model.
Usage: python test_model_versions.py
"""

import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch.nn.functional as F

def test_model_version(repo_id, revision="main", dataset_name="Prasasthy/trainforother", sample_size=1000):
    """
    Test a specific model version and return metrics.
    
    Args:
        repo_id: HuggingFace repository ID
        revision: Commit hash or branch name (e.g., "main" or specific commit hash)
        dataset_name: Dataset to test on
        sample_size: Number of samples to test (smaller = faster)
    
    Returns:
        dict with metrics
    """
    print(f"\n{'='*80}")
    print(f"Testing: {repo_id} @ {revision}")
    print(f"{'='*80}")
    
    try:
        # Load tokenizer FIRST to check vocab size
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load base model with 4-bit quantization
        print("Loading base Mistral model...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        base_model = AutoModelForSequenceClassification.from_pretrained(
            "mistralai/Mistral-7B-v0.1",
            num_labels=2,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Resize embeddings to match tokenizer (in case pad token was added during training)
        base_model.resize_token_embeddings(len(tokenizer))
        
        # Load LoRA adapter
        print(f"Loading LoRA adapter from {revision}...")
        model = PeftModel.from_pretrained(base_model, repo_id, revision=revision)
        model = model.merge_and_unload()  # Merge adapter for faster inference
        
        # Load dataset
        print("Loading dataset...")
        dataset = load_dataset(dataset_name)
        
        # Tokenize
        def tokenize_function(batch):
            return tokenizer(
                batch["text"],
                max_length=512,
                truncation=True,
                padding=True
            )
        
        test_data = dataset['train'].shuffle(seed=42).select(range(min(sample_size, len(dataset['train']))))
        test_data = test_data.map(tokenize_function, batched=True, remove_columns=["text", "label_name"])
        test_data = test_data.rename_column("label", "labels")
        
        # Run inference
        print(f"Running inference on {len(test_data)} samples...")
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for i, item in enumerate(test_data):
                inputs = {
                    "input_ids": torch.tensor([item["input_ids"]]).to(model.device),
                    "attention_mask": torch.tensor([item["attention_mask"]]).to(model.device)
                }
                outputs = model(**inputs)
                pred = torch.argmax(outputs.logits, dim=-1).item()
                all_preds.append(pred)
                all_labels.append(item["labels"])
                
                if (i + 1) % 100 == 0:
                    print(f"  Processed {i+1}/{len(test_data)} samples...")
        
        # Calculate metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average=None, zero_division=0
        )
        
        # Check if model predicts everything as one class
        unique_preds = np.unique(all_preds)
        predicts_everything_as_anomaly = len(unique_preds) == 1 and unique_preds[0] == 1
        predicts_everything_as_normal = len(unique_preds) == 1 and unique_preds[0] == 0
        
        # Results
        results = {
            "revision": revision,
            "class_0_precision": precision[0] if len(precision) > 0 else 0,
            "class_0_recall": recall[0] if len(recall) > 0 else 0,
            "class_0_f1": f1[0] if len(f1) > 0 else 0,
            "class_1_precision": precision[1] if len(precision) > 1 else 0,
            "class_1_recall": recall[1] if len(recall) > 1 else 0,
            "class_1_f1": f1[1] if len(f1) > 1 else 0,
            "confusion_matrix": cm,
            "predicts_everything_as_anomaly": predicts_everything_as_anomaly,
            "predicts_everything_as_normal": predicts_everything_as_normal,
            "is_balanced": not (predicts_everything_as_anomaly or predicts_everything_as_normal)
        }
        
        # Print results
        print(f"\n--- Results ---")
        print(f"Class 0 (Normal):  Precision={precision[0]:.2%}, Recall={recall[0]:.2%}, F1={f1[0]:.2%}")
        print(f"Class 1 (Anomaly): Precision={precision[1]:.2%}, Recall={recall[1]:.2%}, F1={f1[1]:.2%}")
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Verdict
        print(f"\n--- Verdict ---")
        if predicts_everything_as_anomaly:
            print("❌ BROKEN: Predicts EVERYTHING as anomaly")
        elif predicts_everything_as_normal:
            print("❌ BROKEN: Predicts EVERYTHING as normal")
        elif recall[1] >= 0.80 and recall[1] <= 0.85 and precision[1] >= 0.30:
            print("✅ LIKELY ORIGINAL: Good balance (80-85% anomaly recall, 30%+ precision)")
        elif recall[1] > 0.85:
            print("⚠️  High recall, check if it's predicting too many anomalies")
        else:
            print(f"📊 Anomaly recall: {recall[1]:.1%}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error testing version {revision}: {str(e)}")
        return None


def main():
    """Test multiple versions and compare."""
    repo_id = "Dumi2025/Anomaly-bot-mistral"
    
    print("="*80)
    print("MODEL VERSION TESTER")
    print("="*80)
    print(f"\nThis script will test different versions of: {repo_id}")
    print("to help you identify which one is the original good model.")
    print("\nEnter commit hashes from: https://huggingface.co/{repo_id}/commits/main")
    print("Or press Enter to test 'main' branch (latest)")
    print("="*80)
    
    # Get commit hashes from user
    print("\nEnter commit hashes to test (one per line, empty line to finish):")
    print("Example: abc123def456")
    
    commits_to_test = []
    while True:
        commit = input("Commit hash (or Enter to finish): ").strip()
        if not commit:
            break
        commits_to_test.append(commit)
    
    # If no commits specified, test main
    if not commits_to_test:
        print("\nNo commits specified. Testing 'main' branch...")
        commits_to_test = ["main"]
    
    # Test each version
    results = []
    for commit in commits_to_test:
        result = test_model_version(repo_id, revision=commit, sample_size=1000)
        if result:
            results.append(result)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    for result in results:
        rev = result['revision'][:12] if len(result['revision']) > 12 else result['revision']
        status = ""
        if result['predicts_everything_as_anomaly']:
            status = "❌ Broken (all anomaly)"
        elif result['predicts_everything_as_normal']:
            status = "❌ Broken (all normal)"
        elif 0.80 <= result['class_1_recall'] <= 0.85 and result['class_1_precision'] >= 0.30:
            status = "✅ LIKELY ORIGINAL"
        else:
            status = f"📊 {result['class_1_recall']:.0%} recall"
        
        print(f"{rev}: {status} | Anomaly: R={result['class_1_recall']:.1%}, P={result['class_1_precision']:.1%}")
    
    print("\n" + "="*80)
    print("Look for the version marked '✅ LIKELY ORIGINAL'")
    print("That should be your original good model with ~82% recall and ~33% precision")
    print("="*80)


if __name__ == "__main__":
    main()
