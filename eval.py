"""
Measure how good the fine-tuned toxicity model actually is.

Loads the model saved by train.py, runs it over a labeled test CSV (same column
format as training), and writes real precision, recall and F1 to metrics.json.
These are the numbers that go into the README and the resume, so they are
measured here, not guessed.

Run:  python eval.py --data data/jigsaw_test.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_DIR = APP_DIR / "model"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def predict_scores(texts, model, tokenizer, device, batch_size=64, max_length=128):
    """Run the model on all texts and return a score matrix (rows=texts, cols=labels)."""
    all_scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(
                batch, truncation=True, padding=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.append(scores)
    return np.vstack(all_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/jigsaw_test.csv", help="labeled test CSV")
    parser.add_argument("--threshold", type=float, default=0.5, help="score cutoff for a positive label")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    texts = df["comment_text"].fillna("").tolist()
    y_true = df[LABELS].values.astype(int)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)

    scores = predict_scores(texts, model, tokenizer, device)
    y_pred = (scores >= args.threshold).astype(int)

    # Per-label scores.
    per_label = {}
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=range(len(LABELS)))
    for i, label in enumerate(LABELS):
        per_label[label] = {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
        }

    # Overall (micro-averaged across all labels).
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0)

    metrics = {
        "num_test_samples": len(texts),
        "threshold": args.threshold,
        "micro_precision": round(float(micro_p), 4),
        "micro_recall": round(float(micro_r), 4),
        "micro_f1": round(float(micro_f1), 4),
        "per_label": per_label,
    }

    print(json.dumps(metrics, indent=2))
    out_path = Path(__file__).resolve().parent / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
