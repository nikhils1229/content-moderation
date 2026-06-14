"""
Fine-tune DistilBERT for multi-label toxicity detection on the Jigsaw dataset.

Input: a CSV with a 'comment_text' column and the six label columns
(toxic, severe_toxic, obscene, threat, insult, identity_hate), each 0 or 1.
This is the Jigsaw Toxic Comment Classification training file. See HANDOVER.md
for how to get it.

Output: the fine-tuned model and tokenizer saved into app/model/, which the API
then loads. Training uses the GPU automatically if one is available.

Run:  python train.py --data data/jigsaw_train.csv --epochs 3
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_OUT_DIR = APP_DIR / "model"

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
BASE_MODEL = "distilbert-base-uncased"


class ToxicCommentsDataset(Dataset):
    """Wraps tokenized comments and their six 0/1 labels for the Trainer."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        # Labels must be float for multi-label (BCE) loss.
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item


def load_data(csv_path):
    """Read the Jigsaw CSV and return texts and a labels matrix."""
    df = pd.read_csv(csv_path)
    missing = [c for c in ["comment_text"] + LABELS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    texts = df["comment_text"].fillna("").tolist()
    labels = df[LABELS].values.astype("float32")
    return texts, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/jigsaw_train.csv", help="path to the Jigsaw train CSV")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_split", type=float, default=0.1)
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()}")

    texts, labels = load_data(args.data)

    # Simple random train/validation split.
    rng = np.random.default_rng(42)
    order = rng.permutation(len(texts))
    n_val = int(len(texts) * args.val_split)
    val_idx, train_idx = order[:n_val], order[n_val:]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_ds = ToxicCommentsDataset([texts[i] for i in train_idx], labels[train_idx], tokenizer)
    val_ds = ToxicCommentsDataset([texts[i] for i in val_idx], labels[val_idx], tokenizer)

    # problem_type tells HuggingFace to use multi-label (sigmoid + BCE) loss.
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
    )

    training_args = TrainingArguments(
        output_dir=str(APP_DIR / "train_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=100,
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    trainer.train()

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_OUT_DIR))
    tokenizer.save_pretrained(str(MODEL_OUT_DIR))
    print(f"Saved fine-tuned model to {MODEL_OUT_DIR}")
    print("Next: run eval.py to measure precision/recall, then start the API.")


if __name__ == "__main__":
    main()
