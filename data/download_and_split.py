import os
from datasets import load_dataset
import pandas as pd

def main():
    print("Loading Jigsaw dataset train split...")
    dataset = load_dataset('thesofakillers/jigsaw-toxic-comment-classification-challenge', split='train')
    df = pd.DataFrame(dataset)
    
    # Check for the required columns
    required_cols = ["comment_text", "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
            
    # Shuffle and split: 120,000 train, rest test
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    train_df = df_shuffled.iloc[:120000]
    test_df = df_shuffled.iloc[120000:]
    
    data_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(data_dir, "jigsaw_train.csv")
    test_path = os.path.join(data_dir, "jigsaw_test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Saved {len(train_df)} train samples to {train_path}")
    print(f"Saved {len(test_df)} test samples to {test_path}")

if __name__ == "__main__":
    main()
