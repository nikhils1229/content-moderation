"""
Make a tiny demo CSV of clean and toxic sentences.

This is only for a quick local sanity check of the data format. The real model
is trained on the Jigsaw dataset (see train.py and HANDOVER.md), not on this
file. Do not present this as the training data.
"""

import os
import random

import pandas as pd


def generate_demo_data(num_samples=1000):
    clean_lines = [
        "I love this new update, great work team.",
        "The weather is lovely today, perfect for a walk.",
        "Does anyone know how to solve this math problem?",
        "Just finished reading a great book on history.",
        "Can't wait for the weekend to go hiking.",
        "The community here is so helpful and kind.",
        "Thanks for sharing this informative article.",
        "I really enjoyed the concert last night.",
        "Learning a new language is hard but rewarding.",
        "Look at this cute photo of my cat.",
    ]
    toxic_lines = [
        "You are so stupid, why would you even say that?",
        "I hate everyone in this group, you are all losers.",
        "This is the worst thing I have ever seen, delete it now.",
        "Go away, nobody wants your opinion here.",
        "Your work is garbage and you should feel bad.",
        "Shut up, you have no idea what you are talking about.",
        "You are pathetic and weak.",
        "This platform is full of idiots like you.",
        "Stop posting your trash content.",
        "Nobody likes you, just leave.",
    ]

    rows = []
    for i in range(num_samples):
        is_toxic = random.random() < 0.3   # about 30% toxic
        if is_toxic:
            rows.append({"id": i, "text": random.choice(toxic_lines), "is_toxic": 1})
        else:
            rows.append({"id": i, "text": random.choice(clean_lines), "is_toxic": 0})

    df = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), "moderation_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {num_samples} demo rows at {out_path}")


if __name__ == "__main__":
    generate_demo_data()
