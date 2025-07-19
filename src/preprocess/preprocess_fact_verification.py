import argparse
import json
import os

import torch
from tqdm import tqdm
from transformers import T5Tokenizer

from .utils import save_as_pt


def load_tabfact_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def load_tab_csv(csv_dir, filename):
    csv_path = os.path.join(csv_dir, filename)
    with open(csv_path, "r", encoding="utf-8") as f:
        return f.read().replace("\n", " ")


def preprocess_tabfact_data(tabfact_data, tokenizer, csv_dir):
    processed = []
    for csv_file, records in tqdm(tabfact_data.items(), desc="Preprocessing TabFact"):
        statements = records[0]  # list of statements
        labels = records[1]  # list of 0/1 labels

        table_text = load_tab_csv(csv_dir, csv_file)

        for statement, label in zip(statements, labels):
            input_text = (
                f"task: fact_verification {table_text} | statement: {statement}"
            )
            encoding = tokenizer(
                input_text,
                padding="max_length",
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            processed.append(
                {
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0),
                    "target_label": torch.tensor(label, dtype=torch.long),
                }
            )
    return processed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--csv_dir", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    data = load_tabfact_json(args.json_path)
    processed = preprocess_tabfact_data(data, tokenizer, args.csv_dir)
    save_as_pt(processed, args.output_path)


if __name__ == "__main__":
    main()
