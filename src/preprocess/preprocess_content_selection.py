from transformers import T5Tokenizer
from tqdm import tqdm
from .utils import load_jsonl, linearize_table, extract_highlighted_values, save_as_pt
import argparse


def preprocess_content_selection(data, tokenizer):
    processed = []
    for example in tqdm(data, desc="Content Selection Preprocessing"):
        table = example["table"]
        highlighted_cells = example["highlighted_cells"]

        input_text = f"task: content_selection {linearize_table(table)}"
        target_text = extract_highlighted_values(table, highlighted_cells)

        input_enc = tokenizer(
            input_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512,
        )
        target_enc = tokenizer(
            target_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512,
        )

        processed.append(
            {
                "input_ids": input_enc["input_ids"].squeeze(0),
                "attention_mask": input_enc["attention_mask"].squeeze(0),
                "target_ids": target_enc["input_ids"].squeeze(0),
            }
        )
    return processed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to .jsonl ToTTo data")
    parser.add_argument("--output", required=True, help="Path to save .pt file")
    args = parser.parse_args()

    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    data = load_jsonl(args.input)
    processed = preprocess_content_selection(data, tokenizer)
    save_as_pt(processed, args.output)


if __name__ == "__main__":
    main()
