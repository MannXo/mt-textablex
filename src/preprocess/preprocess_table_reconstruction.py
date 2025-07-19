import argparse

from tqdm import tqdm
from transformers import T5Tokenizer

from .utils import linearize_table, load_jsonl, mask_table_cells, save_as_pt


def preprocess_table_reconstruction(data, tokenizer, max_length=512, mask_prob=0.15):
    processed = []
    for example in tqdm(data, desc="Preprocessing table reconstruction"):
        original_table = example["table"]
        masked_table = mask_table_cells(original_table, mask_probability=mask_prob)

        input_text = f"task: table_reconstruction {linearize_table(masked_table)}"
        target_text = linearize_table(original_table)

        input_enc = tokenizer(
            input_text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        target_enc = tokenizer(
            target_text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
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
    parser.add_argument("--input", required=True, help="Path to ToTTo .jsonl file")
    parser.add_argument("--output", required=True, help="Path to save .pt file")
    parser.add_argument("--tokenizer", default="t5-base", help="Tokenizer name or path")
    parser.add_argument(
        "--mask_prob", type=float, default=0.15, help="Masking probability for cells"
    )
    args = parser.parse_args()

    data = load_jsonl(args.input)
    tokenizer = T5Tokenizer.from_pretrained(args.tokenizer)

    # Add special token [MASK] if needed
    if "[MASK]" not in tokenizer.get_vocab():
        tokenizer.add_tokens(["[MASK]"])

    processed = preprocess_table_reconstruction(
        data, tokenizer, mask_prob=args.mask_prob
    )
    save_as_pt(processed, args.output)


if __name__ == "__main__":
    main()
