import argparse

from tqdm import tqdm
from transformers import T5Tokenizer

from .utils import extract_metadata, linearize_table, load_jsonl, save_as_pt


def preprocess_table_to_text(
    totto_data, tokenizer, max_input_len=512, max_target_len=512, use_metadata=False
):
    processed_data = []

    for example in tqdm(totto_data, desc="Preprocessing table_to_text"):
        table = example["table"]
        sentence = example["sentence_annotations"][0]["final_sentence"]

        linearized = linearize_table(table)
        if use_metadata:
            metadata = extract_metadata(example)
            input_text = f"task: table_to_text {metadata} | {linearized}"
        else:
            input_text = f"task: table_to_text {linearized}"
        target_text = sentence

        input_encoding = tokenizer(
            input_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_input_len,
        )
        target_encoding = tokenizer(
            target_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_target_len,
        )

        processed_data.append(
            {
                "input_ids": input_encoding["input_ids"].squeeze(),
                "attention_mask": input_encoding["attention_mask"].squeeze(),
                "target_ids": target_encoding["input_ids"].squeeze(),
            }
        )

    return processed_data


def preprocess_text_to_table(
    totto_data, tokenizer, max_input_len=512, max_target_len=512, use_metadata=False
):
    processed_data = []

    for example in tqdm(totto_data, desc="Preprocessing text_to_table"):
        table = example["table"]
        sentence = example["sentence_annotations"][0]["final_sentence"]

        linearized = linearize_table(table)

        if use_metadata:
            metadata = extract_metadata(example)
            input_text = f"task: text_to_table {metadata} | {linearized}"
        else:
            input_text = f"task: text_to_table {sentence}"
        target_text = linearized

        input_encoding = tokenizer(
            input_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_input_len,
        )
        target_encoding = tokenizer(
            target_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_target_len,
        )

        processed_data.append(
            {
                "input_ids": input_encoding["input_ids"].squeeze(),
                "attention_mask": input_encoding["attention_mask"].squeeze(),
                "target_ids": target_encoding["input_ids"].squeeze(),
            }
        )

    return processed_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_file", type=str, required=True, help="Path to the ToTTo JSONL file"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory to save the output"
    )
    parser.add_argument("--max_input_len", type=int, default=512)
    parser.add_argument("--max_target_len", type=int, default=512)
    parser.add_argument(
        "--use_metadata", action="store_true", help="Include metadata in input"
    )
    args = parser.parse_args()

    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    totto_data = load_jsonl(args.input_file)

    # Preprocess table-to-text
    table2text = preprocess_table_to_text(
        totto_data,
        tokenizer,
        args.max_input_len,
        args.max_target_len,
        args.use_metadata,
    )
    save_as_pt(table2text, f"{args.output_dir}/processed_totto_table_to_text.pt")

    # Preprocess text-to-table
    text2table = preprocess_text_to_table(
        totto_data,
        tokenizer,
        args.max_input_len,
        args.max_target_len,
        args.use_metadata,
    )
    save_as_pt(text2table, f"{args.output_dir}/processed_totto_text_to_table.pt")


if __name__ == "__main__":
    main()
