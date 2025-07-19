import json
import torch


def load_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_to_pt(data, output_file):
    torch.save(data, output_file)


def linearize_table(table):
    return " | ".join([" ".join([cell["value"] for cell in row]) for row in table])


def extract_highlighted_values(table, highlighted_cells):
    return " ".join([table[r][c]["value"] for r, c in highlighted_cells])


def extract_metadata(example):
    return " | ".join(
        [
            example.get("table_page_title", "").strip(),
            example.get("table_section_title", "").strip(),
            example.get("table_section_text", "").strip(),
        ]
    )


def mask_table_cells(table, mask_probability=0.15):
    import random

    masked_table = []
    for row in table:
        masked_row = []
        for cell in row:
            value = "[MASK]" if random.random() < mask_probability else cell["value"]
            masked_row.append({**cell, "value": value})
        masked_table.append(masked_row)
    return masked_table


def save_as_pt(data, output_file):
    torch.save(data, output_file)
    print(f"Data saved to {output_file}")
