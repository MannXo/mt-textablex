import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AdamW, T5ForConditionalGeneration, T5Tokenizer

import evaluate
from datasets.dataset import (
    ContentSelectionDataset,
    FactVerificationDataset,
    TableReconstructionDataset,
    TableToTextDataset,
)
from utils.train_utils import (
    flatten_dataloaders,
    load_checkpoint,
    save_checkpoint_and_model,
    save_loss_history,
)


class MultiTaskModel(nn.Module):
    def __init__(self, t5_model, tokenizer):
        super(MultiTaskModel, self).__init__()
        # Shared encoder
        self.encoder = t5_model.get_encoder()
        t5_model.resize_token_embeddings(len(tokenizer))

        # Task-specific decoders
        self.table_to_text_decoder = T5ForConditionalGeneration.from_pretrained(
            "t5-base"
        )
        self.fact_verification_classifier = nn.Linear(
            t5_model.config.d_model, 2
        )  # Binary classification head (logits for each statement)
        self.text_to_table_decoder = T5ForConditionalGeneration.from_pretrained(
            "t5-base"
        )
        self.content_selection_decoder = T5ForConditionalGeneration.from_pretrained(
            "t5-base"
        )
        self.structure_reconstruction_decoder = (
            T5ForConditionalGeneration.from_pretrained("t5-base")
        )

    def forward(self, inputs, task):
        encoder_outputs = self.encoder(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        )

        # Table-to-Text task (sequence generation)
        if task == "table_to_text":
            return self.table_to_text_decoder(
                labels=inputs["labels"], encoder_outputs=encoder_outputs
            )

        # Fact Verification task (multiple labels for multiple statements)
        elif task == "fact_verification":
            encoder_hidden_states = encoder_outputs[
                0
            ]  # Shape: (batch_size, seq_len, hidden_size)
            # We extract the hidden state corresponding to the first token (index 0) for classification
            first_token_hidden_state = encoder_hidden_states[
                :, 0, :
            ]  # Shape: (batch_size, hidden_size)
            logits = self.fact_verification_classifier(
                first_token_hidden_state
            )  # Shape: (batch_size, 2)
            return {"logits": logits}

        # Text-to-Table task (sequence generation)
        elif task == "text_to_table":
            return self.text_to_table_decoder(
                labels=inputs["labels"], encoder_outputs=encoder_outputs
            )

        # Content Selection (sequence generation)
        elif task == "content_selection":
            return self.content_selection_decoder(
                labels=inputs["labels"], encoder_outputs=encoder_outputs
            )

        # Table Structure Reconstruction (sequence generation)
        elif task == "structure_reconstruction":
            return self.structure_reconstruction_decoder(
                labels=inputs["labels"], encoder_outputs=encoder_outputs
            )


bleu_metric = evaluate.load("bleu")


def compute_metrics(logits, labels, tokenizer):

    # Tokenize decoded text for BLEU
    decoded_preds = [
        tokenizer.decode(
            pred, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        for pred in logits
    ]
    decoded_labels = [
        tokenizer.decode(
            label, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        for label in labels
    ]

    # Compute BLEU score
    bleu_result = bleu_metric.compute(
        predictions=decoded_preds, references=decoded_labels
    )

    return {"bleu": bleu_result["bleu"]}


def train(
    model,
    dataloaders,
    val_dataloader,
    optimizer,
    task_weights,
    tokenizer,
    num_epochs=4,
    accumulation_steps=4,
    log_interval=100,
    device="cpu",
):
    model.train()
    model = model.to(device)
    task_loss_history = {task: [] for task in dataloaders.keys()}
    bleu_history = []

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        accumulated_loss = 0.0
        batch_counter = 0
        all_batches = flatten_dataloaders(dataloaders)

        for batch_idx, (task, batch) in enumerate(all_batches):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(batch, task)

            if task == "fact_verification":
                logits = outputs["logits"]
                labels = batch["labels"].squeeze()
                loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(logits, labels)
            else:
                loss = outputs.loss

            weighted_loss = task_weights[task] * loss / accumulation_steps
            weighted_loss.backward()

            accumulated_loss += loss.item()
            task_loss_history[task].append(loss.item())
            batch_counter += 1

            if batch_counter % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                accumulated_loss = 0.0

            if batch_idx % log_interval == 0 and batch_idx != 0:
                avg_loss = sum(task_loss_history[task][-log_interval:]) / log_interval
                print(
                    f"Epoch {epoch}, Task {task}, Batch {batch_idx}, Avg Loss: {avg_loss:.4f}"
                )

            torch.cuda.empty_cache()

        if val_dataloader is not None:
            model.eval()
            all_preds, all_labels = [], []
            for batch in val_dataloader:
                with torch.no_grad():
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(batch, task="table_to_text")
                    preds = outputs.logits.argmax(dim=-1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(batch["labels"].cpu().numpy())
            metrics = compute_metrics(all_preds, all_labels, tokenizer)
            print(f"Epoch {epoch}, Eval Metrics: {metrics}")
            bleu_history.append(metrics)
            torch.cuda.empty_cache()

        save_checkpoint_and_model(epoch, model, optimizer, accumulated_loss, tokenizer)
        save_loss_history(
            epoch, task_loss_history, filepath=f"loss_history_epoch_{epoch}.json"
        )

    with open("bleu.txt", "w") as f:
        for items in bleu_history:
            f.write("%s\n" % items)
        print("Metrics written successfully")

    return task_loss_history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--checkpoint_path", type=str, default=None)
    args = parser.parse_args()

    tokenizer = T5Tokenizer.from_pretrained("mtl_t5_tokenizer")
    t5_model = T5ForConditionalGeneration.from_pretrained("t5-base")
    model = MultiTaskModel(t5_model, tokenizer)

    dataloaders = {
        "table_to_text": DataLoader(
            TableToTextDataset("processed/processed_totto_table_to_text.pt"),
            batch_size=args.batch_size,
            shuffle=True,
        ),
        "text_to_table": DataLoader(
            TableToTextDataset("processed/processed_totto_text_to_table.pt"),
            batch_size=args.batch_size,
            shuffle=True,
        ),
        "fact_verification": DataLoader(
            FactVerificationDataset("processed/processed_tabfact.pt"),
            batch_size=args.batch_size,
            shuffle=True,
        ),
        "structure_reconstruction": DataLoader(
            TableReconstructionDataset(
                "processed/processed_totto_table_reconstruction.pt"
            ),
            batch_size=args.batch_size,
            shuffle=True,
        ),
        "content_selection": DataLoader(
            ContentSelectionDataset("processed/processed_totto_content_selection.pt"),
            batch_size=args.batch_size,
            shuffle=True,
        ),
    }

    val_dataloader = DataLoader(
        TableToTextDataset("processed/processed_totto_dev_table_to_text.pt"),
        batch_size=args.batch_size,
    )

    optimizer = AdamW(model.parameters(), lr=5e-5)
    task_weights = {
        "table_to_text": 0.8,
        "fact_verification": 0.6,
        "text_to_table": 0.6,
        "content_selection": 0.4,
        "structure_reconstruction": 0.4,
    }

    if args.checkpoint_path:
        _, model, optimizer, _ = load_checkpoint(
            args.checkpoint_path, model, optimizer, args.device
        )

    train(
        model=model,
        dataloaders=dataloaders,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        task_weights=task_weights,
        tokenizer=tokenizer,
        num_epochs=args.num_epochs,
        accumulation_steps=args.accumulation_steps,
        device=args.device,
    )


if __name__ == "__main__":
    main()
