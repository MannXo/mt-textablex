import os
import torch
import json
import evaluate


def save_checkpoint_and_model(
    epoch, model, optimizer, loss, tokenizer, save_dir="model_checkpoints"
):
    os.makedirs(save_dir, exist_ok=True)

    # Save checkpoint
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pth"))

    model_path = os.path.join(save_dir, f"model_epoch_{epoch}.pt")
    torch.save(model, model_path)


def load_checkpoint(checkpoint_path, model, optimizer, device):
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        loss = checkpoint["loss"]
        model.to(device)
        print(f"Checkpoint loaded from epoch {epoch}, with loss {loss:.4f}")
        return epoch, model, optimizer, loss
    else:
        print("No checkpoint found!")
        return 0, model, optimizer, None


bleu_metric = evaluate.load("bleu")


def compute_metrics(logits, labels, tokenizer):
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
    bleu_result = bleu_metric.compute(
        predictions=decoded_preds, references=decoded_labels
    )
    return {"bleu": bleu_result["bleu"]}


def flatten_dataloaders(dataloaders):
    all_batches = []
    for task, dataloader in dataloaders.items():
        for batch in dataloader:
            all_batches.append((task, batch))
    return all_batches


def save_loss_history(epoch, task_loss_history, filepath="loss_history.json"):
    with open(filepath, "w") as f:
        json.dump({"epoch": epoch, "losses": task_loss_history}, f)
