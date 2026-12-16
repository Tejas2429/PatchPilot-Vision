"""Fine-tune a pretrained DeiT-Tiny model on CIFAR-10."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_ID = "facebook/deit-tiny-patch16-224"
DATASET_ID = "uoft-cs/cifar10"
LABELS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class ImageSplit(Dataset):
    def __init__(self, split, transform):
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        row = self.split[index]
        image = row.get("img", row.get("image"))
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("RGB")
        return {
            "pixel_values": self.transform(image),
            "labels": int(row["label"]),
        }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face image-classification checkpoint")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention-dropout", type=float, default=0.1)
    parser.add_argument("--layerwise-decay", type=float, default=0.8)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for quick smoke runs")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap for quick smoke runs")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap; metrics then describe a subset only")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_transforms(processor):
    mean = processor.image_mean
    std = processor.image_std
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_transform, eval_transform


def calculate_metrics(all_labels, all_predictions, loss=0.0):
    labels = list(range(len(LABELS)))
    per_class_f1 = f1_score(all_labels, all_predictions, labels=labels, average=None, zero_division=0)
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(all_labels, all_predictions)),
        "macro_f1": float(f1_score(all_labels, all_predictions, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(all_labels, all_predictions, labels=labels, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(all_labels, all_predictions, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(all_labels, all_predictions, labels=labels, average="macro", zero_division=0)),
        "per_class_f1": {name: float(score) for name, score in zip(LABELS, per_class_f1)},
        "confusion_matrix": confusion_matrix(all_labels, all_predictions, labels=labels).tolist(),
    }


def evaluate(model, loader, device):
    model.eval()
    all_predictions, all_labels = [], []
    total_loss, total = 0.0, 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(pixel_values=pixel_values, labels=labels)
            total_loss += outputs.loss.item() * labels.size(0)
            total += labels.size(0)
            all_predictions.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return calculate_metrics(all_labels, all_predictions, total_loss / max(total, 1))


def transformer_stages(model):
    """Summarize the loaded ViT stages from its model config and parameter names."""
    config = model.config
    layer_ids = []
    for name, _ in model.named_parameters():
        match = re.search(r"encoder\.layer\.(\d+)", name)
        if match:
            layer_ids.append(int(match.group(1)))
    return {
        "patch_projection": f"{getattr(config, 'patch_size', 'unknown')}x{getattr(config, 'patch_size', 'unknown')} patches",
        "embedding_width": getattr(config, "hidden_size", None),
        "encoder_blocks": max(layer_ids) + 1 if layer_ids else getattr(config, "num_hidden_layers", None),
        "attention_heads": getattr(config, "num_attention_heads", None),
        "stages": [
            "RGB resize and normalization",
            "patch projection and positional embeddings with class token",
            "multi-head self-attention and MLP encoder blocks with residual paths and layer normalization",
            "10-class linear classification head",
        ],
    }


def make_optimizer(model, args, stage_info):
    layer_count = stage_info["encoder_blocks"] or 1
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = re.search(r"encoder\.layer\.(\d+)", name)
        if match:
            depth = int(match.group(1))
            lr = args.learning_rate * (args.layerwise_decay ** (layer_count - 1 - depth))
        elif "classifier" in name or "head" in name:
            lr = args.learning_rate * 5.0
        else:
            lr = args.learning_rate * (args.layerwise_decay ** layer_count)
        no_decay = name.endswith(".bias") or "layernorm" in name.lower() or "layer_norm" in name.lower()
        weight_decay = 0.0 if no_decay else args.weight_decay
        key = (lr, weight_decay)
        groups.setdefault(key, []).append(parameter)
    return torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()],
        lr=args.learning_rate,
    )


def maybe_limit(split, limit, seed):
    if limit is None or limit >= len(split):
        return split
    if limit < 1:
        raise ValueError("sample limits must be positive")
    return split.shuffle(seed=seed).select(range(limit))


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.validation_size < 1:
        raise SystemExit("epochs and batch-size must be positive; validation-size must be between 0 and 1")
    if not 0 <= args.label_smoothing < 1 or not 0 <= args.dropout < 1 or not 0 <= args.attention_dropout < 1:
        raise SystemExit("label smoothing and dropout values must be in [0, 1)")
    if not 0 < args.layerwise_decay <= 1 or not 0 <= args.warmup_ratio < 1:
        raise SystemExit("layerwise-decay must be in (0, 1], warmup-ratio in [0, 1)")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    from datasets import load_dataset

    processor = AutoImageProcessor.from_pretrained(args.model)
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(args.model)
    config.num_labels = len(LABELS)
    config.id2label = {i: name for i, name in enumerate(LABELS)}
    config.label2id = {name: i for i, name in enumerate(LABELS)}
    if hasattr(config, "hidden_dropout_prob"):
        config.hidden_dropout_prob = args.dropout
    if hasattr(config, "attention_probs_dropout_prob"):
        config.attention_probs_dropout_prob = args.attention_dropout
    model = AutoModelForImageClassification.from_pretrained(
        args.model,
        config=config,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    stage_info = transformer_stages(model)
    print("Transformer stages:", json.dumps(stage_info))

    dataset = load_dataset(DATASET_ID)
    splits = dataset["train"].train_test_split(
        test_size=args.validation_size,
        seed=args.seed,
        stratify_by_column="label",
    )
    train_split = maybe_limit(splits["train"], args.max_train_samples, args.seed)
    val_split = maybe_limit(splits["test"], args.max_val_samples, args.seed + 1)
    test_split = maybe_limit(dataset["test"], args.max_test_samples, args.seed + 2)
    train_transform, eval_transform = make_transforms(processor)
    train_loader = DataLoader(
        ImageSplit(train_split, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        ImageSplit(val_split, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        ImageSplit(test_split, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    optimizer = make_optimizer(model, args, stage_info)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_scale(step):
        if warmup_steps and step < warmup_steps:
            return max(1e-3, step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    output_dir = args.output_dir
    best_dir = output_dir / "best_model"
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_loss = float("inf")
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in progress:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = torch.nn.functional.cross_entropy(
                    outputs.logits,
                    labels,
                    label_smoothing=args.label_smoothing,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            progress.set_postfix(loss=f"{running_loss / max(seen, 1):.4f}")

        val_metrics = evaluate(model, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "learning_rate_head": optimizer.param_groups[-1]["lr"],
        }
        history.append(record)
        print(json.dumps(record))
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            stale_epochs = 0
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Stopping after {args.patience} epochs without validation-loss improvement.")
                break

    best_model = AutoModelForImageClassification.from_pretrained(best_dir).to(device)
    test_metrics = evaluate(best_model, test_loader, device)
    result = {
        "dataset": DATASET_ID,
        "model": args.model,
        "split": "official CIFAR-10 test split, subset" if len(test_split) != len(dataset["test"]) else "official CIFAR-10 test split, full",
        "num_train_examples": len(train_split),
        "num_validation_examples": len(val_split),
        "num_test_examples": len(test_split),
        "test_is_full_official_split": len(test_split) == len(dataset["test"]),
        "transformer_stages": stage_info,
        "regularization": {
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "dropout": args.dropout,
            "attention_dropout": args.attention_dropout,
            "random_resized_crop": True,
            "randaugment": True,
            "random_erasing_probability": 0.15,
            "gradient_clip_norm": 1.0,
            "layerwise_learning_rate_decay": args.layerwise_decay,
        },
        **test_metrics,
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    print("Final test metrics:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
