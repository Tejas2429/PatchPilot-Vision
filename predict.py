"""Predict the CIFAR-10 class of one image with a saved fine-tuned model."""

import argparse

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an image file")
    parser.add_argument("--model-dir", default="outputs/best_model")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        raise SystemExit("top-k must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    model = AutoModelForImageClassification.from_pretrained(args.model_dir).to(device).eval()
    with Image.open(args.image) as image:
        inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]
    k = min(args.top_k, probabilities.numel())
    scores, indices = probabilities.topk(k)
    for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist()):
        label = model.config.id2label.get(str(index), model.config.id2label.get(index, str(index)))
        print(f"{label}\t{score:.4f}")


if __name__ == "__main__":
    main()
