# PatchPilot Vision

## Problem statement

Build an image classifier that maps a 32×32 RGB image to one of ten object classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, or truck. The starter uses CIFAR-10 so the task, labels, data split, and evaluation are reproducible. For a real product, replace this benchmark with representative, licensed images from the intended domain and its actual class names.

The goal is to learn a useful transfer-learning baseline, measure it honestly on held-out data, and make single-image prediction straightforward. No accuracy is claimed until this project is trained and evaluated locally.

## Flow

1. Load the public CIFAR-10 training split from Hugging Face Datasets.
2. Make a stratified 90/10 train/validation split; leave the official 10,000-image test split untouched until the end.
3. Resize and normalize images with the checkpoint's ImageNet statistics; use light random crop and horizontal-flip augmentation for training.
4. Fine-tune the pretrained DeiT-Tiny image transformer with a new 10-class head, AdamW, a warm-up/cosine learning-rate schedule, layer-wise learning-rate decay, mixed precision on CUDA, validation-based best-checkpoint selection, and early stopping.
5. Regularize with label smoothing, weight decay, dropout, random-resized crops, flips, RandAugment, random erasing, and gradient clipping.
6. Report accuracy, macro and weighted F1, per-class F1, precision/recall, and a confusion matrix on the official test split; save the model plus metrics.
7. Run inference on an image file with the saved model.

The DeiT path is represented as four stages: RGB preprocessing; patch projection plus positional and class-token embeddings; stacked self-attention/MLP encoder blocks with residual connections and layer normalization; and the 10-class output head. The pretrained backbone supplies those transformer stages, while this project changes the output head and fine-tunes the network.

## Model and data choices

- **Backbone:** [`facebook/deit-tiny-patch16-224`](https://huggingface.co/facebook/deit-tiny-patch16-224), a 5M-parameter DeiT checkpoint pretrained on ImageNet-1k. Its model card reports 72.2% ImageNet top-1 accuracy; that is a published result on ImageNet, not a result on CIFAR-10 or from this run. Tiny is a practical starting point for limited GPU memory; DeiT-Small (22M parameters) is a follow-up to compare if more compute is available.
- **Task-specific reference:** [`pfpdostudent/deit-tiny-cifar10-lab`](https://huggingface.co/pfpdostudent/deit-tiny-cifar10-lab) reports 93.15% validation and 94.35% test accuracy on CIFAR-10. Those are the model author's reported results, not independently reproduced here; use it as a comparison candidate and keep an untouched evaluation split for your own run.
- **Dataset:** [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10), with 50,000 train and 10,000 test examples. Its Hub card currently lists the license as unknown, so verify data rights before redistribution or commercial use. The related [Kaggle CIFAR-10 competition](https://www.kaggle.com/competitions/cifar10-image-classification) is useful for alternate competition-format files; this starter loads the Hub dataset directly.
- **Implementation reference:** Hugging Face's [image-classification guide](https://huggingface.co/docs/transformers/en/tasks/image_classification) and the [Transformers image-classification example on GitHub](https://github.com/huggingface/transformers/tree/main/examples/pytorch/image-classification) use the same pretrained-model fine-tuning pattern. This project keeps the training loop small and standalone.

## Suggestions for a stronger application model

- Replace CIFAR-10 with images that match the deployment camera, lighting, background, and class balance; split by person/site/device when those groups could otherwise leak across splits.
- Track per-class recall and inspect a confusion matrix, especially when some mistakes are more costly than others.
- Compare DeiT-Tiny with DeiT-Small and a pretrained CNN baseline using the same split and augmentation; select by held-out performance and latency, not model name.
- Add class-balanced sampling only if the target dataset is imbalanced, and calibrate confidence on a validation set before using thresholds.
- For larger images, adjust crop size and batch size to the available accelerator. For small custom datasets, freeze the backbone for a short warm-up, then unfreeze with a lower backbone learning rate.

## Run

Python 3.10 or newer is recommended. Install PyTorch for your hardware using the [official selector](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
python train.py --epochs 8 --batch-size 32
python predict.py path/to/image.jpg --model-dir outputs/best_model
python -m unittest discover -s tests -v
```

The first training run downloads the dataset and pretrained checkpoint. Training can run on CPU, but a CUDA GPU is recommended. Outputs are written to `outputs/` (ignored by Git): best model, test metrics, and epoch history. Reduce batch size if accelerator memory is limited. For a quick smoke run, use `--max-train-samples 256 --max-val-samples 100 --max-test-samples 100 --epochs 1 --batch-size 8`; its test metrics describe only the selected test subset, not CIFAR-10 as a whole.

The local CPU smoke run in this workspace used 512 training images for 3 epochs and a 100-image test subset. It scored 7% accuracy and 4.65% macro F1; this is a pipeline smoke result, not a usable model-quality result. Train on the full 45,000-image training split and evaluate all 10,000 test images on a GPU before making accuracy claims.

## Interactive frontend

Launch the PatchPilot Vision workbench with:

```bash
streamlit run app.py
```

It provides image upload, model selection, top-k scores, a transformer-stage overview, and visible benchmark notes. The CIFAR-10 tuned Hub checkpoint is the recommended demo model; its 94.35% score is author-reported. The local smoke checkpoint is clearly identified as low-quality. The app supports only the ten CIFAR-10 labels.

To use a Kaggle CSV/submission dataset or a folder dataset, adapt the dataset-loading section of `train.py` to map each image and label to the same `image` / integer-label interface. Do not use Kaggle competition test labels for validation.
