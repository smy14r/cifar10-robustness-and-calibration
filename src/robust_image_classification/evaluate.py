import hashlib
import io
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from robust_image_classification.model import CifarResNet18
from robust_image_classification.train import TrainingConfig, select_device

LOGGER = logging.getLogger(__name__)


def collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device, *, phase: str = "Clean test"
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_batches, label_batches = [], []
    count, correct = 0, 0
    interval = max(1, len(loader) // 10)
    with torch.inference_mode():
        for batch, (images, labels) in enumerate(loader, start=1):
            logits = model(images.to(device)).cpu()
            labels = labels.cpu()
            if logits.ndim != 2 or logits.shape != (labels.numel(), 10):
                raise ValueError("Expected one ten-class logit vector per CIFAR-10 example.")
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Non-finite evaluation logits; no results will be saved.")
            logits_batches.append(logits)
            label_batches.append(labels)
            count += labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            if batch == 1 or batch == len(loader) or batch % interval == 0:
                LOGGER.info(
                    "%s: batch %d/%d | %d examples | accuracy %.2f%%",
                    phase,
                    batch,
                    len(loader),
                    count,
                    100 * correct / count,
                )
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    return torch.cat(logits_batches), torch.cat(label_batches)


def load_selected_checkpoint(checkpoint_file: Path) -> tuple[dict, str]:
    checkpoint_bytes = checkpoint_file.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    required = {"model", "protocol", "epoch", "validation_accuracy"}
    if not isinstance(checkpoint, dict) or not required <= checkpoint.keys():
        raise ValueError("Use the validation-selected best.pt checkpoint, not last.pt.")
    protocol = checkpoint["protocol"]
    if protocol["dataset"] != "CIFAR10" or protocol["model"] != "CifarResNet18-v1":
        raise ValueError("Expected a real CIFAR-10 baseline checkpoint, not a synthetic run.")
    config = TrainingConfig(**protocol["config"])
    if type(checkpoint["epoch"]) is not int or not 1 <= checkpoint["epoch"] <= config.epochs:
        raise ValueError("Checkpoint epoch is incompatible with its training configuration.")
    selection_accuracy = checkpoint["validation_accuracy"]
    if type(selection_accuracy) not in (int, float) or not np.isfinite(selection_accuracy):
        raise ValueError("Checkpoint selection accuracy must be finite.")
    if not 0 <= selection_accuracy <= 1:
        raise ValueError("Checkpoint selection accuracy must be in [0, 1].")
    return checkpoint, hashlib.sha256(checkpoint_bytes).hexdigest()


def evaluate_clean_checkpoint(
    checkpoint_file: Path,
    *,
    data_dir: Path,
    output_dir: Path,
    batch_size: int = 256,
    num_workers: int = 2,
    device_name: str = "auto",
) -> dict:
    for name, value, minimum in (("batch_size", batch_size, 1), ("num_workers", num_workers, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Evaluation output is nonempty; retain it or choose a new directory.")
    checkpoint, checkpoint_sha256 = load_selected_checkpoint(checkpoint_file)
    protocol = checkpoint["protocol"]
    device = select_device(device_name)
    model = CifarResNet18().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    LOGGER.info(
        "Loaded selected checkpoint from epoch %d; no training will run.", checkpoint["epoch"]
    )
    dataset = CIFAR10(data_dir, train=False, download=True, transform=transforms.ToTensor())
    if len(dataset) != 10_000:
        raise ValueError("Clean CIFAR-10 evaluation requires all 10,000 test examples.")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    started = time.perf_counter()
    logits, labels = collect_predictions(model, loader, device)
    count = labels.numel()
    if count != 10_000:
        raise ValueError(f"Incomplete test evaluation: received {count}/10000 examples.")
    predicted_labels = logits.argmax(1)
    loss = nn.functional.cross_entropy(logits, labels)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite test loss; no results will be saved.")
    metrics = {
        "dataset": "CIFAR10",
        "split": "test",
        "num_examples": count,
        "accuracy": (predicted_labels == labels).sum().item() / count,
        "cross_entropy": loss.item(),
        "checkpoint_epoch": checkpoint["epoch"],
        "validation_accuracy_at_selection": checkpoint["validation_accuracy"],
        "checkpoint_sha256": checkpoint_sha256,
        "protocol": protocol,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "evaluation_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_file = output_dir / "predictions.npz"
    metrics_file = output_dir / "metrics.json"
    predictions_tmp = predictions_file.with_suffix(".npz.tmp")
    metrics_tmp = metrics_file.with_suffix(".json.tmp")
    try:
        with predictions_tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                indices=np.arange(count),
                logits=logits.numpy(),
                labels=labels.numpy(),
                predicted_labels=predicted_labels.numpy(),
            )
        metrics_tmp.write_text(json.dumps(metrics, indent=2) + "\n")
        predictions_tmp.replace(predictions_file)
        metrics_tmp.replace(metrics_file)
    finally:
        predictions_tmp.unlink(missing_ok=True)
        metrics_tmp.unlink(missing_ok=True)
    LOGGER.info(
        "Clean test complete: %.2f%% accuracy; results saved to %s.",
        100 * metrics["accuracy"],
        output_dir,
    )
    return metrics
