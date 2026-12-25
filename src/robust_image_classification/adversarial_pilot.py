import hashlib
import json
import logging
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader

from robust_image_classification.adversarial import PGDConfig, pgd_linf
from robust_image_classification.data import load_or_create_split, make_loaders
from robust_image_classification.model import CifarResNet18
from robust_image_classification.train import (
    TrainingConfig,
    environment_metadata,
    run_epoch,
    select_device,
)

LOGGER = logging.getLogger(__name__)


def run_adversarial_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: SGD,
    config: PGDConfig,
    generator: torch.Generator,
) -> dict:
    model.train()
    started = time.perf_counter()
    loss_sum, correct, count, maximum = 0.0, 0, 0, 0.0
    total_batches = len(loader)
    interval = max(1, total_batches // 10)
    with torch.enable_grad():
        for batch, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            try:
                attacked, _ = pgd_linf(model, images, labels, config, generator=generator)
            finally:
                # The attack freezes BatchNorm statistics; the optimizer pass must train.
                model.train()
            maximum = max(maximum, (attacked - images).abs().max().item())
            logits = model(attacked.detach())
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite adversarial-training loss; pilot aborted.")
            loss.backward()
            optimizer.step()
            count += labels.numel()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            if batch == 1 or batch == total_batches or batch % interval == 0:
                elapsed = time.perf_counter() - started
                LOGGER.info(
                    "PGD training pilot: batch %d/%d | %d examples | elapsed %.1fs | "
                    "estimated remaining %.1fs",
                    batch,
                    total_batches,
                    count,
                    elapsed,
                    elapsed / batch * (total_batches - batch),
                )
    if count == 0:
        raise ValueError("Cannot time adversarial training on an empty dataset.")
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "num_examples": count,
        "max_linf": maximum,
        "seconds": time.perf_counter() - started,
    }


def run_adversarial_pilot(
    config: TrainingConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    split_file: Path,
    device_name: str = "auto",
    smoke_test: bool = False,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Pilot output is nonempty; use a fresh output directory.")
    device = select_device(device_name)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    loader_generator = torch.Generator().manual_seed(config.seed)
    training_loader, validation_loader = make_loaders(
        data_dir,
        split_file,
        batch_size=config.batch_size,
        split_seed=config.split_seed,
        num_workers=config.num_workers,
        generator=loader_generator,
        smoke_test=smoke_test,
    )
    model = CifarResNet18().to(device)
    optimizer = SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    attack = PGDConfig(steps=10, seed=config.seed)
    attack_generator = torch.Generator(
        device=device if device.type == "cuda" else "cpu"
    ).manual_seed(config.seed)
    environment = environment_metadata(device, split_file, False)
    training = run_adversarial_epoch(
        model, training_loader, device, optimizer, attack, attack_generator
    )
    started = time.perf_counter()
    validation_loss, validation_accuracy = run_epoch(model, validation_loader, device, None)
    validation_seconds = time.perf_counter() - started
    measured = training["seconds"] + validation_seconds
    summary = {
        "scope": "adversarial_training_timing_pilot",
        "dataset": "FakeData" if smoke_test else "CIFAR10",
        "smoke_test": smoke_test,
        "completed_epochs": 1,
        "planned_epochs": config.epochs,
        "training": training,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_examples": 16 if smoke_test else 5000,
        "validation_seconds": validation_seconds,
        "training_and_validation_seconds": measured,
        "projected_training_and_validation_seconds": (
            None if smoke_test else measured * config.epochs
        ),
        "projection_note": (
            "One first-epoch estimate, including warm-up; not a runtime guarantee. "
            "Excludes setup, downloads, checkpoint I/O and repeated session startup."
        ),
        "model_weights_saved": False,
        "final_benchmark": False,
    }
    protocol = {
        "config": asdict(config),
        "dataset": summary["dataset"],
        "split_sha256": hashlib.sha256(split_file.read_bytes()).hexdigest(),
        "model": "CifarResNet18-v1",
        "training_method": {
            "name": "pgd10-training-timing-pilot",
            "attack": asdict(attack),
            "augmentation": "standard",
            "loss": "cross_entropy_on_adversarial_images",
            "candidate_selection": "retain failures across observed iterates",
            "attack_model_mode": "eval",
            "optimizer_model_mode": "train",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("pilot-summary.json", summary),
        ("config.json", protocol),
        ("environment.json", environment),
    ):
        (output_dir / name).write_text(json.dumps(payload, indent=2) + "\n")
    (output_dir / "split.json").write_bytes(split_file.read_bytes())
    LOGGER.info("One pilot epoch completed. Weights discarded; no final robustness result.")
    return summary


def export_adversarial_pilot(output_dir: Path, destination: Path) -> Path:
    files = [
        output_dir / name
        for name in ("pilot-summary.json", "config.json", "environment.json", "split.json")
    ]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete adversarial pilot: " + ", ".join(missing))
    summary = json.loads(files[0].read_text())
    protocol = json.loads(files[1].read_text())
    training = summary["training"]
    config = TrainingConfig(**protocol["config"])
    if (
        summary["scope"] != "adversarial_training_timing_pilot"
        or summary["dataset"] != "CIFAR10"
        or summary["smoke_test"]
        or summary["completed_epochs"] != 1
        or summary["planned_epochs"] != 200
        or summary["model_weights_saved"]
        or summary["final_benchmark"]
        or config != TrainingConfig()
        or protocol["dataset"] != "CIFAR10"
        or protocol["model"] != "CifarResNet18-v1"
        or protocol["training_method"]["attack"] != asdict(PGDConfig(steps=10))
        or hashlib.sha256(files[3].read_bytes()).hexdigest() != protocol["split_sha256"]
        or training["num_examples"] != 45000
        or summary["validation_examples"] != 5000
    ):
        raise ValueError("Export requires the real, complete one-epoch PGD10 timing pilot.")
    load_or_create_split(files[3], dataset="CIFAR10", size=50000, train_size=45000, seed=42)
    seconds = summary["training_and_validation_seconds"]
    if (
        not all(
            math.isfinite(value) and value > 0
            for value in (training["seconds"], summary["validation_seconds"], seconds)
        )
        or not math.isclose(seconds, training["seconds"] + summary["validation_seconds"])
        or not math.isclose(summary["projected_training_and_validation_seconds"], seconds * 200)
        or not all(
            math.isfinite(value) and value >= 0
            for value in (training["loss"], summary["validation_loss"])
        )
        or not all(
            math.isfinite(value) and 0 <= value <= 1
            for value in (training["accuracy"], summary["validation_accuracy"])
        )
        or not math.isfinite(training["max_linf"])
        or not 0 <= training["max_linf"] <= 8 / 255 + 1e-6
    ):
        raise ValueError("Pilot metrics, timing projection or perturbation bound are inconsistent.")
    temporary = destination.with_suffix(".zip.tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=f"adversarial-training-pilot/{path.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
