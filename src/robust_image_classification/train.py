import argparse
import csv
import hashlib
import json
import logging
import platform
import random
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from robust_image_classification.data import Augmentation, augmix_protocol, make_loaders
from robust_image_classification.model import CifarResNet18

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 200
    batch_size: int = 128
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    seed: int = 0
    split_seed: int = 42
    num_workers: int = 2

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "seed", "split_seed", "num_workers"):
            value = getattr(self, name)
            minimum = 1 if name in ("epochs", "batch_size") else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name in ("learning_rate", "momentum", "weight_decay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if self.learning_rate <= 0 or not 0 <= self.momentum < 1 or self.weight_decay < 0:
            raise ValueError("Require learning_rate > 0, 0 <= momentum < 1, weight_decay >= 0.")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Enable a GPU runtime or choose another device.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable on this machine.")
    return torch.device(requested)


def run_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device, optimizer: SGD | None
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    phase = "training" if training else "validation"
    total_batches = len(loader)
    log_interval = max(1, total_batches // 10)
    started = time.perf_counter()
    LOGGER.info("%s: starting %d batches", phase, total_batches)
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss encountered; training cannot continue.")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            count += labels.numel()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            if batch == 1 or batch == total_batches or batch % log_interval == 0:
                elapsed = time.perf_counter() - started
                remaining = elapsed / batch * (total_batches - batch)
                LOGGER.info(
                    "%s: batch %d/%d (%.1f%%) | %d samples processed | "
                    "elapsed %.1fs | estimated remaining %.1fs | loss %.4f | accuracy %.2f%%",
                    phase,
                    batch,
                    total_batches,
                    100 * batch / total_batches,
                    count,
                    elapsed,
                    remaining,
                    loss_sum / count,
                    100 * correct / count,
                )
    if count == 0:
        raise ValueError("Cannot measure an empty dataset.")
    return loss_sum / count, correct / count


def save_checkpoint(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def rng_state(generator: torch.Generator, device: torch.device) -> dict:
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (
            numpy_state[0],
            numpy_state[1].tolist(),
            numpy_state[2],
            numpy_state[3],
            numpy_state[4],
        ),
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
        "device": str(device),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, generator: torch.Generator, device: torch.device) -> None:
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if state["device"] != str(device):
        LOGGER.warning("Resuming on a different device; continuation will not be bit-exact.")
    elif device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    elif device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def write_history(history: list[dict], output_dir: Path) -> None:
    temporary = output_dir / "history.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(output_dir / "history.csv")


def save_best_checkpoint(checkpoint: dict, path: Path) -> None:
    save_checkpoint(
        {
            "model": checkpoint["model"],
            "protocol": checkpoint["protocol"],
            "epoch": checkpoint["best_epoch"],
            "validation_accuracy": checkpoint["best_accuracy"],
        },
        path,
    )


def resume_training(
    path: Path,
    protocol: dict,
    model: nn.Module,
    optimizer: SGD,
    scheduler: CosineAnnealingLR,
    generator: torch.Generator,
    device: torch.device,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["protocol"] != protocol:
        raise ValueError("Checkpoint configuration or split differs from this run.")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng(checkpoint["rng"], generator, device)
    write_history(checkpoint["history"], path.parent)
    best_path = path.parent / "best.pt"
    if checkpoint["best_epoch"] == checkpoint["epoch"]:
        save_best_checkpoint(checkpoint, best_path)
    elif not best_path.is_file():
        raise FileNotFoundError("Missing best.pt; retain the entire run directory to resume.")
    return checkpoint


def environment_metadata(
    device: torch.device, split_file: Path, resume: bool
) -> dict[str, str | bool]:
    if device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        hardware = "Apple GPU (MPS)"
    else:
        hardware = platform.machine()
    return {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "matplotlib": version("matplotlib"),
        "platform": platform.platform(),
        "device": str(device),
        "hardware": hardware,
        "split_file": str(split_file.resolve()),
        "resumed": resume,
    }


def train_baseline(
    config: TrainingConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    split_file: Path,
    device_name: str = "auto",
    smoke_test: bool = False,
    resume: bool = False,
    augmentation: Augmentation = "standard",
) -> None:
    LOGGER.info("Selecting device: %s", device_name)
    device = select_device(device_name)
    last_path = output_dir / "last.pt"
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"No resumable checkpoint found: {last_path}")
    if not resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty. Choose a new run or use --resume.")
    LOGGER.info("Initializing random states on %s", device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(config.seed)
    LOGGER.info("Preparing %s data and fixed split", "synthetic" if smoke_test else "CIFAR-10")
    training_loader, validation_loader = make_loaders(
        data_dir,
        split_file,
        batch_size=config.batch_size,
        split_seed=config.split_seed,
        num_workers=config.num_workers,
        generator=generator,
        smoke_test=smoke_test,
        augmentation=augmentation,
    )
    LOGGER.info(
        "Data ready: %d training batches and %d validation batches",
        len(training_loader),
        len(validation_loader),
    )
    protocol = {
        "config": asdict(config),
        "dataset": "FakeData" if smoke_test else "CIFAR10",
        "split_sha256": hashlib.sha256(split_file.read_bytes()).hexdigest(),
        "model": "CifarResNet18-v1",
    }
    if augmentation == "augmix":
        protocol["training_method"] = augmix_protocol()
    LOGGER.info("Initializing CIFAR ResNet-18 on %s", device)
    model = CifarResNet18().to(device)
    LOGGER.info("Model ready")
    optimizer = SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    history: list[dict] = []
    start_epoch, best_accuracy, best_epoch = 0, -1.0, 0
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        checkpoint = resume_training(
            last_path, protocol, model, optimizer, scheduler, generator, device
        )
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"]
        best_accuracy, best_epoch = checkpoint["best_accuracy"], checkpoint["best_epoch"]
        LOGGER.info("Resuming after epoch %d.", start_epoch)
    else:
        (output_dir / "config.json").write_text(json.dumps(protocol, indent=2) + "\n")

    environment = environment_metadata(device, split_file, resume)
    (output_dir / f"environment-{start_epoch:03d}.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )
    LOGGER.info("Device: %s. Dataset: %s.", device, protocol["dataset"])
    if smoke_test:
        LOGGER.warning("Synthetic smoke test only: these metrics are NOT CIFAR-10 results.")
    if start_epoch >= config.epochs:
        LOGGER.info("All %d configured epochs are already complete.", config.epochs)
    for epoch in range(start_epoch + 1, config.epochs + 1):
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        LOGGER.info(
            "Epoch %d/%d starting | learning rate %.6f", epoch, config.epochs, learning_rate
        )
        training_loss, training_accuracy = run_epoch(model, training_loader, device, optimizer)
        validation_loss, validation_accuracy = run_epoch(model, validation_loader, device, None)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "training_loss": training_loss,
                "training_accuracy": training_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "epoch_seconds": time.perf_counter() - started,
            }
        )
        if validation_accuracy > best_accuracy:
            best_accuracy, best_epoch = validation_accuracy, epoch
        checkpoint = {
            "protocol": protocol,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "history": history,
            "rng": rng_state(generator, device),
        }
        LOGGER.info("Epoch %d/%d: saving checkpoints and metrics", epoch, config.epochs)
        save_checkpoint(checkpoint, last_path)
        if best_epoch == epoch:
            save_best_checkpoint(checkpoint, output_dir / "best.pt")
        write_history(history, output_dir)
        measured_seconds = sum(row["epoch_seconds"] for row in history)
        remaining_seconds = measured_seconds / len(history) * (config.epochs - epoch)
        LOGGER.info(
            "Epoch %d/%d complete | train loss %.4f accuracy %.2f%% | "
            "val loss %.4f accuracy %.2f%% | estimated remaining training/validation %.1fs",
            epoch,
            config.epochs,
            training_loss,
            100 * training_accuracy,
            validation_loss,
            100 * validation_accuracy,
            remaining_seconds,
        )
    summary = {
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "training_and_validation_seconds": sum(row["epoch_seconds"] for row in history),
        "smoke_test": smoke_test,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


class TrainingArguments(argparse.Namespace):
    config: Path | None
    data_dir: Path
    output_dir: Path
    split_file: Path | None
    device: str
    epochs: int | None
    seed: int | None
    num_workers: int | None
    smoke_test: bool
    resume: bool
    augmentation: Augmentation


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the clean CIFAR-10 baseline.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--augmentation", choices=("standard", "augmix"), default="standard")
    args = TrainingArguments()
    parser.parse_args(namespace=args)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config: TrainingConfig = (
        TrainingConfig(**json.loads(args.config.read_text())) if args.config else TrainingConfig()
    )
    config = replace(
        config,
        epochs=config.epochs if args.epochs is None else args.epochs,
        seed=config.seed if args.seed is None else args.seed,
        num_workers=config.num_workers if args.num_workers is None else args.num_workers,
    )
    dataset = "fake" if args.smoke_test else "cifar10"
    split_file = (
        args.split_file or args.data_dir / "splits" / f"{dataset}-seed{config.split_seed}.json"
    )
    train_baseline(
        config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        split_file=split_file,
        device_name=args.device,
        smoke_test=args.smoke_test,
        resume=args.resume,
        augmentation=args.augmentation,
    )


if __name__ == "__main__":
    main()
