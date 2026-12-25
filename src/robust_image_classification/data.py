import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10, FakeData


@dataclass(frozen=True)
class AugMixSettings:
    severity: int = 3
    mixture_width: int = 3
    chain_depth: int = -1
    alpha: float = 1.0
    all_ops: bool = True


AUGMIX_SETTINGS = AugMixSettings()
Augmentation = Literal["standard", "augmix"]


def augmix_protocol() -> dict:
    return {
        "name": "augmix-augmentation-only",
        **asdict(AUGMIX_SETTINGS),
        "interpolation": "bilinear",
        "loss": "cross_entropy",
        "jsd": False,
    }


def load_or_create_split(
    path: Path, *, dataset: str, size: int, train_size: int, seed: int
) -> tuple[list[int], list[int]]:
    if not 0 < train_size < size:
        raise ValueError("The split must have nonempty training and validation sets.")
    expected = {"dataset": dataset, "size": size, "train_size": train_size, "seed": seed}
    if path.exists():
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict) or any(
            payload.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(f"Split metadata does not match this experiment: {path}")
        train_indices = payload.get("train_indices")
        val_indices = payload.get("validation_indices")
        if not isinstance(train_indices, list) or not isinstance(val_indices, list):
            raise ValueError(f"Split indices must be lists: {path}")
        indices = train_indices + val_indices
        if (
            len(train_indices) != train_size
            or len(val_indices) != size - train_size
            or any(type(index) is not int for index in indices)
            or set(indices) != set(range(size))
        ):
            raise ValueError(f"Split indices must partition the dataset exactly once: {path}")
        return train_indices, val_indices

    indices = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    train_indices, val_indices = indices[:train_size], indices[train_size:]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({**expected, "train_indices": train_indices, "validation_indices": val_indices})
        + "\n"
    )
    temporary.replace(path)
    return train_indices, val_indices


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(
    data_dir: Path,
    split_file: Path,
    *,
    batch_size: int,
    split_seed: int,
    num_workers: int,
    generator: torch.Generator,
    smoke_test: bool,
    augmentation: Augmentation = "standard",
) -> tuple[DataLoader, DataLoader]:
    if augmentation not in ("standard", "augmix"):
        raise ValueError("augmentation must be 'standard' or 'augmix'.")
    operations: list[torch.nn.Module] = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if augmentation == "augmix":
        operations.append(
            transforms.AugMix(
                severity=AUGMIX_SETTINGS.severity,
                mixture_width=AUGMIX_SETTINGS.mixture_width,
                chain_depth=AUGMIX_SETTINGS.chain_depth,
                alpha=AUGMIX_SETTINGS.alpha,
                all_ops=AUGMIX_SETTINGS.all_ops,
                interpolation=transforms.InterpolationMode.BILINEAR,
            )
        )
    training_transform = transforms.Compose([*operations, transforms.ToTensor()])
    validation_transform = transforms.ToTensor()
    if smoke_test:
        size, train_size, name = 80, 64, "FakeData"
        training_data = FakeData(size, (3, 32, 32), 10, transform=training_transform)
        validation_data = FakeData(size, (3, 32, 32), 10, transform=validation_transform)
    else:
        size, train_size, name = 50_000, 45_000, "CIFAR10"
        training_data = CIFAR10(data_dir, train=True, download=True, transform=training_transform)
        validation_data = CIFAR10(
            data_dir, train=True, download=False, transform=validation_transform
        )
    training_indices, validation_indices = load_or_create_split(
        split_file, dataset=name, size=size, train_size=train_size, seed=split_seed
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    return (
        DataLoader(Subset(training_data, training_indices), shuffle=True, **common),
        DataLoader(Subset(validation_data, validation_indices), shuffle=False, **common),
    )
