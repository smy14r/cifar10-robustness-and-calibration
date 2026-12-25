import csv
import json
import logging
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from robust_image_classification import data
from robust_image_classification import train as training
from robust_image_classification.data import load_or_create_split, make_loaders
from robust_image_classification.model import CifarResNet18
from robust_image_classification.train import TrainingConfig, run_epoch


@pytest.fixture(autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_split_is_saved_and_reused_without_changing_global_rng(tmp_path: Path):
    path = tmp_path / "split.json"
    state = torch.get_rng_state()
    first = load_or_create_split(path, dataset="CIFAR10", size=50_000, train_size=45_000, seed=42)
    second = load_or_create_split(path, dataset="CIFAR10", size=50_000, train_size=45_000, seed=42)
    assert first == second
    assert len(first[0]) == 45_000 and len(first[1]) == 5_000
    assert set(first[0]).isdisjoint(first[1])
    assert set(first[0] + first[1]) == set(range(50_000))
    assert torch.equal(state, torch.get_rng_state())
    with pytest.raises(ValueError, match="metadata"):
        load_or_create_split(path, dataset="CIFAR10", size=50_000, train_size=45_000, seed=43)


@pytest.mark.parametrize("indices", [[0, 0, 2, 3], [0, 1, 2, 4], [False, 1, 2, 3]])
def test_invalid_saved_splits_are_rejected(tmp_path: Path, indices: list[int]):
    path = tmp_path / "split.json"
    path.write_text(
        json.dumps(
            {
                "dataset": "test",
                "size": 4,
                "train_size": 2,
                "seed": 0,
                "train_indices": indices[:2],
                "validation_indices": indices[2:],
            }
        )
    )
    with pytest.raises(ValueError, match="partition"):
        load_or_create_split(path, dataset="test", size=4, train_size=2, seed=0)


def test_validation_is_fixed_raw_rgb_and_disjoint_from_training(tmp_path: Path):
    train_loader, val_loader = make_loaders(
        tmp_path,
        tmp_path / "split.json",
        batch_size=8,
        split_seed=42,
        num_workers=0,
        generator=torch.Generator().manual_seed(0),
        smoke_test=True,
    )
    image, label = val_loader.dataset[0]
    repeated, repeated_label = val_loader.dataset[0]
    assert torch.equal(image, repeated) and label == repeated_label
    assert image.shape == (3, 32, 32)
    assert 0 <= image.min() <= image.max() <= 1
    assert set(train_loader.dataset.indices).isdisjoint(val_loader.dataset.indices)


def test_resnet_accepts_cifar_images_and_has_no_imagenet_downsampling():
    model = CifarResNet18().eval()
    assert model.network.conv1.kernel_size == (3, 3)
    assert model.network.conv1.stride == (1, 1)
    assert isinstance(model.network.maxpool, nn.Identity)
    with torch.no_grad():
        assert model(torch.rand(2, 3, 32, 32)).shape == (2, 10)


def test_cifar_loaders_use_only_the_training_partition(tmp_path: Path, monkeypatch):
    calls = []

    def fake_cifar(root, *, train, download, transform):
        calls.append((train, download))
        return data.FakeData(50_000, (3, 32, 32), 10, transform=transform)

    monkeypatch.setattr(data, "CIFAR10", fake_cifar)
    train_loader, val_loader = make_loaders(
        tmp_path,
        tmp_path / "split.json",
        batch_size=8,
        split_seed=42,
        num_workers=0,
        generator=torch.Generator().manual_seed(0),
        smoke_test=False,
    )
    assert calls == [(True, True), (True, False)]
    assert len(train_loader.dataset) == 45_000
    assert len(val_loader.dataset) == 5_000
    assert torch.equal(val_loader.dataset[0][0], val_loader.dataset[0][0])


def test_validation_loss_is_sample_weighted_and_does_not_update_model():
    model = nn.Linear(2, 2)
    images = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
    labels = torch.tensor([0, 1, 1])
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        expected_loss = nn.functional.cross_entropy(model(images), labels).item()
        expected_accuracy = (model(images).argmax(1) == labels).float().mean().item()
    loss, accuracy = run_epoch(
        model,
        DataLoader(TensorDataset(images, labels), batch_size=2, num_workers=0),
        torch.device("cpu"),
        None,
    )
    assert loss == pytest.approx(expected_loss)
    assert accuracy == pytest.approx(expected_accuracy)
    assert not model.training
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())


@pytest.mark.parametrize("training_mode", [False, True])
def test_epoch_logs_batch_progress_and_remaining_time(caplog, training_mode: bool):
    model = nn.Linear(2, 2)
    loader = DataLoader(
        TensorDataset(torch.rand(5, 2), torch.tensor([0, 1, 0, 1, 0])),
        batch_size=2,
        num_workers=0,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01) if training_mode else None
    with caplog.at_level(logging.INFO, logger=training.LOGGER.name):
        run_epoch(model, loader, torch.device("cpu"), optimizer)
    phase = "training" if training_mode else "validation"
    messages = [record.getMessage() for record in caplog.records]
    assert any(f"{phase}: batch 1/3" in message for message in messages)
    assert any(
        f"{phase}: batch 3/3 (100.0%)" in message
        and "5 samples processed" in message
        and "estimated remaining 0.0s" in message
        for message in messages
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"num_workers": -1},
        {"seed": -1},
        {"learning_rate": float("nan")},
        {"momentum": 1},
        {"weight_decay": -1},
    ],
)
def test_invalid_training_settings_fail_explicitly(settings: dict):
    with pytest.raises(ValueError):
        TrainingConfig(**settings)


def test_resume_matches_uninterrupted_training_and_preserves_metrics(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        training,
        "CifarResNet18",
        lambda: nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10)),
    )
    config = TrainingConfig(epochs=2, batch_size=16, num_workers=0, learning_rate=0.001)
    arguments = {
        "data_dir": tmp_path / "data",
        "split_file": tmp_path / "split.json",
        "device_name": "cpu",
        "smoke_test": True,
    }
    training.train_baseline(config, output_dir=tmp_path / "full", **arguments)
    original_save = training.save_checkpoint

    def interrupt_after_checkpoint(payload: dict, path: Path):
        original_save(payload, path)
        if path.name == "last.pt" and payload["epoch"] == 1:
            raise RuntimeError("Simulated disconnection")

    monkeypatch.setattr(training, "save_checkpoint", interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match="Simulated"):
        training.train_baseline(config, output_dir=tmp_path / "resumed", **arguments)
    monkeypatch.setattr(training, "save_checkpoint", original_save)
    training.train_baseline(config, output_dir=tmp_path / "resumed", resume=True, **arguments)
    full = torch.load(tmp_path / "full/last.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
    assert all(torch.equal(full["model"][key], value) for key, value in resumed["model"].items())
    for full_row, resumed_row in zip(full["history"], resumed["history"], strict=True):
        assert {key: value for key, value in full_row.items() if key != "epoch_seconds"} == {
            key: value for key, value in resumed_row.items() if key != "epoch_seconds"
        }
    with (tmp_path / "resumed/history.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2
    best = torch.load(tmp_path / "resumed/best.pt", weights_only=True)
    assert best["validation_accuracy"] == max(row["validation_accuracy"] for row in full["history"])
    with pytest.raises(ValueError, match="configuration"):
        training.train_baseline(
            TrainingConfig(epochs=3, num_workers=0),
            output_dir=tmp_path / "resumed",
            resume=True,
            **arguments,
        )
    with pytest.raises(FileExistsError):
        training.train_baseline(config, output_dir=tmp_path / "full", **arguments)


def test_checkpoint_rng_round_trip():
    generator = torch.Generator().manual_seed(5)
    state = training.rng_state(generator, torch.device("cpu"))
    expected = (
        random.random(),
        torch.rand(1),
        torch.rand(1, generator=generator),
    )
    np.random.seed(123)
    training.restore_rng(state, generator, torch.device("cpu"))
    actual = (random.random(), torch.rand(1), torch.rand(1, generator=generator))
    assert expected[0] == actual[0]
    assert torch.equal(expected[1], actual[1]) and torch.equal(expected[2], actual[2])
    numpy_state = np.random.get_state()
    assert numpy_state[1].tolist() == state["numpy"][1]
    assert numpy_state[2:] == state["numpy"][2:]
