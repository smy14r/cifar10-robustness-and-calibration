import csv
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from robust_image_classification import augmix, data
from robust_image_classification import train as training
from robust_image_classification.adversarial import PGDConfig
from robust_image_classification.corruptions import CORRUPTIONS
from robust_image_classification.train import TrainingConfig


@pytest.fixture(autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_augmix_changes_only_training_and_preserves_the_fixed_split(tmp_path):
    arguments = dict(
        batch_size=8,
        split_seed=42,
        num_workers=0,
        smoke_test=True,
    )
    standard, validation = data.make_loaders(
        tmp_path, tmp_path / "split.json", generator=torch.Generator().manual_seed(0), **arguments
    )
    before = (tmp_path / "split.json").read_bytes()
    mixed, mixed_validation = data.make_loaders(
        tmp_path,
        tmp_path / "split.json",
        generator=torch.Generator().manual_seed(0),
        augmentation="augmix",
        **arguments,
    )
    assert mixed.dataset.indices == standard.dataset.indices
    assert mixed_validation.dataset.indices == validation.dataset.indices
    assert (tmp_path / "split.json").read_bytes() == before
    operations = mixed.dataset.dataset.transform.transforms
    assert sum(isinstance(operation, transforms.AugMix) for operation in operations) == 1
    assert isinstance(mixed_validation.dataset.dataset.transform, transforms.ToTensor)
    for index in range(4):
        assert torch.equal(mixed_validation.dataset[index][0], validation.dataset[index][0])
        image, label = mixed.dataset[index]
        assert image.shape == (3, 32, 32) and image.dtype == torch.float32
        assert torch.isfinite(image).all() and 0 <= image.min() <= image.max() <= 1
        assert label == standard.dataset[index][1]
    with pytest.raises(ValueError, match="augmentation"):
        data.make_loaders(
            tmp_path,
            tmp_path / "split.json",
            generator=torch.Generator().manual_seed(0),
            augmentation="unknown",
            **arguments,
        )


def test_augmix_resume_matches_uninterrupted_training_and_rejects_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(
        training, "CifarResNet18", lambda: nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))
    )
    config = TrainingConfig(epochs=2, batch_size=16, num_workers=0, learning_rate=0.001)
    arguments = dict(
        data_dir=tmp_path / "data",
        split_file=tmp_path / "split.json",
        device_name="cpu",
        smoke_test=True,
        augmentation="augmix",
    )
    training.train_baseline(config, output_dir=tmp_path / "full", **arguments)
    save = training.save_checkpoint

    def interrupt(payload, path):
        save(payload, path)
        if path.name == "last.pt" and payload["epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(training, "save_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="simulated"):
        training.train_baseline(config, output_dir=tmp_path / "resume", **arguments)
    monkeypatch.setattr(training, "save_checkpoint", save)
    training.train_baseline(config, output_dir=tmp_path / "resume", resume=True, **arguments)
    full = torch.load(tmp_path / "full/last.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resume/last.pt", weights_only=True)
    assert full["protocol"]["training_method"] == data.augmix_protocol()
    assert full["protocol"]["config"] == asdict(config)
    assert all(torch.equal(value, resumed["model"][key]) for key, value in full["model"].items())
    for left, right in zip(full["history"], resumed["history"], strict=True):
        assert {key: value for key, value in left.items() if key != "epoch_seconds"} == {
            key: value for key, value in right.items() if key != "epoch_seconds"
        }
    originals = {path.name: path.read_bytes() for path in (tmp_path / "resume").iterdir()}
    with pytest.raises(ValueError, match="configuration"):
        training.train_baseline(
            config,
            output_dir=tmp_path / "resume",
            resume=True,
            **{**arguments, "augmentation": "standard"},
        )
    assert originals == {path.name: path.read_bytes() for path in (tmp_path / "resume").iterdir()}
    training.train_baseline(
        config, output_dir=tmp_path / "baseline", **{**arguments, "augmentation": "standard"}
    )
    baseline = torch.load(tmp_path / "baseline/last.pt", weights_only=True)
    assert "training_method" not in baseline["protocol"]
    with pytest.raises(ValueError, match="configuration"):
        training.train_baseline(config, output_dir=tmp_path / "baseline", resume=True, **arguments)


@pytest.fixture
def real_method_run(tmp_path, monkeypatch):
    monkeypatch.setattr(
        training, "CifarResNet18", lambda: nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))
    )
    experiment = tmp_path / "experiment"
    run = experiment / "augmix-seed0"
    split = experiment / "splits/cifar10-seed42.json"
    training.train_baseline(
        TrainingConfig(epochs=1, num_workers=0, batch_size=16, learning_rate=0.001),
        data_dir=tmp_path / "data",
        output_dir=run,
        split_file=split,
        device_name="cpu",
        smoke_test=True,
        augmentation="augmix",
    )
    protocol = json.loads((run / "config.json").read_text())
    protocol["dataset"] = "CIFAR10"
    split.unlink()
    data.load_or_create_split(split, dataset="CIFAR10", size=50000, train_size=45000, seed=42)
    protocol["split_sha256"] = hashlib.sha256(split.read_bytes()).hexdigest()
    (run / "config.json").write_text(json.dumps(protocol))
    for name in ("last.pt", "best.pt"):
        checkpoint = torch.load(run / name, weights_only=True)
        checkpoint["protocol"] = protocol
        torch.save(checkpoint, run / name)
    summary = json.loads((run / "summary.json").read_text())
    summary["smoke_test"] = False
    (run / "summary.json").write_text(json.dumps(summary))
    return experiment


def test_augmix_backup_validation_preserves_existing_zip_on_bad_method(tmp_path, real_method_run):
    target = tmp_path / "working/augmix-experiment"
    target.parent.mkdir()
    real_method_run.rename(target)
    namespace = {}
    cells = notebook_cells(tmp_path, "05_kaggle_augmix_training.ipynb")
    exec(compile(cells["augmix-export"], "augmix-export", "exec"), namespace)
    destination = namespace["destination"]
    valid = destination.read_bytes()
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert "augmix-seed0/best.pt" in archive.namelist()
        assert "splits/cifar10-seed42.json" in archive.namelist()
    run = target / "augmix-seed0"
    protocol = json.loads((run / "config.json").read_text())
    del protocol["training_method"]
    (run / "config.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="AugMix"):
        augmix.export_augmix_backup(target, destination)
    assert destination.read_bytes() == valid


def test_partial_backup_is_explicit_and_can_resume(tmp_path, real_method_run):
    run = real_method_run / "augmix-seed0"
    protocol = json.loads((run / "config.json").read_text())
    protocol["config"]["epochs"] = 2
    (run / "config.json").write_text(json.dumps(protocol))
    for name in ("last.pt", "best.pt"):
        checkpoint = torch.load(run / name, weights_only=True)
        checkpoint["protocol"] = protocol
        if name == "last.pt":
            checkpoint["scheduler"]["T_max"] = 2
        torch.save(checkpoint, run / name)
    (run / "summary.json").unlink()
    destination = tmp_path / "partial.zip"
    with pytest.raises(ValueError, match="complete"):
        augmix.export_augmix_backup(real_method_run, destination)
    augmix.export_augmix_backup(real_method_run, destination, allow_partial=True)
    with ZipFile(destination) as archive:
        metadata = json.loads(archive.read("backup-status.json"))
        assert metadata["completed_epochs"] == 1 and not metadata["complete"]


def test_comparison_uses_matching_protocol_and_percentage_points(tmp_path):
    protocol = {
        "config": asdict(TrainingConfig()),
        "dataset": "CIFAR10",
        "split_sha256": "same-split",
        "model": "CifarResNet18-v1",
    }
    baseline = {
        "protocol": protocol,
        "checkpoint_sha256": "baseline",
        "clean_accuracy": 0.9504,
        "mean_corruption_accuracy": 0.7434986666666664,
        "pgd20_robust_accuracy": 0.0001,
        "pgd50_robust_accuracy": 0.0001,
        "pgd_configurations": {
            "pgd20": asdict(PGDConfig()),
            "pgd50": asdict(PGDConfig(steps=50, restarts=3)),
        },
    }
    clean = {
        "protocol": {**protocol, "training_method": data.augmix_protocol()},
        "checkpoint_sha256": "augmix",
        "accuracy": 0.94,
    }
    corruptions = {"checkpoint_sha256": "augmix", "mean_corruption_accuracy": 0.8}
    attacks = {
        "checkpoint_sha256": "augmix",
        "attacks": {
            "pgd20": {"robust_accuracy": 0.001, "config": asdict(PGDConfig())},
            "pgd50": {"robust_accuracy": 0.0005, "config": asdict(PGDConfig(steps=50, restarts=3))},
        },
    }
    path = augmix.write_comparison(baseline, clean, corruptions, attacks, tmp_path)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["delta_percentage_points"]) == pytest.approx(-1.04)
    assert float(rows[1]["delta_percentage_points"]) == pytest.approx(5.65013333333336)
    clean["protocol"]["config"] = {**protocol["config"], "epochs": 100}
    before = path.read_bytes()
    with pytest.raises(ValueError, match="protocol"):
        augmix.write_comparison(baseline, clean, corruptions, attacks, tmp_path)
    assert path.read_bytes() == before


def notebook_cells(tmp_path, name):
    notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / name).read_text())
    return {
        tag: "".join(cell["source"])
        .replace('Path("/kaggle/input")', f"Path({str(tmp_path / 'input')!r})")
        .replace('Path("/kaggle/working")', f"Path({str(tmp_path / 'working')!r})")
        for cell in notebook["cells"]
        for tag in cell["metadata"].get("tags", [])
    }


@pytest.mark.parametrize("expanded", [False, True])
def test_training_notebook_uses_only_baseline_split_not_weights(tmp_path, expanded):
    root = tmp_path / "input"
    root.mkdir()
    split = tmp_path / "split.json"
    data.load_or_create_split(split, dataset="CIFAR10", size=50000, train_size=45000, seed=42)
    protocol = {
        "config": asdict(TrainingConfig()),
        "dataset": "CIFAR10",
        "model": "CifarResNet18-v1",
        "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
    }
    with ZipFile(root / "baseline-results.zip", "w") as archive:
        archive.writestr("baseline-seed0/config.json", json.dumps(protocol))
        archive.writestr("splits/cifar10-seed42.json", split.read_bytes())
    if expanded:
        with ZipFile(root / "baseline-results.zip") as archive:
            archive.extractall(root)
        (root / "baseline-results.zip").unlink()
    cells = notebook_cells(tmp_path, "05_kaggle_augmix_training.ipynb")
    namespace = {}
    exec(compile(cells["augmix-inputs"], "augmix-inputs", "exec"), namespace)
    assert namespace["split_file"].read_bytes() == split.read_bytes()
    assert not namespace["resume"]
    assert not list(namespace["experiment"].rglob("best.pt"))
    assert namespace["config"] == TrainingConfig()


@pytest.fixture
def baseline_inputs(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    protocol = {
        "config": asdict(TrainingConfig()),
        "dataset": "CIFAR10",
        "split_sha256": "same-split",
        "model": "CifarResNet18-v1",
    }
    labels = np.arange(10000) % 10
    predictions = labels.copy()
    predictions[9504:] = (predictions[9504:] + 1) % 10
    logits = np.eye(10, dtype=np.float32)[predictions]
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        indices=np.arange(10000),
        labels=labels,
        logits=logits,
        predicted_labels=predictions,
    )
    clean = {
        "dataset": "CIFAR10",
        "split": "test",
        "num_examples": 10000,
        "accuracy": 0.9504,
        "checkpoint_sha256": "baseline",
        "protocol": protocol,
    }
    with ZipFile(root / "clean-test-results.zip", "w") as archive:
        archive.writestr("clean-test-evaluation/metrics.json", json.dumps(clean))
        archive.writestr("clean-test-evaluation/predictions.npz", buffer.getvalue())
    records = [
        dict(corruption=name, severity=severity, num_examples=10000, accuracy=0.7)
        for name in CORRUPTIONS
        for severity in range(1, 6)
    ]
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    corruption = {
        "dataset": "CIFAR10-C",
        "num_conditions": 75,
        "mean_corruption_accuracy": 0.7,
        "clean_accuracy": 0.9504,
        "checkpoint_sha256": "baseline",
        "protocol": protocol,
    }
    with ZipFile(root / "corruption-results.zip", "w") as archive:
        archive.writestr("corruption-evaluation/summary.json", json.dumps(corruption))
        archive.writestr("corruption-evaluation/corruptions.csv", csv_buffer.getvalue())
    pgd = {
        "scope": "full_test",
        "num_examples": 10000,
        "clean_accuracy": 0.9504,
        "checkpoint_sha256": "baseline",
        "protocol": protocol,
        "attacks": {
            name: {"config": asdict(config), "robust_accuracy": 0.0001}
            for name, config in (("pgd20", PGDConfig()), ("pgd50", PGDConfig(steps=50, restarts=3)))
        },
    }
    with ZipFile(root / "pgd-results.zip", "w") as archive:
        archive.writestr("pgd-evaluation/metrics.json", json.dumps(pgd))
        archive.writestr("pgd-evaluation/predictions.npz", buffer.getvalue())
    checkpoint = io.BytesIO()
    torch.save(
        {
            "protocol": {**protocol, "training_method": data.augmix_protocol()},
            "model": nn.Linear(3, 10).state_dict(),
            "epoch": 199,
            "validation_accuracy": 0.96,
        },
        checkpoint,
    )
    with ZipFile(root / "augmix-results.zip", "w") as archive:
        archive.writestr("augmix-seed0/best.pt", checkpoint.getvalue())
        archive.writestr(
            "augmix-seed0/summary.json",
            json.dumps(
                {
                    "completed_epochs": 200,
                    "smoke_test": False,
                }
            ),
        )
    return root


@pytest.mark.parametrize("expanded", [False, True])
def test_evaluation_notebook_prepares_matched_inputs_without_modifying_them(
    tmp_path, baseline_inputs, expanded
):
    if expanded:
        for path in list(baseline_inputs.glob("*.zip")):
            with ZipFile(path) as archive:
                archive.extractall(baseline_inputs)
            path.unlink()
    before = {str(path): path.read_bytes() for path in baseline_inputs.rglob("*") if path.is_file()}
    cells = notebook_cells(tmp_path, "06_kaggle_augmix_evaluation.ipynb")
    namespace = {}
    exec(compile(cells["augmix-eval-inputs"], "augmix-eval-inputs", "exec"), namespace)
    assert namespace["baseline"]["clean_accuracy"] == 0.9504
    assert namespace["checkpoint"]["protocol"]["training_method"] == data.augmix_protocol()
    assert {
        str(path): path.read_bytes() for path in baseline_inputs.rglob("*") if path.is_file()
    } == before


def test_evaluation_rejects_mismatched_baseline_attack_budget(tmp_path, baseline_inputs):
    path = baseline_inputs / "pgd-results.zip"
    with ZipFile(path) as archive:
        metrics = json.loads(archive.read("pgd-evaluation/metrics.json"))
        predictions = archive.read("pgd-evaluation/predictions.npz")
    metrics["attacks"]["pgd50"]["config"]["epsilon"] = 4 / 255
    with ZipFile(path, "w") as archive:
        archive.writestr("pgd-evaluation/metrics.json", json.dumps(metrics))
        archive.writestr("pgd-evaluation/predictions.npz", predictions)
    with pytest.raises(ValueError, match="configuration"):
        augmix.load_baseline_scores(
            baseline_inputs / "clean-test-results.zip",
            baseline_inputs / "corruption-results.zip",
            path,
        )


@pytest.mark.parametrize("invalid", ["conditions", "pilot"])
def test_standalone_evaluation_export_verifies_complete_results_and_preserves_backup(
    tmp_path, baseline_inputs, invalid
):
    baseline = augmix.load_baseline_scores(
        baseline_inputs / "clean-test-results.zip",
        baseline_inputs / "corruption-results.zip",
        baseline_inputs / "pgd-results.zip",
    )
    results = tmp_path / "working/augmix-evaluation"
    for name in ("clean-test-evaluation", "corruption-evaluation", "pgd-evaluation"):
        (results / name).mkdir(parents=True)
    (results / "baseline-scores.json").write_text(json.dumps(baseline))
    protocol = {**baseline["protocol"], "training_method": data.augmix_protocol()}
    labels = np.arange(10000) % 10
    logits = np.eye(10, dtype=np.float32)[labels]
    wrong_predictions = (labels + 1) % 10
    wrong_logits = np.eye(10, dtype=np.float32)[wrong_predictions]
    clean = {
        "dataset": "CIFAR10",
        "split": "test",
        "num_examples": 10000,
        "accuracy": 1.0,
        "protocol": protocol,
        "checkpoint_sha256": "augmix",
    }
    (results / "clean-test-evaluation/metrics.json").write_text(json.dumps(clean))
    np.savez_compressed(
        results / "clean-test-evaluation/predictions.npz",
        indices=np.arange(10000),
        labels=labels,
        logits=logits,
        predicted_labels=labels,
    )
    records = [
        dict(corruption=name, severity=severity, num_examples=10000, accuracy=0.8)
        for name in CORRUPTIONS
        for severity in range(1, 6)
    ]
    csv_path = results / "corruption-evaluation/corruptions.csv"

    def save_records():
        with csv_path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    save_records()
    corruption = {
        "num_conditions": 75,
        "mean_corruption_accuracy": 0.8,
        "clean_accuracy": 1.0,
        "checkpoint_sha256": "augmix",
        "protocol": protocol,
    }
    (results / "corruption-evaluation/summary.json").write_text(json.dumps(corruption))
    pgd = {
        "dataset": "CIFAR10",
        "split": "test",
        "scope": "full_test",
        "num_examples": 10000,
        "clean_accuracy": 1.0,
        "reference_clean_accuracy": 1.0,
        "checkpoint_sha256": "augmix",
        "protocol": protocol,
        "attacks": {
            name: {
                "config": asdict(config),
                "robust_accuracy": 0.0,
                "max_linf": 8 / 255,
                "accuracy_drop_percentage_points": 100.0,
                "attack_success_rate_on_clean_correct": 1.0,
            }
            for name, config in (("pgd20", PGDConfig()), ("pgd50", PGDConfig(steps=50, restarts=3)))
        },
    }
    (results / "pgd-evaluation/metrics.json").write_text(json.dumps(pgd))
    arrays = dict(
        indices=np.arange(10000),
        labels=labels,
        clean_logits=logits,
        clean_predicted_labels=labels,
        clean_correct=np.ones(10000, dtype=bool),
    )
    for name in ("pgd20", "pgd50"):
        arrays.update(
            {
                name + "_logits": wrong_logits,
                name + "_predicted_labels": wrong_predictions,
                name + "_robust": np.zeros(10000, dtype=bool),
            }
        )
    np.savez_compressed(results / "pgd-evaluation/predictions.npz", **arrays)
    for prefix, names in (
        (
            "corruption-evaluation",
            ("accuracy-by-severity.png", "corruption-heatmap.png", "corruption-examples.png"),
        ),
        ("pgd-evaluation", ("accuracy-comparison.png", "adversarial-examples.png")),
    ):
        for name in names:
            Image.new("RGB", (2, 2)).save(results / prefix / name)
    cells = notebook_cells(tmp_path, "06_kaggle_augmix_evaluation.ipynb")
    namespace = {}
    exec(compile(cells["augmix-eval-export"], "augmix-eval-export", "exec"), namespace)
    destination = namespace["destination"]
    previous = destination.read_bytes()
    with ZipFile(destination) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 13
        assert "augmix-evaluation/comparison.csv" in archive.namelist()
    with (results / "comparison.csv").open() as handle:
        comparison = list(csv.DictReader(handle))
    assert len(comparison) == 4
    assert float(comparison[0]["delta_percentage_points"]) == pytest.approx(4.96)
    if invalid == "conditions":
        records[-1] = records[0]
        save_records()
    else:
        pgd["scope"] = "pilot"
        (results / "pgd-evaluation/metrics.json").write_text(json.dumps(pgd))
    with pytest.raises(ValueError):
        exec(compile(cells["augmix-eval-export"], "augmix-eval-export", "exec"), {})
    assert destination.read_bytes() == previous
