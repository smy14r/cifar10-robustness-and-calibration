import io
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from robust_image_classification import adversarial, adversarial_pilot
from robust_image_classification.train import TrainingConfig


@pytest.fixture(autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class ThresholdModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(20.0))

    def forward(self, images):
        score = self.scale * (images.mean((1, 2, 3)) - 0.5)
        return torch.stack([-score, score, *[score * 0 - 100] * 8], dim=1)


def test_adversarial_training_updates_weights_but_not_batchnorm_during_attack(monkeypatch):
    from torch.optim import SGD
    from torch.utils.data import DataLoader, TensorDataset

    model = nn.Sequential(
        nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(4, 10),
    )
    before = [parameter.detach().clone() for parameter in model.parameters()]
    images = torch.rand(4, 3, 32, 32)
    loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 2, 3])), batch_size=2)
    attack = adversarial.pgd_linf

    def checked_attack(model, images, labels, config, **kwargs):
        state = {key: value.clone() for key, value in model.state_dict().items()}
        result = attack(model, images, labels, config, **kwargs)
        assert all(torch.equal(state[key], value) for key, value in model.state_dict().items())
        assert all(parameter.grad is None for parameter in model.parameters())
        return result

    monkeypatch.setattr(adversarial_pilot, "pgd_linf", checked_attack)
    with torch.no_grad():
        result = adversarial_pilot.run_adversarial_epoch(
            model, loader, torch.device("cpu"), SGD(model.parameters(), lr=0.1),
            adversarial.PGDConfig(steps=2), torch.Generator().manual_seed(0),
        )
    assert result["num_examples"] == 4
    assert result["max_linf"] <= 8 / 255 + 1e-6
    assert model.training and model[1].num_batches_tracked.item() == 2
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)
    )


def test_adversarial_pilot_smoke_is_one_epoch_without_weights_or_real_projection(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        adversarial_pilot, "CifarResNet18", lambda: nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))
    )
    output = tmp_path / "pilot"
    summary = adversarial_pilot.run_adversarial_pilot(
        TrainingConfig(batch_size=16, num_workers=0), data_dir=tmp_path / "data",
        output_dir=output, split_file=tmp_path / "split.json", device_name="cpu", smoke_test=True,
    )
    assert summary["completed_epochs"] == 1 and summary["planned_epochs"] == 200
    assert summary["training"]["num_examples"] == 64 and summary["validation_examples"] == 16
    assert summary["projected_training_and_validation_seconds"] is None
    assert not summary["model_weights_saved"] and not summary["final_benchmark"]
    assert {path.name for path in output.iterdir()} == {
        "pilot-summary.json", "config.json", "environment.json", "split.json"
    }
    with pytest.raises(ValueError, match="real, complete"):
        adversarial_pilot.export_adversarial_pilot(output, tmp_path / "pilot.zip")
    with pytest.raises(FileExistsError, match="nonempty"):
        adversarial_pilot.run_adversarial_pilot(
            TrainingConfig(), data_dir=tmp_path, output_dir=output,
            split_file=tmp_path / "split.json", smoke_test=True,
        )


def test_adversarial_pilot_export_validates_real_projection_and_preserves_backup(tmp_path):
    import hashlib

    from robust_image_classification.data import load_or_create_split

    output = tmp_path / "pilot"
    output.mkdir()
    load_or_create_split(
        output / "split.json", dataset="CIFAR10", size=50000, train_size=45000, seed=42
    )
    summary = {
        "scope": "adversarial_training_timing_pilot", "dataset": "CIFAR10", "smoke_test": False,
        "completed_epochs": 1, "planned_epochs": 200, "model_weights_saved": False,
        "final_benchmark": False, "validation_examples": 5000, "validation_seconds": 2.0,
        "validation_accuracy": 0.2, "validation_loss": 2.0,
        "training_and_validation_seconds": 12.0,
        "projected_training_and_validation_seconds": 2400.0,
        "training": {"num_examples": 45000, "seconds": 10.0, "accuracy": 0.1, "loss": 2.1,
                     "max_linf": 8 / 255},
    }
    protocol = {
        "config": asdict(TrainingConfig()), "dataset": "CIFAR10", "model": "CifarResNet18-v1",
        "training_method": {"attack": asdict(adversarial.PGDConfig(steps=10))},
        "split_sha256": hashlib.sha256((output / "split.json").read_bytes()).hexdigest(),
    }
    (output / "config.json").write_text(json.dumps(protocol))
    (output / "environment.json").write_text("{}")
    (output / "pilot-summary.json").write_text(json.dumps(summary))
    destination = tmp_path / "pilot.zip"
    adversarial_pilot.export_adversarial_pilot(output, destination)
    before = destination.read_bytes()
    with ZipFile(destination) as archive:
        assert len(archive.namelist()) == 4 and archive.testzip() is None
    summary["projected_training_and_validation_seconds"] = 25.0
    (output / "pilot-summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="inconsistent"):
        adversarial_pilot.export_adversarial_pilot(output, destination)
    assert destination.read_bytes() == before


@pytest.mark.parametrize("expanded", [False, True])
def test_adversarial_pilot_notebook_reads_only_baseline_configuration_and_split(
    tmp_path, expanded
):
    import hashlib

    from robust_image_classification.data import load_or_create_split

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    split = tmp_path / "split.json"
    load_or_create_split(split, dataset="CIFAR10", size=50000, train_size=45000, seed=42)
    contents = {
        "baseline-seed0/config.json": json.dumps({
            "config": asdict(TrainingConfig()), "dataset": "CIFAR10", "model": "CifarResNet18-v1",
            "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        }).encode(),
        "splits/cifar10-seed42.json": split.read_bytes(),
    }
    if expanded:
        for name, content in contents.items():
            path = inputs / "baseline-results" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    else:
        with ZipFile(inputs / "baseline-results.zip", "w") as archive:
            for name, content in contents.items():
                archive.writestr(name, content)
    notebook = json.loads(
        (Path(__file__).parents[1] / "notebooks/08_kaggle_adversarial_training_pilot.ipynb")
        .read_text()
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"] if cell.get("id") == "adv-pilot-inputs"
    )
    namespace = {
        "input_root": inputs, "working_root": tmp_path / "working", "ZipFile": ZipFile,
    }
    exec(source, namespace)
    assert namespace["config"] == TrainingConfig()
    assert namespace["split_file"].read_bytes() == split.read_bytes()

def test_pgd_flips_predictions_within_raw_pixel_bounds_without_changing_weights():
    model = ThresholdModel().train()
    images = torch.full((2, 3, 32, 32), 0.51)
    labels = torch.ones(2, dtype=torch.long)
    config = adversarial.PGDConfig(steps=5, restarts=2)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    model.scale.grad = torch.tensor(7.0)
    rng_before = torch.random.get_rng_state()
    results = [
        adversarial.pgd_linf(
            model, images, labels, config, generator=torch.Generator().manual_seed(123)
        )
        for _ in range(2)
    ]
    perturbed, logits = results[0]
    assert torch.equal(perturbed, results[1][0])
    assert not model.training
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert model.scale.grad.item() == 7
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert perturbed.min() >= 0 and perturbed.max() <= 1
    assert (perturbed - images).abs().max().item() <= config.epsilon + 1e-6
    assert (logits.argmax(1) != labels).all()
    assert not perturbed.requires_grad and not logits.requires_grad
    with torch.no_grad():
        assert torch.equal(model(perturbed), logits)


def test_pgd_keeps_failures_from_intermediate_steps_and_prior_attacks(monkeypatch):
    class WaveModel(nn.Module):
        def forward(self, images):
            score = 0.2 + torch.sin(100 * (images.mean((1, 2, 3)) - 0.5))
            return torch.stack([-score, score, *[score * 0 - 100] * 8], dim=1)

    monkeypatch.setattr(
        torch, "rand", lambda shape, **kwargs: torch.full(shape, 0.5, device=kwargs["device"])
    )
    images = torch.full((1, 3, 32, 32), 0.5)
    labels = torch.ones(1, dtype=torch.long)
    config = adversarial.PGDConfig(epsilon=0.1, step_size=0.02, steps=2)
    model = WaveModel()
    perturbed, logits = adversarial.pgd_linf(
        model, images, labels, config, generator=torch.Generator().manual_seed(0)
    )
    assert logits.argmax(1).item() == 0
    assert perturbed.mean().item() == pytest.approx(0.48, abs=1e-5)
    stronger_images, stronger_logits = adversarial.pgd_linf(
        model,
        images,
        labels,
        config,
        generator=torch.Generator().manual_seed(0),
        initial_adversarial=perturbed,
    )
    assert stronger_logits.argmax(1).item() == 0
    assert (stronger_images - images).abs().max().item() <= config.epsilon + 1e-6


def test_pgd_clips_boundary_pixels_and_preserves_initial_misclassifications():
    images = torch.stack([torch.zeros(3, 32, 32), torch.ones(3, 32, 32)])
    labels = torch.tensor([1, 0])
    candidate, logits = adversarial.pgd_linf(
        ThresholdModel(),
        images,
        labels,
        adversarial.PGDConfig(steps=5),
        generator=torch.Generator().manual_seed(0),
    )
    assert candidate.min().item() >= 0 and candidate.max().item() <= 1
    assert (candidate - images).abs().max().item() <= 8 / 255 + 1e-6
    assert (logits.argmax(1) != labels).all()


def test_pgd_unions_restarts_and_counts_initially_wrong_examples(monkeypatch):
    class CubicModel(nn.Module):
        def forward(self, images):
            score = (images.mean((1, 2, 3)) - 0.5) ** 3 + 0.0001
            return torch.stack([-score, score, *[score * 0 - 100] * 8], dim=1)

    starts = iter([0.5, 0.0])
    monkeypatch.setattr(
        torch,
        "rand",
        lambda shape, **kwargs: torch.full(shape, next(starts), device=kwargs["device"]),
    )
    images = torch.full((2, 3, 32, 32), 0.5)
    labels = torch.tensor([1, 0])
    _, logits = adversarial.pgd_linf(
        CubicModel(),
        images,
        labels,
        adversarial.PGDConfig(epsilon=0.1, steps=1, restarts=2),
        generator=torch.Generator().manual_seed(0),
    )
    assert (logits.argmax(1) != labels).all()


@pytest.mark.parametrize(
    "settings",
    [
        {"epsilon": 0},
        {"epsilon": float("nan")},
        {"step_size": float("inf")},
        {"steps": 0},
        {"restarts": 0},
        {"seed": True},
    ],
)
def test_invalid_pgd_configuration_fails_explicitly(settings):
    with pytest.raises(ValueError):
        adversarial.PGDConfig(**settings)


@pytest.mark.parametrize("failure", ["pixels", "labels", "logits", "gradient", "initial"])
def test_invalid_attack_inputs_or_numerics_are_rejected(failure):
    images = torch.full((1, 3, 32, 32), 0.5)
    labels = torch.ones(1, dtype=torch.long)
    model = ThresholdModel()
    initial = None
    if failure == "pixels":
        images[0, 0, 0, 0] = float("nan")
    elif failure == "labels":
        labels[0] = 10
    elif failure == "logits":
        model.scale.data.fill_(float("nan"))
    elif failure == "initial":
        initial = torch.ones_like(images)
    else:
        images.zero_()

        class InfiniteGradient(nn.Module):
            def forward(self, batch):
                score = batch.sqrt().mean((1, 2, 3))
                return torch.stack([-score, score, *[score * 0 - 100] * 8], dim=1)

        model = InfiniteGradient()
        initial = images
    with pytest.raises((ValueError, RuntimeError), match="finite|label|perturbation"):
        adversarial.pgd_linf(
            model,
            images,
            labels,
            adversarial.PGDConfig(steps=1),
            generator=torch.Generator().manual_seed(0),
            initial_adversarial=initial,
        )


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    model = ThresholdModel()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "protocol": {
                "dataset": "CIFAR10",
                "model": "CifarResNet18-v1",
                "config": asdict(TrainingConfig()),
                "split_sha256": "test-split",
            },
            "epoch": 199,
            "validation_accuracy": 0.961,
        },
        checkpoint,
    )
    _, checksum = adversarial.load_selected_checkpoint(checkpoint)
    labels = np.arange(10000, dtype=np.int64) % 2
    logits = np.full((10000, 10), -100, dtype=np.float32)
    logits[np.arange(10000), labels] = 1
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        indices=np.arange(10000),
        labels=labels,
        logits=logits,
        predicted_labels=labels,
    )
    reference = tmp_path / "clean-test-results.zip"
    with ZipFile(reference, "w") as archive:
        archive.writestr("clean-test-evaluation/predictions.npz", buffer.getvalue())
        archive.writestr(
            "clean-test-evaluation/metrics.json",
            json.dumps(
                {
                    "dataset": "CIFAR10",
                    "split": "test",
                    "num_examples": 10000,
                    "checkpoint_sha256": checksum,
                    "accuracy": 1.0,
                }
            ),
        )

    class TestDataset(Dataset):
        targets = labels.tolist()

        def __len__(self):
            return 10000

        def __getitem__(self, index):
            label = int(labels[index])
            return torch.full((3, 32, 32), 0.49 if label == 0 else 0.51), label

    monkeypatch.setattr(adversarial, "CifarResNet18", lambda: model)
    monkeypatch.setattr(adversarial, "CIFAR10", lambda *args, **kwargs: TestDataset())
    return checkpoint, reference, model


def test_pilot_saves_indexed_results_and_cannot_be_exported_as_full_test(tmp_path, inputs):
    checkpoint, reference, model = inputs
    output = tmp_path / "pilot"
    before = checkpoint.read_bytes(), reference.read_bytes()
    metrics = adversarial.evaluate_pgd_checkpoint(
        checkpoint,
        clean_results_zip=reference,
        data_dir=tmp_path / "data",
        output_dir=output,
        sample_limit=4,
        batch_size=2,
        num_workers=0,
        device_name="cpu",
    )
    assert metrics["scope"] == "pilot" and metrics["num_examples"] == 4
    assert metrics["clean_accuracy"] == 1.0
    assert metrics["attacks"]["pgd20"]["robust_accuracy"] == 0.0
    assert metrics["attacks"]["pgd50"]["robust_accuracy"] == 0.0
    with np.load(output / "predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["indices"], np.arange(4))
        np.testing.assert_array_equal(saved["labels"], [0, 1, 0, 1])
        assert not saved["pgd20_robust"].any() and not saved["pgd50_robust"].any()
        for phase in ("clean", "pgd20", "pgd50"):
            np.testing.assert_array_equal(
                saved[f"{phase}_predicted_labels"], saved[f"{phase}_logits"].argmax(1)
            )
    assert not model.training
    assert (checkpoint.read_bytes(), reference.read_bytes()) == before
    assert (output / "adversarial-examples.png").is_file()
    with pytest.raises(ValueError, match="full"):
        adversarial.export_pgd_results(output, tmp_path / "pgd-results.zip")
    with pytest.raises(FileExistsError, match="nonempty"):
        adversarial.evaluate_pgd_checkpoint(
            checkpoint,
            clean_results_zip=reference,
            data_dir=tmp_path,
            output_dir=output,
        )


def test_full_test_covers_all_indices_and_standalone_export_preserves_valid_zip(
    tmp_path, inputs, monkeypatch
):
    checkpoint, reference, _ = inputs
    calls = []

    def attack(model, images, labels, config, *, generator, initial_adversarial=None):
        calls.append((config.steps, config.restarts, len(labels)))
        candidate = 1 - images if initial_adversarial is None else initial_adversarial
        with torch.no_grad():
            return candidate, model(candidate)

    monkeypatch.setattr(adversarial, "pgd_linf", attack)
    output = tmp_path / "full"
    metrics = adversarial.evaluate_pgd_checkpoint(
        checkpoint,
        clean_results_zip=reference,
        data_dir=tmp_path,
        output_dir=output,
        batch_size=333,
        num_workers=0,
        device_name="cpu",
    )
    assert metrics["scope"] == "full_test" and metrics["num_examples"] == 10000
    assert sum(count for steps, _, count in calls if steps == 20) == 10000
    assert sum(count for steps, restarts, count in calls if (steps, restarts) == (50, 3)) == 10000
    with np.load(output / "predictions.npz", allow_pickle=False) as saved:
        full = {key: saved[key].copy() for key in saved.files}
        np.testing.assert_array_equal(full["indices"], np.arange(10000))
        assert full["clean_logits"].shape == full["pgd50_logits"].shape == (10000, 10)
    cells = notebook_cells(tmp_path)
    namespace = {}
    target = tmp_path / "working/pgd-evaluation"
    target.parent.mkdir(parents=True)
    output.rename(target)
    exec(compile(cells["pgd-export"], "pgd-export", "exec"), namespace)
    destination = namespace["destination"]
    valid_zip = destination.read_bytes()
    with ZipFile(destination) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 4
    full["pgd50_robust"][0] = True
    np.savez_compressed(target / "predictions.npz", **full)
    with pytest.raises(ValueError):
        exec(compile(cells["pgd-export"], "pgd-export", "exec"), {})
    assert destination.read_bytes() == valid_zip


def test_label_mismatch_fails_before_attacks_or_output(tmp_path, inputs, monkeypatch):
    checkpoint, reference, _ = inputs

    class BadDataset:
        targets = [0] * 10000

        def __len__(self):
            return 10000

    monkeypatch.setattr(adversarial, "CIFAR10", lambda *args, **kwargs: BadDataset())
    output = tmp_path / "bad"
    with pytest.raises(ValueError, match="labels"):
        adversarial.evaluate_pgd_checkpoint(
            checkpoint,
            clean_results_zip=reference,
            data_dir=tmp_path,
            output_dir=output,
            sample_limit=2,
            num_workers=0,
            device_name="cpu",
        )
    assert not output.exists()


def notebook_cells(tmp_path):
    notebook = json.loads(
        (
            Path(__file__).resolve().parents[1] / "notebooks/04_kaggle_pgd_evaluation.ipynb"
        ).read_text()
    )
    return {
        tag: "".join(cell["source"])
        .replace('Path("/kaggle/input")', f"Path({str(tmp_path / 'input')!r})")
        .replace('Path("/kaggle/working")', f"Path({str(tmp_path / 'working')!r})")
        for cell in notebook["cells"]
        for tag in cell["metadata"].get("tags", [])
    }


@pytest.mark.parametrize("expanded", [False, True])
def test_notebook_restores_model_and_clean_reference(tmp_path, inputs, expanded):
    checkpoint, reference, _ = inputs
    root = tmp_path / "input"
    root.mkdir()
    backup = root / "baseline-results.zip"
    with ZipFile(backup, "w") as archive:
        archive.write(checkpoint, "baseline-seed0/best.pt")
    (root / reference.name).write_bytes(reference.read_bytes())
    if expanded:
        for path in list(root.glob("*.zip")):
            with ZipFile(path) as archive:
                archive.extractall(root)
            path.unlink()
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    namespace = {"input_root": root, "working_root": tmp_path / "working"}
    exec(compile(notebook_cells(tmp_path)["pgd-reference"], "pgd-reference", "exec"), namespace)
    assert namespace["checkpoint_file"].read_bytes() == checkpoint.read_bytes()
    assert namespace["clean_metrics"]["accuracy"] == 1.0
    assert {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("unsafe", [False, True])
def test_notebook_rejects_missing_or_unsafe_project(tmp_path, unsafe):
    if unsafe:
        root = tmp_path / "input"
        root.mkdir()
        with ZipFile(root / "project-source.zip", "w") as archive:
            archive.writestr("../escape", "unsafe")
    with pytest.raises(ValueError if unsafe else FileNotFoundError):
        exec(compile(notebook_cells(tmp_path)["pgd-project"], "pgd-project", "exec"), {})
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("expanded", [False, True])
def test_notebook_installs_latest_intact_or_expanded_project(tmp_path, monkeypatch, expanded):
    root = tmp_path / "input"
    root.mkdir()
    source = root / "project-source.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("pyproject.toml", "[project]\nname = 'test'\n")
        archive.writestr("configs/baseline.json", "{}")
        archive.writestr("src/robust_image_classification/adversarial.py", "# PGD source\n")
    if expanded:
        with ZipFile(source) as archive:
            archive.extractall(root / "expanded")
        source.unlink()
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    namespace = {}
    exec(compile(notebook_cells(tmp_path)["pgd-project"], "pgd-project", "exec"), namespace)
    project = namespace["project"]
    assert (
        project / "src/robust_image_classification/adversarial.py"
    ).read_text() == "# PGD source\n"
    assert len(calls) == 1 and calls[0][0][-1] == str(project) and calls[0][1]["check"]
    assert {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
