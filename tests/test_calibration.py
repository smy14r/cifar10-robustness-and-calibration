import csv
import io
import json
from dataclasses import asdict
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import TensorDataset

from robust_image_classification import calibration
from robust_image_classification.adversarial import PGDConfig
from robust_image_classification.augmix import load_baseline_scores, write_comparison
from robust_image_classification.corruptions import CORRUPTIONS
from robust_image_classification.data import augmix_protocol, load_or_create_split
from robust_image_classification.train import TrainingConfig


@pytest.fixture(autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_metrics_match_hand_calculation_and_temperature_preserves_classes():
    probabilities = np.array([[0.8, 0.1, *[0.0125] * 8]] * 3)
    logits, labels = np.log(probabilities), np.array([0, 0, 1])
    values = calibration.calibration_metrics(logits, labels)
    assert values["accuracy"] == pytest.approx(2 / 3)
    assert values["nll"] == pytest.approx(np.log(2.5))
    assert values["ece"] == pytest.approx(0.8 - 2 / 3)
    assert values["brier"] == pytest.approx((2 * 0.05125 + 1.45125) / 3)
    for temperature in (0.1, 2, 100):
        changed = calibration.calibration_metrics(logits, labels, temperature=temperature)
        assert changed["accuracy"] == values["accuracy"]
    sharp = np.full((1, 10), -1000.0)
    sharp[0, 0] = 1000
    extreme = calibration.calibration_metrics(sharp, np.array([1]))
    assert extreme["nll"] == 2000 and extreme["ece"] == 1 and extreme["brier"] == 2


def test_positive_temperature_fit_reduces_validation_nll_without_changing_accuracy():
    probabilities = np.array([[0.99, *[0.01 / 9] * 9]] * 100)
    logits, labels = np.log(probabilities), np.array([0] * 80 + [1] * 20)
    before = logits.copy()
    fit = calibration.fit_temperature(logits, labels)
    after = calibration.calibration_metrics(logits, labels, temperature=fit["temperature"])
    assert np.array_equal(before, logits)
    assert np.isfinite(fit["temperature"]) and fit["temperature"] > 1
    assert fit["validation_nll_after"] < fit["validation_nll_before"] - 0.1
    assert after["accuracy"] == 0.8 and after["ece"] < 1e-5


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_invalid_temperature_is_rejected(temperature):
    with pytest.raises(ValueError, match="positive and finite"):
        calibration.calibration_metrics(np.zeros((1, 10)), np.array([0]), temperature=temperature)


@pytest.mark.parametrize("invalid", ["empty", "nan", "float-labels", "wrong-classes"])
def test_invalid_calibration_predictions_are_rejected(invalid):
    logits, labels = np.zeros((2, 10)), np.array([0, 1])
    if invalid == "empty":
        logits, labels = logits[:0], labels[:0]
    elif invalid == "nan":
        logits[0, 0] = np.nan
    elif invalid == "float-labels":
        labels = labels.astype(float)
    else:
        logits = logits[:, :9]
    with pytest.raises(ValueError, match="ten-class"):
        calibration.fit_temperature(logits, labels)


def test_extreme_temperature_cannot_silently_collapse_probability_argmax():
    logits = np.zeros((1, 10))
    logits[0, 5] = 1
    with pytest.raises(ValueError, match="collapsed class distinctions"):
        calibration.calibration_metrics(logits, np.array([5]), temperature=1e300)


@pytest.fixture
def workflow_inputs(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    split = tmp_path / "split.json"
    _, indices = load_or_create_split(
        split,
        dataset="CIFAR10",
        size=50000,
        train_size=45000,
        seed=42,
    )
    images = torch.zeros(50000, 3)
    labels = torch.where(torch.arange(50000) % 10 < 8, 0, 1)
    dataset = TensorDataset(images, labels)
    monkeypatch.setattr(calibration, "CIFAR10", lambda *args, **kwargs: dataset)
    model = nn.Linear(3, 10)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
        model.bias[0] = 4
    monkeypatch.setattr(calibration, "CifarResNet18", lambda: nn.Linear(3, 10))
    protocol = {
        "config": asdict(TrainingConfig()),
        "dataset": "CIFAR10",
        "model": "CifarResNet18-v1",
        "split_sha256": calibration.hashlib.sha256(split.read_bytes()).hexdigest(),
    }
    png = io.BytesIO()
    Image.new("RGB", (2, 2)).save(png, format="PNG")
    test_labels = labels[:10000].numpy()

    def pack_array(**arrays):
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return buffer.getvalue()

    def pack(name, members):
        with ZipFile(inputs / name, "w") as archive:
            for member, payload in members.items():
                archive.writestr(
                    member, json.dumps(payload) if isinstance(payload, dict) else payload
                )

    all_members = {}
    for method in calibration.METHODS:
        current = dict(protocol)
        if method == "augmix":
            current["training_method"] = augmix_protocol()
        state = model.state_dict()
        if method == "augmix":
            state = {key: value.clone() for key, value in state.items()}
            state["bias"][0] = 5
        selection = int((labels[indices] == 0).sum()) / 5000
        checkpoint = {
            "model": state,
            "protocol": current,
            "epoch": 199,
            "validation_accuracy": selection,
        }
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        checksum = calibration.hashlib.sha256(buffer.getvalue()).hexdigest()
        summary = {
            "completed_epochs": 200,
            "best_epoch": 199,
            "best_validation_accuracy": selection,
            "smoke_test": False,
        }
        pack(
            f"{method if method == 'baseline' else 'augmix'}-results.zip",
            {
                f"{method}-seed0/best.pt": buffer.getvalue(),
                f"{method}-seed0/summary.json": summary,
                "splits/cifar10-seed42.json": split.read_bytes(),
            },
        )
        logits = np.zeros((10000, 10), dtype=np.float32)
        logits[:, 0] = 4 if method == "baseline" else 5
        predicted = logits.argmax(1)
        clean = {
            "dataset": "CIFAR10",
            "split": "test",
            "num_examples": 10000,
            "accuracy": 0.8,
            "checkpoint_sha256": checksum,
            "checkpoint_epoch": 199,
            "protocol": current,
            "cross_entropy": calibration.calibration_metrics(logits, test_labels)["nll"],
        }
        clean_members = {
            "clean-test-evaluation/metrics.json": clean,
            "clean-test-evaluation/predictions.npz": pack_array(
                indices=np.arange(10000),
                labels=test_labels,
                logits=logits,
                predicted_labels=predicted,
            ),
        }
        attacked = logits.copy()
        attacked[test_labels == 0, 0] = 0
        attacked[test_labels == 0, 1] = 5
        pgd_arrays = {
            "indices": np.arange(10000),
            "labels": test_labels,
            "clean_logits": logits,
            "clean_predicted_labels": predicted,
            "clean_correct": predicted == test_labels,
        }
        attacks = {}
        for name, config in (("pgd20", PGDConfig()), ("pgd50", PGDConfig(steps=50, restarts=3))):
            pgd_arrays.update(
                {
                    f"{name}_logits": attacked,
                    f"{name}_predicted_labels": attacked.argmax(1),
                    f"{name}_robust": attacked.argmax(1) == test_labels,
                }
            )
            attacks[name] = {
                "config": asdict(config),
                "robust_accuracy": 0.0,
                "accuracy_drop_percentage_points": 80.0,
                "max_linf": 0.0,
                "attack_success_rate_on_clean_correct": 1.0,
            }
        pgd = {
            "scope": "full_test",
            "dataset": "CIFAR10",
            "split": "test",
            "num_examples": 10000,
            "clean_accuracy": 0.8,
            "reference_clean_accuracy": 0.8,
            "checkpoint_sha256": checksum,
            "checkpoint_epoch": 199,
            "protocol": current,
            "attacks": attacks,
        }
        pgd_members = {
            "pgd-evaluation/metrics.json": pgd,
            "pgd-evaluation/predictions.npz": pack_array(**pgd_arrays),
            "pgd-evaluation/accuracy-comparison.png": png.getvalue(),
            "pgd-evaluation/adversarial-examples.png": png.getvalue(),
        }
        mean = 0.6 if method == "baseline" else 0.7
        corruption = {
            "dataset": "CIFAR10-C",
            "num_conditions": 75,
            "clean_accuracy": 0.8,
            "mean_corruption_accuracy": mean,
            "checkpoint_sha256": checksum,
            "checkpoint_epoch": 199,
            "protocol": current,
        }
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(("corruption", "severity", "num_examples", "accuracy"))
        writer.writerows(
            (name, level, 10000, mean) for name in CORRUPTIONS for level in range(1, 6)
        )
        corruption_members = {
            "corruption-evaluation/summary.json": corruption,
            "corruption-evaluation/corruptions.csv": csv_buffer.getvalue(),
        }
        if method == "baseline":
            pack("clean-test-results.zip", clean_members)
            pack("pgd-results.zip", pgd_members)
            pack("corruption-results.zip", corruption_members)
        else:
            baseline = load_baseline_scores(
                inputs / "clean-test-results.zip",
                inputs / "corruption-results.zip",
                inputs / "pgd-results.zip",
            )
            comparison = write_comparison(baseline, clean, corruption, pgd, tmp_path / "comparison")
            all_members = {
                **clean_members,
                **pgd_members,
                **corruption_members,
                "baseline-scores.json": baseline,
                "comparison.csv": comparison.read_bytes(),
            }
    pack(
        "augmix-evaluation-results.zip",
        {f"augmix-evaluation/{name}": content for name, content in all_members.items()},
    )
    return inputs


@pytest.mark.parametrize("expanded", [False, True])
def test_full_workflow_fits_only_original_validation_and_exports_verified_report(
    tmp_path, workflow_inputs, expanded
):
    if expanded:
        for path in workflow_inputs.glob("*.zip"):
            with ZipFile(path) as archive:
                archive.extractall(workflow_inputs / path.stem)
            path.unlink()
    before = {path: path.read_bytes() for path in workflow_inputs.rglob("*") if path.is_file()}
    output = tmp_path / "results"
    archive = calibration.run_calibration(
        workflow_inputs,
        data_dir=tmp_path / "data",
        output_dir=output,
        device_name="cpu",
    )
    assert all(path.read_bytes() == content for path, content in before.items())
    with ZipFile(archive) as saved:
        assert len(saved.namelist()) == 17 and saved.testzip() is None
    report = (output / "final-report.md").read_text()
    assert "No model retraining" in report and "not a new calibrated-model attack" in report
    for method in calibration.METHODS:
        record = json.loads((output / method / "calibration.json").read_text())
        assert record["fit"]["validation_nll_after"] <= record["fit"]["validation_nll_before"]
        for values in record["metrics"].values():
            assert values["uncalibrated"]["accuracy"] == values["calibrated"]["accuracy"]
    before_export = archive.read_bytes()
    record_path = output / "augmix/calibration.json"
    record = json.loads(record_path.read_text())
    record["fit"]["temperature"] = 0.1
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="temperature"):
        calibration.export_calibration_results(output, archive)
    assert archive.read_bytes() == before_export
