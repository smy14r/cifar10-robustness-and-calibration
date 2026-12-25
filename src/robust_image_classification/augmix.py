import csv
import hashlib
import io
import json
import math
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from robust_image_classification.adversarial import PGDConfig
from robust_image_classification.corruptions import CORRUPTIONS, load_clean_reference
from robust_image_classification.data import augmix_protocol, load_or_create_split
from robust_image_classification.evaluate import load_selected_checkpoint
from robust_image_classification.train import TrainingConfig


def validate_augmix_run(experiment: Path, *, allow_partial: bool = False) -> dict:
    run = experiment / "augmix-seed0"
    split = experiment / "splits/cifar10-seed42.json"
    required = [run / name for name in ("config.json", "last.pt", "best.pt", "history.csv")]
    missing = [str(path) for path in [*required, split] if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete AugMix backup; missing: " + ", ".join(missing))
    protocol = json.loads(required[0].read_text())
    if (
        protocol.get("training_method") != augmix_protocol()
        or protocol["dataset"] != "CIFAR10"
        or protocol["model"] != "CifarResNet18-v1"
    ):
        raise ValueError("Expected an AugMix augmentation-only CIFAR-10 run, not the baseline.")
    config = TrainingConfig(**protocol["config"])
    if config.seed != 0 or config.split_seed != 42:
        raise ValueError("This AugMix workflow requires training seed 0 and split seed 42.")
    if hashlib.sha256(split.read_bytes()).hexdigest() != protocol["split_sha256"]:
        raise ValueError("AugMix split hash does not match the checkpoint protocol.")
    load_or_create_split(split, dataset="CIFAR10", size=50000, train_size=45000, seed=42)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    best, _ = load_selected_checkpoint(run / "best.pt")
    if last["protocol"] != protocol or best["protocol"] != protocol:
        raise ValueError("AugMix checkpoint configuration differs from the saved protocol.")
    epoch = last["epoch"]
    if type(epoch) is not int or not 1 <= epoch <= config.epochs:
        raise ValueError("Invalid AugMix completed epoch.")
    if last["scheduler"]["T_max"] != config.epochs:
        raise ValueError("AugMix resume must preserve the original cosine epoch budget.")
    with (run / "history.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != epoch or [int(row["epoch"]) for row in rows] != list(range(1, epoch + 1)):
        raise ValueError("AugMix history must contain every completed epoch exactly once.")
    for row in rows:
        for name in ("training_loss", "validation_loss", "epoch_seconds", "learning_rate"):
            if not math.isfinite(float(row[name])) or float(row[name]) < 0:
                raise ValueError("AugMix history contains invalid losses or timings.")
        for name in ("training_accuracy", "validation_accuracy"):
            if not math.isfinite(float(row[name])) or not 0 <= float(row[name]) <= 1:
                raise ValueError("AugMix history contains invalid accuracies.")
    selected = max(rows, key=lambda row: float(row["validation_accuracy"]))
    if (
        best["epoch"] != int(selected["epoch"])
        or best["validation_accuracy"] != float(selected["validation_accuracy"])
        or last["best_epoch"] != best["epoch"]
        or last["best_accuracy"] != best["validation_accuracy"]
        or len(last["history"]) != epoch
    ):
        raise ValueError("AugMix best checkpoint must use validation accuracy with earliest ties.")
    for checkpoint in (last, best):
        if not checkpoint["model"] or not all(
            isinstance(value, torch.Tensor) and torch.isfinite(value).all().item()
            for value in checkpoint["model"].values()
        ):
            raise ValueError("AugMix checkpoint contains invalid model weights.")
    summary_file = run / "summary.json"
    complete = False
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text())
        complete = (
            epoch == config.epochs
            and summary["completed_epochs"] == epoch
            and not summary["smoke_test"]
            and summary["best_epoch"] == best["epoch"]
            and summary["best_validation_accuracy"] == best["validation_accuracy"]
        )
    if not complete and not allow_partial:
        raise ValueError(
            "AugMix training is not complete; use allow_partial=True only for recovery."
        )
    return {
        "complete": complete,
        "completed_epochs": epoch,
        "epoch_budget": config.epochs,
        "training_method": augmix_protocol(),
        "protocol": protocol,
    }


def export_augmix_backup(
    experiment: Path, destination: Path, *, allow_partial: bool = False
) -> Path:
    status = validate_augmix_run(experiment, allow_partial=allow_partial)
    run = experiment / "augmix-seed0"
    sources = sorted(
        path for path in run.rglob("*") if path.is_file() and not path.name.endswith(".tmp")
    )
    sources.append(experiment / "splits/cifar10-seed42.json")
    pilot = experiment / "pilot-summary.json"
    if pilot.is_file():
        sources.append(pilot)
    temporary = destination.with_suffix(".zip.tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, arcname=path.relative_to(experiment))
            archive.writestr("backup-status.json", json.dumps(status, indent=2) + "\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def plot_augmix_history(experiment: Path) -> Path:
    import matplotlib.pyplot as plt

    run = experiment / "augmix-seed0"
    with (run / "history.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No completed AugMix epochs to plot.")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for prefix, label in (("training", "Train"), ("validation", "Validation")):
        epochs = [int(row["epoch"]) for row in rows]
        axes[0].plot(epochs, [float(row[f"{prefix}_loss"]) for row in rows], label=label)
        axes[1].plot(epochs, [float(row[f"{prefix}_accuracy"]) for row in rows], label=label)
    for axis, label in zip(axes, ("Cross-entropy loss", "Accuracy"), strict=True):
        axis.set(xlabel="Epoch", ylabel=label)
        axis.legend()
    figure.suptitle("AugMix augmentation-only; no JSD consistency loss")
    figure.tight_layout()
    destination = run / "learning-curves.png"
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def load_baseline_scores(clean_zip: Path, corruption_zip: Path, pgd_zip: Path) -> dict:
    with ZipFile(clean_zip) as archive:
        clean = json.loads(archive.read("clean-test-evaluation/metrics.json"))
    with ZipFile(corruption_zip) as archive:
        corruption = json.loads(archive.read("corruption-evaluation/summary.json"))
        rows = list(
            csv.DictReader(
                io.StringIO(archive.read("corruption-evaluation/corruptions.csv").decode())
            )
        )
    with ZipFile(pgd_zip) as archive:
        pgd = json.loads(archive.read("pgd-evaluation/metrics.json"))
    if (
        clean["dataset"] != "CIFAR10"
        or clean["split"] != "test"
        or clean["num_examples"] != 10000
        or corruption["dataset"] != "CIFAR10-C"
        or corruption["num_conditions"] != 75
        or len(rows) != 75
        or pgd["scope"] != "full_test"
        or pgd["num_examples"] != 10000
        or "training_method" in clean["protocol"]
        or any(
            record["checkpoint_sha256"] != clean["checkpoint_sha256"]
            for record in (corruption, pgd)
        )
        or any(record["protocol"] != clean["protocol"] for record in (corruption, pgd))
        or corruption["clean_accuracy"] != clean["accuracy"]
        or pgd["clean_accuracy"] != clean["accuracy"]
    ):
        raise ValueError("Attach the three verified results from the same standard baseline.")
    load_clean_reference(clean_zip, clean["checkpoint_sha256"])
    conditions = {(row["corruption"], int(row["severity"])) for row in rows}
    if conditions != {(name, severity) for name in CORRUPTIONS for severity in range(1, 6)} or any(
        int(row["num_examples"]) != 10000 for row in rows
    ):
        raise ValueError("Baseline corruption results must cover all 75 complete conditions.")
    configurations = {
        "pgd20": asdict(PGDConfig()),
        "pgd50": asdict(PGDConfig(steps=50, restarts=3)),
    }
    if any(pgd["attacks"][name]["config"] != config for name, config in configurations.items()):
        raise ValueError("Baseline PGD results use a different attack configuration.")
    mean = float(np.mean([float(row["accuracy"]) for row in rows]))
    if not math.isclose(mean, corruption["mean_corruption_accuracy"], abs_tol=1e-12):
        raise ValueError("Baseline corruption summary differs from its CSV.")
    return {
        "protocol": clean["protocol"],
        "checkpoint_sha256": clean["checkpoint_sha256"],
        "clean_accuracy": clean["accuracy"],
        "mean_corruption_accuracy": mean,
        "pgd20_robust_accuracy": pgd["attacks"]["pgd20"]["robust_accuracy"],
        "pgd50_robust_accuracy": pgd["attacks"]["pgd50"]["robust_accuracy"],
        "pgd_configurations": configurations,
    }


def write_comparison(
    baseline: dict, clean: dict, corruption: dict, pgd: dict, output_dir: Path
) -> Path:
    protocol = dict(clean["protocol"])
    method = protocol.pop("training_method", None)
    if method != augmix_protocol() or protocol != baseline["protocol"]:
        raise ValueError(
            "AugMix and baseline training protocol, split, architecture or budget differ."
        )
    if any(
        record["checkpoint_sha256"] != clean["checkpoint_sha256"] for record in (corruption, pgd)
    ):
        raise ValueError("AugMix evaluations use different checkpoints.")
    if any(
        pgd["attacks"][name]["config"] != config
        for name, config in baseline["pgd_configurations"].items()
    ):
        raise ValueError("AugMix and baseline PGD attack configurations differ.")
    values = {
        "clean_accuracy": clean["accuracy"],
        "mean_corruption_accuracy": corruption["mean_corruption_accuracy"],
        "pgd20_robust_accuracy": pgd["attacks"]["pgd20"]["robust_accuracy"],
        "pgd50_robust_accuracy": pgd["attacks"]["pgd50"]["robust_accuracy"],
    }
    if not all(
        type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
        for value in [*values.values(), *[baseline[name] for name in values]]
    ):
        raise ValueError("Comparison accuracies must be finite and in [0, 1].")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "comparison.csv"
    temporary = destination.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "metric",
                    "baseline_accuracy",
                    "augmix_accuracy",
                    "delta_percentage_points",
                ),
            )
            writer.writeheader()
            for name, value in values.items():
                writer.writerow(
                    {
                        "metric": name,
                        "baseline_accuracy": baseline[name],
                        "augmix_accuracy": value,
                        "delta_percentage_points": 100 * (value - baseline[name]),
                    }
                )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
