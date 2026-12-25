import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from robust_image_classification.adversarial import export_pgd_results
from robust_image_classification.augmix import load_baseline_scores, write_comparison
from robust_image_classification.corruptions import CORRUPTIONS, load_clean_reference
from robust_image_classification.data import augmix_protocol, load_or_create_split
from robust_image_classification.evaluate import collect_predictions, load_selected_checkpoint
from robust_image_classification.model import CifarResNet18
from robust_image_classification.train import TrainingConfig, environment_metadata, select_device

LOGGER = logging.getLogger(__name__)
METHODS = ("baseline", "augmix")
SCOPES = ("validation", "clean", "pgd20", "pgd50")
METRICS = ("accuracy", "nll", "ece", "brier")
ECE_BINS = 15
PGD_FILES = (
    "metrics.json",
    "predictions.npz",
    "accuracy-comparison.png",
    "adversarial-examples.png",
)
CLEAN_FILES = ("metrics.json", "predictions.npz")
CORRUPTION_FILES = ("summary.json", "corruptions.csv")
INPUTS = {
    "baseline-results.zip": (
        "baseline-seed0/best.pt",
        "baseline-seed0/summary.json",
        "splits/cifar10-seed42.json",
    ),
    "augmix-results.zip": (
        "augmix-seed0/best.pt",
        "augmix-seed0/summary.json",
        "splits/cifar10-seed42.json",
    ),
    "clean-test-results.zip": tuple(f"clean-test-evaluation/{name}" for name in CLEAN_FILES),
    "pgd-results.zip": tuple(f"pgd-evaluation/{name}" for name in PGD_FILES),
    "corruption-results.zip": tuple(f"corruption-evaluation/{name}" for name in CORRUPTION_FILES),
    "augmix-evaluation-results.zip": (
        "augmix-evaluation/baseline-scores.json",
        "augmix-evaluation/comparison.csv",
        *[f"augmix-evaluation/clean-test-evaluation/{name}" for name in CLEAN_FILES],
        *[f"augmix-evaluation/pgd-evaluation/{name}" for name in PGD_FILES],
        *[f"augmix-evaluation/corruption-evaluation/{name}" for name in CORRUPTION_FILES],
    ),
}


def _arrays(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (
        logits.ndim != 2
        or logits.shape[1] != 10
        or not len(logits)
        or logits.dtype.kind not in "fi"
        or not np.isfinite(logits).all()
        or labels.shape != (len(logits),)
        or labels.dtype.kind not in "iu"
        or not ((labels >= 0) & (labels < 10)).all()
    ):
        raise ValueError("Expected nonempty finite ten-class logits and matching integer labels.")
    return logits.astype(np.float64), labels.astype(np.int64)


def _distribution(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite.")
    scaled = logits / temperature
    if not np.isfinite(scaled).all() or not np.array_equal(scaled.argmax(1), logits.argmax(1)):
        raise ValueError("Temperature scaling overflowed or changed a predicted class.")
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probabilities = np.exp(log_probabilities)
    if not np.array_equal(probabilities.argmax(1), logits.argmax(1)):
        raise ValueError("Temperature scaling collapsed class distinctions numerically.")
    return log_probabilities, probabilities


def _bins(probabilities: np.ndarray, correct: np.ndarray) -> list[tuple[float, float, int]]:
    confidence = probabilities.max(axis=1)
    assignments = np.minimum((confidence * ECE_BINS).astype(np.int64), ECE_BINS - 1)
    return [
        (float(confidence[selected].mean()), float(correct[selected].mean()), int(selected.sum()))
        for index in range(ECE_BINS)
        if (selected := assignments == index).any()
    ]


def calibration_metrics(
    logits: np.ndarray, labels: np.ndarray, *, temperature: float = 1.0
) -> dict[str, float]:
    logits, labels = _arrays(logits, labels)
    log_probabilities, probabilities = _distribution(logits, temperature)
    correct = logits.argmax(1) == labels
    targets = np.eye(10)[labels]
    values = {
        "accuracy": float(correct.mean()),
        "nll": float(-log_probabilities[np.arange(len(labels)), labels].mean()),
        "ece": sum(
            count / len(labels) * abs(confidence - accuracy)
            for confidence, accuracy, count in _bins(probabilities, correct)
        ),
        "brier": float(np.square(probabilities - targets).sum(axis=1).mean()),
    }
    if not all(math.isfinite(value) and value >= 0 for value in values.values()):
        raise RuntimeError("Non-finite or negative calibration metrics; no result can be exported.")
    return values


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict:
    logits, labels = _arrays(logits, labels)
    scores, targets = torch.from_numpy(logits), torch.from_numpy(labels)
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        max_iter=100,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        with torch.enable_grad():
            loss = nn.functional.cross_entropy(scores / log_temperature.exp(), targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite temperature-fitting objective.")
            loss.backward()
        return loss

    started = time.perf_counter()
    optimizer.step(closure)
    closure()
    temperature = log_temperature.detach().exp().item()
    gradient = log_temperature.grad
    if gradient is None or not torch.isfinite(gradient).item() or abs(gradient.item()) > 1e-6:
        raise RuntimeError("Temperature fitting did not converge; no fallback temperature is used.")
    before = calibration_metrics(logits, labels)
    after = calibration_metrics(logits, labels, temperature=temperature)
    if after["nll"] > before["nll"] + 1e-10:
        raise RuntimeError("Fitted temperature increased validation NLL.")
    return {
        "temperature": temperature,
        "validation_nll_before": before["nll"],
        "validation_nll_after": after["nll"],
        "gradient_abs": abs(gradient.item()),
        "fitting_seconds": time.perf_counter() - started,
        "objective": "clean_validation_nll",
        "optimizer": "float64_LBFGS_log_temperature",
    }


def _npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def _find_input(input_dir: Path, name: str, scratch: Path) -> Path:
    archives = sorted(input_dir.rglob(name))
    if len(archives) > 1:
        raise ValueError(f"Attach only one {name}.")
    if archives:
        return archives[0]
    members = INPUTS[name]
    parts = Path(members[0]).parts
    roots = []
    for candidate in input_dir.rglob(parts[-1]):
        if len(candidate.parents) < len(parts):
            continue
        root = candidate.parents[len(parts) - 1]
        if not all((root / member).is_file() for member in members):
            continue
        if name in ("clean-test-results.zip", "pgd-results.zip", "corruption-results.zip"):
            if "training_method" in json.loads(candidate.read_text())["protocol"]:
                continue
        roots.append(root)
    if len(roots) != 1:
        raise FileNotFoundError(f"Attach {name} or its complete expanded contents.")
    destination = scratch / name
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(roots[0] / member, arcname=member)
    return destination


def _stage(archive_path: Path, root: Path, members: tuple[str, ...], prefix: str = "") -> None:
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt input archive: {archive_path.name}")
        for member in members:
            destination = root / member.removeprefix(prefix)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))


def _validate_evaluation(root: Path, checkpoint: dict, checksum: str, scratch: Path) -> dict:
    clean = json.loads((root / "clean-test-evaluation/metrics.json").read_text())
    corruption = json.loads((root / "corruption-evaluation/summary.json").read_text())
    pgd = json.loads((root / "pgd-evaluation/metrics.json").read_text())
    if any(
        record["checkpoint_sha256"] != checksum
        or record["protocol"] != checkpoint["protocol"]
        or record["checkpoint_epoch"] != checkpoint["epoch"]
        for record in (clean, corruption, pgd)
    ):
        raise ValueError("Evaluation inputs do not match the selected model checkpoint.")
    reference = scratch / "clean-reference.zip"
    with ZipFile(reference, "w") as archive:
        for name in CLEAN_FILES:
            archive.write(
                root / "clean-test-evaluation" / name, arcname=f"clean-test-evaluation/{name}"
            )
    _, labels = load_clean_reference(reference, checksum)
    export_pgd_results(root / "pgd-evaluation", scratch / "checked-pgd.zip")
    saved_clean = _npz(root / "clean-test-evaluation/predictions.npz")
    saved_pgd = _npz(root / "pgd-evaluation/predictions.npz")
    if (
        not np.array_equal(saved_pgd["labels"], labels)
        or not np.array_equal(saved_pgd["indices"], saved_clean["indices"])
        or not np.array_equal(saved_pgd["clean_predicted_labels"], saved_clean["predicted_labels"])
        or pgd["clean_accuracy"] != clean["accuracy"]
        or corruption["clean_accuracy"] != clean["accuracy"]
    ):
        raise ValueError("Clean and PGD test predictions or corruption references differ.")
    if not math.isclose(
        calibration_metrics(saved_clean["logits"], labels)["nll"],
        clean["cross_entropy"],
        rel_tol=0,
        abs_tol=1e-7,
    ):
        raise ValueError("Clean loss differs from the saved logits.")
    with (root / "corruption-evaluation/corruptions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if (
        len(rows) != 75
        or corruption["num_conditions"] != 75
        or {(row["corruption"], int(row["severity"])) for row in rows}
        != {(name, level) for name in CORRUPTIONS for level in range(1, 6)}
        or any(int(row["num_examples"]) != 10000 for row in rows)
        or any(not 0 <= float(row["accuracy"]) <= 1 for row in rows)
    ):
        raise ValueError("Expected all 75 complete corruption conditions.")
    mean = float(np.mean([float(row["accuracy"]) for row in rows]))
    if not math.isclose(mean, corruption["mean_corruption_accuracy"], abs_tol=1e-12):
        raise ValueError("Corruption summary differs from its CSV.")
    return {
        "clean_accuracy": clean["accuracy"],
        "mean_corruption_accuracy": mean,
        "pgd20_robust_accuracy": pgd["attacks"]["pgd20"]["robust_accuracy"],
        "pgd50_robust_accuracy": pgd["attacks"]["pgd50"]["robust_accuracy"],
    }


def _scope_arrays(root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    validation, clean, pgd = (
        _npz(root / name)
        for name in (
            "validation.npz",
            "clean.npz",
            "pgd.npz",
        )
    )
    return {
        "validation": (validation["logits"], validation["labels"]),
        "clean": (clean["logits"], clean["labels"]),
        "pgd20": (pgd["pgd20_logits"], pgd["labels"]),
        "pgd50": (pgd["pgd50_logits"], pgd["labels"]),
    }


def _plot_reliability(root: Path, temperature: float) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
    for axis, (scope, (logits, labels)) in zip(axes, _scope_arrays(root).items(), strict=True):
        logits, labels = _arrays(logits, labels)
        axis.plot([0, 1], [0, 1], "--", color="gray")
        for label, value in (("Uncalibrated", 1.0), ("Calibrated", temperature)):
            _, probabilities = _distribution(logits, value)
            bins = _bins(probabilities, logits.argmax(1) == labels)
            axis.plot([row[0] for row in bins], [row[1] for row in bins], "o-", label=label)
        axis.set(title=scope, xlabel="Mean confidence", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Bin accuracy")
    axes[-1].legend()
    figure.suptitle(f"{root.name}: 15 equal-width bins; empty bins omitted")
    figure.tight_layout()
    figure.savefig(root / "reliability.png", dpi=150)
    plt.close(figure)


def _verified_records(output_dir: Path) -> dict:
    records = {}
    shared_indices, shared_labels, shared_test_labels = None, None, None
    for method in METHODS:
        root = output_dir / method
        record = json.loads((root / "calibration.json").read_text())
        protocol = record["protocol"]
        config = TrainingConfig(**protocol["config"])
        _, indices = load_or_create_split(
            root / "split.json",
            dataset="CIFAR10",
            size=50000,
            train_size=45000,
            seed=config.split_seed,
        )
        if (
            hashlib.sha256((root / "split.json").read_bytes()).hexdigest()
            != protocol["split_sha256"]
        ):
            raise ValueError("Calibration split checksum differs from the checkpoint protocol.")
        if config != TrainingConfig() or record["fit"]["objective"] != "clean_validation_nll":
            raise ValueError("Expected the original experiment and validation-only fit.")
        if (
            protocol["dataset"] != "CIFAR10"
            or protocol["model"] != "CifarResNet18-v1"
            or type(record["checkpoint_epoch"]) is not int
            or not 1 <= record["checkpoint_epoch"] <= 200
        ):
            raise ValueError("Invalid selected-model calibration metadata.")
        validation, clean, pgd = (
            _npz(root / name)
            for name in (
                "validation.npz",
                "clean.npz",
                "pgd.npz",
            )
        )
        if (
            not np.array_equal(validation["indices"], indices)
            or len(indices) != 5000
            or not np.array_equal(clean["indices"], np.arange(10000))
            or not np.array_equal(pgd["indices"], clean["indices"])
            or not np.array_equal(pgd["labels"], clean["labels"])
            or not np.array_equal(pgd["clean_predicted_labels"], clean["predicted_labels"])
            or not np.array_equal(clean["predicted_labels"], clean["logits"].argmax(1))
        ):
            raise ValueError("Expected all original validation and ordered test images.")
        masks = {}
        for name in ("clean", "pgd20", "pgd50"):
            scores, targets = _arrays(pgd[f"{name}_logits"], pgd["labels"])
            predictions = pgd[f"{name}_predicted_labels"]
            mask = pgd["clean_correct" if name == "clean" else f"{name}_robust"]
            if (
                not np.array_equal(predictions, scores.argmax(1))
                or mask.dtype.kind != "b"
                or mask.shape != (10000,)
                or not np.array_equal(mask, predictions == targets)
            ):
                raise ValueError("Invalid stored PGD predictions or masks.")
            masks[name] = mask
        if np.any(masks["pgd20"] & ~masks["clean"]) or np.any(masks["pgd50"] & ~masks["pgd20"]):
            raise ValueError("Stored stronger attacks lost earlier failures.")
        if method == "baseline":
            shared_indices, shared_labels, shared_test_labels = (
                validation["indices"],
                validation["labels"],
                clean["labels"],
            )
            if "training_method" in protocol:
                raise ValueError("Baseline calibration must use the standard checkpoint.")
        else:
            common = dict(protocol)
            if common.pop("training_method", None) != augmix_protocol():
                raise ValueError("AugMix calibration requires augmentation-only weights.")
            if (
                common != records["baseline"]["protocol"]
                or not np.array_equal(validation["indices"], shared_indices)
                or not np.array_equal(validation["labels"], shared_labels)
                or not np.array_equal(clean["labels"], shared_test_labels)
                or record["checkpoint_sha256"] == records["baseline"]["checkpoint_sha256"]
            ):
                raise ValueError("Methods must share the experiment, but have distinct weights.")
        fitted = fit_temperature(validation["logits"], validation["labels"])
        if not math.isclose(
            fitted["temperature"], record["fit"]["temperature"], rel_tol=1e-6, abs_tol=1e-8
        ):
            raise ValueError("Stored temperature does not reproduce the validation-only fit.")
        for scope, (logits, labels) in _scope_arrays(root).items():
            if len(labels) != (5000 if scope == "validation" else 10000):
                raise ValueError("Incomplete calibration predictions.")
            for state, temperature in (
                ("uncalibrated", 1.0),
                ("calibrated", record["fit"]["temperature"]),
            ):
                actual = calibration_metrics(logits, labels, temperature=temperature)
                if any(
                    not math.isclose(
                        actual[key], record["metrics"][scope][state][key], rel_tol=0, abs_tol=1e-8
                    )
                    for key in METRICS
                ):
                    raise ValueError("Calibration metrics differ from saved predictions.")
            if (
                record["metrics"][scope]["uncalibrated"]["accuracy"]
                != (record["metrics"][scope]["calibrated"]["accuracy"])
            ):
                raise ValueError("Calibration changed accuracy.")
        if not math.isclose(
            record["metrics"]["validation"]["uncalibrated"]["accuracy"],
            record["selection_validation_accuracy"],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError("Validation predictions differ from checkpoint-selection accuracy.")
        if any(
            not math.isclose(
                record["fit"][f"validation_nll_{suffix}"],
                record["metrics"]["validation"][state]["nll"],
                rel_tol=0,
                abs_tol=1e-8,
            )
            for suffix, state in (("before", "uncalibrated"), ("after", "calibrated"))
        ):
            raise ValueError("Fit metadata differs from validation NLL.")
        for scope, key in (
            ("clean", "clean_accuracy"),
            ("pgd20", "pgd20_robust_accuracy"),
            ("pgd50", "pgd50_robust_accuracy"),
        ):
            if record["metrics"][scope]["uncalibrated"]["accuracy"] != record["benchmark"][key]:
                raise ValueError("Benchmark accuracy differs from raw test predictions.")
        with (root / "corruptions.csv").open() as handle:
            conditions = list(csv.DictReader(handle))
        if (
            len(conditions) != 75
            or {(row["corruption"], int(row["severity"])) for row in conditions}
            != {(name, level) for name in CORRUPTIONS for level in range(1, 6)}
            or any(int(row["num_examples"]) != 10000 for row in conditions)
            or any(not 0 <= float(row["accuracy"]) <= 1 for row in conditions)
            or not math.isclose(
                float(np.mean([float(row["accuracy"]) for row in conditions])),
                record["benchmark"]["mean_corruption_accuracy"],
                rel_tol=0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("Report corruption accuracy differs from its complete CSV.")
        records[method] = record
    return records


def _score_rows(records: dict) -> list[dict]:
    return [
        {
            "method": method,
            "scope": scope,
            "state": state,
            "temperature": 1.0 if state == "uncalibrated" else record["fit"]["temperature"],
            "num_examples": 5000 if scope == "validation" else 10000,
            **record["metrics"][scope][state],
        }
        for method, record in records.items()
        for scope in SCOPES
        for state in ("uncalibrated", "calibrated")
    ]


def _report(records: dict) -> str:
    lines = [
        "# Baseline vs AugMix: Robustness and Calibration",
        "",
        "## Scope",
        "",
        "Two CIFAR ResNet-18 models, seed 0, the same 45,000/5,000 split and 200 training epochs.",
        "AugMix is augmentation-only, not the three-view/JSD method.",
        "This report covers the completed baseline and AugMix study.",
        "",
        "## Robustness results",
        "",
        "| Model | Selected epoch | Clean accuracy | Mean corruption accuracy | PGD20 | "
        "Cumulative PGD20 + PGD50 x3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, record in records.items():
        scores = record["benchmark"]
        lines.append(
            f"| {method} | {record['checkpoint_epoch']} | {100 * scores['clean_accuracy']:.2f}% | "
            f"{100 * scores['mean_corruption_accuracy']:.2f}% | "
            f"{100 * scores['pgd20_robust_accuracy']:.2f}% | "
            f"{100 * scores['pgd50_robust_accuracy']:.2f}% |"
        )
    delta = 100 * (
        records["augmix"]["benchmark"]["mean_corruption_accuracy"]
        - records["baseline"]["benchmark"]["mean_corruption_accuracy"]
    )
    lines += [
        "",
        f"AugMix changes mean corruption accuracy by {delta:+.4f} percentage points.",
        "Strong-PGD results demonstrate vulnerability, not a robustness certificate.",
        "",
        "## Calibration protocol",
        "",
        "One positive scalar temperature per model minimizes NLL on the original 5,000 clean",
        "validation images only. No model retraining, test fitting or attack-specific tuning.",
        "Fit: float64 LBFGS on log-temperature. ECE: 15 equal-width top-label confidence bins",
        "[i/15, (i+1)/15), with the final bin including 1; empty bins contribute zero weight.",
        "Brier: mean sum of squared probability errors across all 10 classes (not divided by 10).",
        "",
        "| Model | Temperature | Validation NLL before | Validation NLL after |",
        "|---|---:|---:|---:|",
    ]
    for method, record in records.items():
        fit = record["fit"]
        lines.append(
            f"| {method} | {fit['temperature']:.6f} | {fit['validation_nll_before']:.6f} | "
            f"{fit['validation_nll_after']:.6f} |"
        )
    lines += [
        "",
        "## Test confidence metrics",
        "",
        "| Model | Scope | State | Accuracy | NLL | ECE | Brier |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in _score_rows(records):
        if row["scope"] != "validation":
            lines.append(
                f"| {row['method']} | {row['scope']} | {row['state']} | "
                f"{100 * row['accuracy']:.2f}% | {row['nll']:.6f} | {row['ece']:.6f} | "
                f"{row['brier']:.6f} |"
            )
    lines += ["", "## Findings", ""]
    for method, record in records.items():
        before, after = (
            record["metrics"]["clean"][state]
            for state in (
                "uncalibrated",
                "calibrated",
            )
        )
        lines.append(
            f"- {method}: clean NLL {before['nll']:.6f} -> {after['nll']:.6f}; "
            f"ECE {before['ece']:.6f} -> {after['ece']:.6f}."
        )
    lines += [
        "- Every predicted class and accuracy is unchanged by the positive temperature.",
        "- Lower validation NLL does not guarantee better test confidence metrics.",
        "",
        "Calibrated ECE on the fixed cumulative-PGD50 predictions:",
        *[
            f"- {method}: {100 * record['metrics']['pgd50']['calibrated']['ece']:.4f}%."
            for method, record in records.items()
        ],
        "Temperature scaling is not an adversarial defense; the original attack failures remain.",
        "",
        "## Reliability plots",
        "",
        "Empty bins are omitted; nonempty bins can contain very different image counts.",
        "Sparse bins can look noisy, while aggregate ECE weights each bin by its count.",
        "",
        "![Baseline reliability plots](baseline/reliability.png)",
        "",
        "![AugMix reliability plots](augmix/reliability.png)",
        "",
        "Validation inference uses the fixed checkpoints on the recorded device; clean and PGD",
        "test logits are reused from the original evaluation archives. Runtime versions and",
        "device metadata are recorded in each model's calibration.json.",
        "",
        "## Limitations and future work",
        "",
        "- One training seed per method; no multi-seed uncertainty estimates.",
        "- The same validation split was used for checkpoint selection and temperature fitting.",
        "- PGD logits are reused from attacks on the uncalibrated models. This is post-hoc",
        "  confidence evaluation on fixed attacked predictions, not a new calibrated-model attack.",
        "- Corruption accuracy is included, but corruption calibration is not: per-image",
        "  corruption logits were not saved. Raw adversarial pixels are also unavailable.",
        "- Full adversarial training, abstention and multiple seeds are deferred.",
        "- Model weights stay in their original backups, not in this calibration export.",
        "",
    ]
    return "\n".join(lines)


def export_calibration_results(output_dir: Path, destination: Path) -> Path:
    records = _verified_records(output_dir)
    summary = json.loads((output_dir / "summary.json").read_text())
    if (
        summary["scope"] != "two_method_robustness_and_clean_fixed_PGD_calibration"
        or summary["validation_examples_per_model"] != 5000
        or summary["test_examples_per_scope"] != 10000
        or summary["ece_bins"] != ECE_BINS
        or summary["brier_definition"] != "mean_sum_of_10_class_squared_errors"
        or summary["classifier_retraining"]
        or summary["corruption_calibration"]
        or summary["fresh_calibrated_model_PGD"]
        or set(summary["input_archives_sha256"]) != set(INPUTS)
    ):
        raise ValueError("Calibration summary contradicts the reduced-scope protocol.")
    expected_rows = _score_rows(records)
    with (output_dir / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 16:
        raise ValueError("Calibration export requires all 16 method/scope/state scores.")
    for row, expected in zip(rows, expected_rows, strict=True):
        if any(row[key] != expected[key] for key in ("method", "scope", "state")) or any(
            not math.isclose(float(row[key]), expected[key], rel_tol=0, abs_tol=1e-8)
            for key in ("temperature", "num_examples", *METRICS)
        ):
            raise ValueError("Calibration score CSV differs from recomputed results.")
    if (output_dir / "final-report.md").read_text() != _report(records):
        raise ValueError("Final report differs from the verified results.")
    from PIL import Image

    for method in METHODS:
        with Image.open(output_dir / method / "reliability.png") as image:
            image.verify()
    files = [output_dir / name for name in ("summary.json", "scores.csv", "final-report.md")]
    files += [
        output_dir / method / name
        for method in METHODS
        for name in (
            "calibration.json",
            "validation.npz",
            "clean.npz",
            "pgd.npz",
            "split.json",
            "corruptions.csv",
            "reliability.png",
        )
    ]
    temporary = destination.with_suffix(".zip.tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=f"calibration-results/{path.relative_to(output_dir)}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def run_calibration(
    input_dir: Path,
    *,
    data_dir: Path,
    output_dir: Path,
    device_name: str = "auto",
    num_workers: int = 0,
) -> Path:
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Calibration output is nonempty; choose a fresh output directory.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    device = select_device(device_name)
    with tempfile.TemporaryDirectory(
        prefix="calibration-inputs-", dir=output_dir.parent
    ) as temporary:
        scratch = Path(temporary)
        inputs = {name: _find_input(input_dir, name, scratch) for name in INPUTS}
        baseline = load_baseline_scores(
            inputs["clean-test-results.zip"],
            inputs["corruption-results.zip"],
            inputs["pgd-results.zip"],
        )
        for name, members in INPUTS.items():
            root = scratch / ("baseline" if name.startswith("baseline") else "augmix")
            if name in ("clean-test-results.zip", "pgd-results.zip", "corruption-results.zip"):
                root = scratch / "baseline-evaluation"
            elif name == "augmix-evaluation-results.zip":
                root = scratch / "augmix-evaluation"
            _stage(
                inputs[name],
                root,
                members,
                "augmix-evaluation/" if name == "augmix-evaluation-results.zip" else "",
            )
        output_dir.mkdir(exist_ok=True)
        records = {}
        for method in METHODS:
            checkpoint_file = scratch / method / f"{method}-seed0/best.pt"
            checkpoint, checksum = load_selected_checkpoint(checkpoint_file)
            training_summary = json.loads(
                (scratch / method / f"{method}-seed0/summary.json").read_text()
            )
            if (
                training_summary["completed_epochs"] != 200
                or training_summary["smoke_test"]
                or training_summary["best_epoch"] != checkpoint["epoch"]
                or training_summary["best_validation_accuracy"] != checkpoint["validation_accuracy"]
            ):
                raise ValueError("Calibration requires the completed, selected model backup.")
            split_file = scratch / method / "splits/cifar10-seed42.json"
            config = TrainingConfig(**checkpoint["protocol"]["config"])
            if config != TrainingConfig() or (
                hashlib.sha256(split_file.read_bytes()).hexdigest()
                != checkpoint["protocol"]["split_sha256"]
            ):
                raise ValueError("Expected the original seed-0 protocol and fixed split.")
            _, indices = load_or_create_split(
                split_file,
                dataset="CIFAR10",
                size=50000,
                train_size=45000,
                seed=42,
            )
            evaluation = scratch / f"{method}-evaluation"
            benchmark = _validate_evaluation(evaluation, checkpoint, checksum, scratch)
            if method == "baseline" and any(
                not math.isclose(benchmark[key], baseline[key], abs_tol=1e-12) for key in benchmark
            ):
                raise ValueError("Baseline score inputs differ.")
            if method == "augmix":
                common = dict(checkpoint["protocol"])
                if common.pop("training_method", None) != augmix_protocol() or (
                    common != records["baseline"]["protocol"]
                    or split_file.read_bytes() != (output_dir / "baseline/split.json").read_bytes()
                ):
                    raise ValueError("AugMix must share the baseline experiment.")
                clean = json.loads((evaluation / "clean-test-evaluation/metrics.json").read_text())
                corrupt = json.loads(
                    (evaluation / "corruption-evaluation/summary.json").read_text()
                )
                pgd = json.loads((evaluation / "pgd-evaluation/metrics.json").read_text())
                saved_baseline = json.loads((evaluation / "baseline-scores.json").read_text())
                if (
                    saved_baseline["protocol"] != baseline["protocol"]
                    or saved_baseline["checkpoint_sha256"] != baseline["checkpoint_sha256"]
                    or saved_baseline["pgd_configurations"] != baseline["pgd_configurations"]
                    or any(
                        not math.isclose(saved_baseline[key], baseline[key], abs_tol=1e-12)
                        for key in benchmark
                    )
                ):
                    raise ValueError("AugMix's embedded baseline references differ.")
                checked = write_comparison(
                    baseline, clean, corrupt, pgd, scratch / "checked-comparison"
                )
                with checked.open() as handle, (evaluation / "comparison.csv").open() as saved:
                    calculated_rows = list(csv.DictReader(handle))
                    saved_rows = list(csv.DictReader(saved))
                if len(saved_rows) != 4 or any(
                    first["metric"] != second["metric"]
                    or any(
                        not math.isclose(
                            float(first[key]), float(second[key]), rel_tol=0, abs_tol=1e-10
                        )
                        for key in (
                            "baseline_accuracy",
                            "augmix_accuracy",
                            "delta_percentage_points",
                        )
                    )
                    for first, second in zip(calculated_rows, saved_rows, strict=True)
                ):
                    raise ValueError("AugMix's archived comparison differs from its inputs.")
            LOGGER.info("%s: collecting 5,000 original clean validation predictions.", method)
            started = time.perf_counter()
            dataset = CIFAR10(data_dir, train=True, download=True, transform=transforms.ToTensor())
            if len(dataset) != 50000:
                raise ValueError("Expected the original 50,000 CIFAR-10 training images.")
            loader = DataLoader(
                Subset(dataset, indices),
                batch_size=256,
                shuffle=False,
                num_workers=num_workers,
            )
            model = CifarResNet18().to(device)
            model.load_state_dict(checkpoint["model"], strict=True)
            logits, labels = collect_predictions(
                model, loader, device, phase=f"{method} validation"
            )
            if len(labels) != 5000:
                raise ValueError("Incomplete 5,000-image validation collection.")
            root = output_dir / method
            root.mkdir()
            np.savez_compressed(
                root / "validation.npz",
                indices=np.asarray(indices),
                logits=logits.numpy(),
                labels=labels.numpy(),
            )
            shutil.copy2(evaluation / "clean-test-evaluation/predictions.npz", root / "clean.npz")
            shutil.copy2(evaluation / "pgd-evaluation/predictions.npz", root / "pgd.npz")
            shutil.copy2(
                evaluation / "corruption-evaluation/corruptions.csv", root / "corruptions.csv"
            )
            shutil.copy2(split_file, root / "split.json")
            fit = fit_temperature(logits.numpy(), labels.numpy())
            metrics = {
                scope: {
                    state: calibration_metrics(scores, targets, temperature=temperature)
                    for state, temperature in (
                        ("uncalibrated", 1.0),
                        ("calibrated", fit["temperature"]),
                    )
                }
                for scope, (scores, targets) in _scope_arrays(root).items()
            }
            environment = environment_metadata(device, split_file, False)
            environment["captured_at_utc"] = environment.pop("started_at_utc")
            record = {
                "checkpoint_sha256": checksum,
                "checkpoint_epoch": checkpoint["epoch"],
                "selection_validation_accuracy": checkpoint["validation_accuracy"],
                "protocol": checkpoint["protocol"],
                "fit": fit,
                "metrics": metrics,
                "benchmark": benchmark,
                "validation_collection_and_fit_seconds": time.perf_counter() - started,
                "environment": environment,
            }
            (root / "calibration.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n"
            )
            _plot_reliability(root, fit["temperature"])
            records[method] = record
            del model, checkpoint
        records = _verified_records(output_dir)
        summary = {
            "scope": "two_method_robustness_and_clean_fixed_PGD_calibration",
            "validation_examples_per_model": 5000,
            "test_examples_per_scope": 10000,
            "ece_bins": ECE_BINS,
            "brier_definition": "mean_sum_of_10_class_squared_errors",
            "classifier_retraining": False,
            "corruption_calibration": False,
            "fresh_calibrated_model_PGD": False,
            "input_archives_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()
            },
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        rows = _score_rows(records)
        with (output_dir / "scores.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output_dir / "final-report.md").write_text(_report(records))
        return export_calibration_results(output_dir, output_dir.parent / "calibration-results.zip")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation-only baseline/AugMix temperature scaling."
    )
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    LOGGER.info(
        "Exported verified calibration results: %s",
        run_calibration(
            args.inputs_dir,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device_name=args.device,
        ),
    )


if __name__ == "__main__":
    main()
