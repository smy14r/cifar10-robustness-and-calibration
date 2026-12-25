import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from robust_image_classification.corruptions import load_clean_reference
from robust_image_classification.evaluate import load_selected_checkpoint
from robust_image_classification.model import CifarResNet18
from robust_image_classification.train import select_device

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PGDConfig:
    epsilon: float = 8 / 255
    step_size: float = 2 / 255
    steps: int = 20
    restarts: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("epsilon", "step_size"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1].")
        for name in ("steps", "restarts"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63).")


def _checked_logits(model: nn.Module, images: Tensor) -> Tensor:
    logits = model(images)
    if logits.shape != (images.shape[0], 10):
        raise ValueError("Expected one ten-class logit vector per CIFAR-10 example.")
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Non-finite PGD logits; no results will be saved.")
    return logits


def _check_perturbation(images: Tensor, original: Tensor, epsilon: float) -> float:
    if (
        images.shape != original.shape
        or images.device != original.device
        or images.dtype != original.dtype
    ):
        raise ValueError(
            "Adversarial images must match the original batch shape, device and dtype."
        )
    if not torch.isfinite(images).all().item():
        raise ValueError("Adversarial pixels must be finite.")
    maximum = (images - original).abs().max().item()
    if images.min().item() < 0 or images.max().item() > 1 or maximum > epsilon + 1e-6:
        raise ValueError(
            "Adversarial images violate the raw [0, 1] or L-infinity perturbation bound."
        )
    return maximum


def pgd_linf(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    config: PGDConfig,
    *,
    generator: torch.Generator,
    initial_adversarial: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    if images.ndim != 4 or images.shape[1:] != (3, 32, 32) or images.shape[0] == 0:
        raise ValueError("Expected a nonempty batch of raw CIFAR-10 RGB images.")
    if images.dtype != torch.float32 or not torch.isfinite(images).all().item():
        raise ValueError("Raw pixels must be finite float32 tensors.")
    if images.min().item() < 0 or images.max().item() > 1:
        raise ValueError("Raw pixels must be in [0, 1].")
    if (
        labels.shape != (images.shape[0],)
        or labels.dtype != torch.long
        or labels.device != images.device
        or not ((labels >= 0) & (labels < 10)).all().item()
    ):
        raise ValueError("Expected one ground-truth label in [0, 9] per image.")
    original = images.detach()
    model.eval()
    with torch.no_grad():
        best_logits = _checked_logits(model, original).detach().clone()
        best_loss = nn.functional.cross_entropy(best_logits, labels, reduction="none")
    if not torch.isfinite(best_loss).all().item():
        raise RuntimeError("Non-finite PGD loss.")
    best_images = original.clone()

    def record(candidate: Tensor, logits: Tensor, loss: Tensor) -> None:
        if not torch.isfinite(loss).all().item():
            raise RuntimeError("Non-finite PGD loss.")
        failed = logits.detach().argmax(1) != labels
        best_failed = best_logits.argmax(1) != labels
        # Retain any successful attack, even if a later iterate has higher loss but is correct.
        replace = (failed & ~best_failed) | ((failed == best_failed) & (loss.detach() > best_loss))
        best_images[replace] = candidate.detach()[replace]
        best_logits[replace] = logits.detach()[replace]
        best_loss[replace] = loss.detach()[replace]

    if initial_adversarial is not None:
        _check_perturbation(initial_adversarial, original, config.epsilon)
        with torch.no_grad():
            initial_logits = _checked_logits(model, initial_adversarial)
            record(
                initial_adversarial,
                initial_logits,
                nn.functional.cross_entropy(initial_logits, labels, reduction="none"),
            )
    for _ in range(config.restarts):
        noise = torch.rand(
            original.shape, dtype=original.dtype, device=generator.device, generator=generator
        ).to(original.device)
        candidate = (original + (2 * noise - 1) * config.epsilon).clamp(0, 1)
        for step in range(config.steps + 1):
            candidate = candidate.detach().requires_grad_(step < config.steps)
            with torch.enable_grad():
                logits = _checked_logits(model, candidate)
                loss = nn.functional.cross_entropy(logits, labels, reduction="none")
                record(candidate, logits, loss)
                if step == config.steps:
                    break
                gradient = torch.autograd.grad(loss.sum(), candidate)[0]
            if not torch.isfinite(gradient).all().item():
                raise RuntimeError("Non-finite PGD input gradient.")
            candidate = candidate.detach() + config.step_size * gradient.sign()
            candidate = torch.maximum(
                torch.minimum(candidate, original + config.epsilon), original - config.epsilon
            ).clamp(0, 1)
    _check_perturbation(best_images, original, config.epsilon)
    return best_images, best_logits


def _plot_results(metrics: dict, examples: tuple, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    names = ["clean", "pgd20", "pgd50"]
    values = [metrics["clean_accuracy"]] + [
        metrics["attacks"][name]["robust_accuracy"] for name in names[1:]
    ]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(["Clean", "PGD20 × 1", "PGD50 × 3\n+ PGD20 failures"], 100 * np.array(values))
    axis.set(ylabel="Accuracy (%)", ylim=(0, 100), title="Fixed-model adversarial evaluation")
    for index, value in enumerate(values):
        axis.text(index, 100 * value + 1, f"{100 * value:.2f}%", ha="center")
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy-comparison.png", dpi=150)
    plt.close(figure)
    images, labels, predictions = examples
    figure, axes = plt.subplots(len(labels), 3, figsize=(9, 2 * len(labels)), squeeze=False)
    for row, label in enumerate(labels):
        for column, name in enumerate(names):
            axes[row, column].imshow(images[column][row].permute(1, 2, 0).numpy())
            axes[row, column].set_title(
                f"index {row}; {name}\n"
                f"true {int(label)}, predicted {int(predictions[column][row])}",
                fontsize=9,
            )
            axes[row, column].axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / "adversarial-examples.png", dpi=150)
    plt.close(figure)


def evaluate_pgd_checkpoint(
    checkpoint_file: Path,
    *,
    clean_results_zip: Path,
    data_dir: Path,
    output_dir: Path,
    sample_limit: int | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
    device_name: str = "auto",
) -> dict:
    for name, value, minimum in (("batch_size", batch_size, 1), ("num_workers", num_workers, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if sample_limit is not None and (
        type(sample_limit) is not int or not 1 <= sample_limit <= 10000
    ):
        raise ValueError(
            "sample_limit must be an integer in [1, 10000] or None for the full test set."
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("PGD output is nonempty; retain it or choose a new directory.")
    checkpoint, checksum = load_selected_checkpoint(checkpoint_file)
    reference, clean_labels = load_clean_reference(clean_results_zip, checksum)
    dataset = CIFAR10(data_dir, train=False, download=True, transform=transforms.ToTensor())
    if len(dataset) != 10000 or not np.array_equal(np.asarray(dataset.targets), clean_labels):
        raise ValueError(
            "PGD requires all 10,000 clean test labels in the verified original order."
        )
    count = 10000 if sample_limit is None else sample_limit
    device = select_device(device_name)
    model = CifarResNet18().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().requires_grad_(False)
    configs = {"pgd20": PGDConfig(), "pgd50": PGDConfig(steps=50, restarts=3)}
    generators = {
        name: torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(
            config.seed
        )
        for name, config in configs.items()
    }
    loader = DataLoader(
        Subset(dataset, range(count)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(0),
    )
    batches: dict[str, list[Tensor]] = {name: [] for name in ("clean", "pgd20", "pgd50")}
    maxima = {"pgd20": 0.0, "pgd50": 0.0}
    examples = None
    processed = 0
    started = time.perf_counter()
    LOGGER.info(
        "PGD %s: %d examples; fixed checkpoint epoch %d; no training.",
        "pilot" if count < 10000 else "full test",
        count,
        checkpoint["epoch"],
    )
    for batch_number, (images, labels) in enumerate(loader, start=1):
        if not np.array_equal(labels.numpy(), clean_labels[processed : processed + len(labels)]):
            raise ValueError("PGD loader changed the verified label ordering.")
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_logits = _checked_logits(model, images)
        first_images, first_logits = pgd_linf(
            model, images, labels, configs["pgd20"], generator=generators["pgd20"]
        )
        stronger_images, stronger_logits = pgd_linf(
            model,
            images,
            labels,
            configs["pgd50"],
            generator=generators["pgd50"],
            initial_adversarial=first_images,
        )
        for name, candidate in (("pgd20", first_images), ("pgd50", stronger_images)):
            maxima[name] = max(
                maxima[name], _check_perturbation(candidate, images, configs[name].epsilon)
            )
        for name, logits in zip(
            batches, (clean_logits, first_logits, stronger_logits), strict=True
        ):
            batches[name].append(logits.detach().cpu())
        if examples is None:
            shown = min(6, len(labels))
            examples = (
                [
                    candidate[:shown].detach().cpu()
                    for candidate in (images, first_images, stronger_images)
                ],
                labels[:shown].cpu(),
                [
                    logits[:shown].argmax(1).cpu()
                    for logits in (clean_logits, first_logits, stronger_logits)
                ],
            )
        processed += len(labels)
        elapsed = time.perf_counter() - started
        LOGGER.info(
            "PGD batch %d/%d: %d/%d examples; estimated remaining %.1fs.",
            batch_number,
            len(loader),
            processed,
            count,
            elapsed / processed * (count - processed),
        )
    if processed != count or examples is None:
        raise ValueError(f"Incomplete PGD evaluation: {processed}/{count} examples.")
    arrays = {"indices": np.arange(count), "labels": clean_labels[:count].copy()}
    for name, values in batches.items():
        logits = torch.cat(values).numpy()
        predictions = logits.argmax(1)
        arrays[f"{name}_logits"] = logits
        arrays[f"{name}_predicted_labels"] = predictions
        arrays["clean_correct" if name == "clean" else f"{name}_robust"] = (
            predictions == arrays["labels"]
        )
    clean_correct = arrays["clean_correct"]
    if np.any(arrays["pgd20_robust"] & ~clean_correct) or np.any(
        arrays["pgd50_robust"] & ~arrays["pgd20_robust"]
    ):
        raise RuntimeError("PGD restart union lost an earlier failure.")
    clean_accuracy = float(np.mean(clean_correct))
    if count == 10000 and clean_accuracy != reference["accuracy"]:
        raise RuntimeError(
            f"Clean accuracy {clean_accuracy} differs from verified reference "
            f"{reference['accuracy']}; "
            "inspect the model and preprocessing before reporting PGD."
        )
    metrics = {
        "dataset": "CIFAR10",
        "split": "test",
        "scope": "full_test" if count == 10000 else "pilot",
        "num_examples": count,
        "clean_accuracy": clean_accuracy,
        "reference_clean_accuracy": reference["accuracy"],
        "checkpoint_sha256": checksum,
        "checkpoint_epoch": checkpoint["epoch"],
        "protocol": checkpoint["protocol"],
        "clean_reference_sha256": hashlib.sha256(clean_results_zip.read_bytes()).hexdigest(),
        "threat_model": "untargeted L-infinity in raw [0, 1] pixels",
        "attack_implementation": "native PyTorch PGD with cross-entropy ascent and random starts",
        "robustness_rule": (
            "Correct on clean and every observed iterate/restart; PGD50 includes PGD20 failures"
        ),
        "attacks": {},
        "batch_size": batch_size,
        "num_workers": num_workers,
        "device": str(device),
        "attack_rng_device": str(generators["pgd20"].device),
        "torch_version": str(torch.__version__),
    }
    for name, config in configs.items():
        robust_accuracy = float(np.mean(arrays[f"{name}_robust"]))
        metrics["attacks"][name] = {
            "config": asdict(config),
            "robust_accuracy": robust_accuracy,
            "accuracy_drop_percentage_points": 100 * (clean_accuracy - robust_accuracy),
            "max_linf": maxima[name],
            "attack_success_rate_on_clean_correct": (
                1 - int(arrays[f"{name}_robust"].sum()) / int(clean_correct.sum())
                if clean_correct.any()
                else None
            ),
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / "predictions.npz.tmp"
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(output_dir / "predictions.npz")
    finally:
        temporary.unlink(missing_ok=True)
    _plot_results(metrics, examples, output_dir)
    metrics["evaluation_seconds"] = time.perf_counter() - started
    temporary = output_dir / "metrics.json.tmp"
    try:
        temporary.write_text(json.dumps(metrics, indent=2) + "\n")
        temporary.replace(output_dir / "metrics.json")
    finally:
        temporary.unlink(missing_ok=True)
    LOGGER.info(
        "PGD complete: clean %.2f%%, PGD20 %.2f%%, cumulative PGD50 %.2f%%.",
        100 * clean_accuracy,
        100 * metrics["attacks"]["pgd20"]["robust_accuracy"],
        100 * metrics["attacks"]["pgd50"]["robust_accuracy"],
    )
    return metrics


def export_pgd_results(output_dir: Path, destination: Path) -> Path:
    files = [
        output_dir / name
        for name in (
            "metrics.json",
            "predictions.npz",
            "accuracy-comparison.png",
            "adversarial-examples.png",
        )
    ]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete PGD results; missing: " + ", ".join(missing))
    metrics = json.loads(files[0].read_text())
    if (
        metrics["scope"] != "full_test"
        or metrics["num_examples"] != 10000
        or metrics["dataset"] != "CIFAR10"
        or metrics["split"] != "test"
    ):
        raise ValueError("Export requires the full 10,000-example PGD test, not the pilot.")
    with np.load(files[1], allow_pickle=False) as saved:
        labels = saved["labels"]
        if (
            not np.array_equal(saved["indices"], np.arange(10000))
            or labels.shape != (10000,)
            or labels.dtype.kind not in "iu"
            or not ((labels >= 0) & (labels < 10)).all()
        ):
            raise ValueError("Invalid full-test indices or labels in PGD results.")
        masks = {}
        for name in ("clean", "pgd20", "pgd50"):
            logits, predictions = saved[f"{name}_logits"], saved[f"{name}_predicted_labels"]
            mask = saved["clean_correct" if name == "clean" else f"{name}_robust"]
            if (
                logits.shape != (10000, 10)
                or not np.isfinite(logits).all()
                or predictions.shape != (10000,)
                or not np.array_equal(predictions, logits.argmax(1))
                or mask.shape != (10000,)
                or mask.dtype.kind != "b"
                or not np.array_equal(mask, predictions == labels)
            ):
                raise ValueError(f"Inconsistent {name} predictions or robustness mask.")
            masks[name] = mask
        if np.any(masks["pgd20"] & ~masks["clean"]) or np.any(masks["pgd50"] & ~masks["pgd20"]):
            raise ValueError("Stronger PGD results must retain every earlier failure.")
        clean_accuracy = float(np.mean(masks["clean"]))
        if (
            clean_accuracy != metrics["clean_accuracy"]
            or clean_accuracy != metrics["reference_clean_accuracy"]
        ):
            raise ValueError(
                "PGD clean accuracy differs from predictions or the verified reference."
            )
        for name, config in (("pgd20", PGDConfig()), ("pgd50", PGDConfig(steps=50, restarts=3))):
            attack = metrics["attacks"][name]
            accuracy = float(np.mean(masks[name]))
            maximum = attack["max_linf"]
            successes = (
                1 - int(masks[name].sum()) / int(masks["clean"].sum())
                if masks["clean"].any()
                else None
            )
            if (
                attack["config"] != asdict(config)
                or attack["robust_accuracy"] != accuracy
                or attack["attack_success_rate_on_clean_correct"] != successes
                or not math.isfinite(maximum)
                or not 0 <= maximum <= config.epsilon + 1e-6
                or not math.isclose(
                    attack["accuracy_drop_percentage_points"],
                    100 * (clean_accuracy - accuracy),
                    abs_tol=1e-10,
                )
            ):
                raise ValueError(
                    f"Inconsistent {name} configuration, accuracy or perturbation bound."
                )
    temporary = destination.with_suffix(".zip.tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=f"pgd-evaluation/{path.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
