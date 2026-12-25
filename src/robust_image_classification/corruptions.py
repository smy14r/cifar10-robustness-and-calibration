import csv
import hashlib
import io
import json
import logging
import shutil
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from robust_image_classification.evaluate import collect_predictions, load_selected_checkpoint
from robust_image_classification.model import CifarResNet18
from robust_image_classification.train import select_device

LOGGER = logging.getLogger(__name__)
CORRUPTIONS = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)
CIFAR10C_URL = "https://zenodo.org/api/records/2535967/files/CIFAR-10-C.tar/content"
CIFAR10C_SIZE = 2_918_471_680
CIFAR10C_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"


def download_cifar10c(destination: Path) -> Path:
    if destination.exists():
        raise FileExistsError(
            "Dataset destination already exists; use attached data or a new path."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = {f"{name}.npy" for name in CORRUPTIONS} | {"labels.npy"}
    with tempfile.TemporaryDirectory(
        prefix="cifar10c-download-", dir=destination.parent
    ) as scratch:
        archive_file = Path(scratch) / "dataset.tar"
        digest = hashlib.md5(usedforsecurity=False)
        count, last_report = 0, -1
        LOGGER.info("Downloading official CIFAR-10-C archive: approximately 2.9 GB.")
        with urlopen(CIFAR10C_URL, timeout=120) as response, archive_file.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
                digest.update(chunk)
                count += len(chunk)
                if count > CIFAR10C_SIZE:
                    raise ValueError("Downloaded dataset exceeds the official archive size.")
                report = 10 * count // CIFAR10C_SIZE
                if report != last_report:
                    LOGGER.info("Dataset download: %.1f%%", 100 * count / CIFAR10C_SIZE)
                    last_report = report
        if count != CIFAR10C_SIZE or digest.hexdigest() != CIFAR10C_MD5:
            raise ValueError(
                "CIFAR-10-C size/checksum mismatch; corrupted download was not retained."
            )
        staging = Path(scratch) / "data"
        staging.mkdir()
        found = set()
        with tarfile.open(archive_file) as archive:
            for member in archive.getmembers():
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or member.issym() or member.islnk():
                    raise ValueError(f"Unsafe dataset archive member: {member.name}")
                if name.name not in required:
                    continue
                if not member.isfile() or name.name in found:
                    raise ValueError(f"Invalid or duplicate dataset member: {member.name}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read dataset member: {member.name}")
                with source, (staging / name.name).open("wb") as target:
                    shutil.copyfileobj(source, target)
                found.add(name.name)
        if found != required:
            raise FileNotFoundError(f"Official archive is missing: {sorted(required - found)}")
        (staging / "source.json").write_text(
            json.dumps(
                {
                    "url": CIFAR10C_URL,
                    "archive_md5": CIFAR10C_MD5,
                    "archive_size": count,
                },
                indent=2,
            )
            + "\n"
        )
        staging.replace(destination)
    LOGGER.info("Verified dataset extracted to %s.", destination)
    return destination


def load_clean_reference(path: Path, checkpoint_sha256: str) -> tuple[dict, np.ndarray]:
    with ZipFile(path) as archive:
        metrics = json.loads(archive.read("clean-test-evaluation/metrics.json"))
        with np.load(
            io.BytesIO(archive.read("clean-test-evaluation/predictions.npz")), allow_pickle=False
        ) as saved:
            labels = saved["labels"].copy()
            indices = saved["indices"]
            logits = saved["logits"]
            predictions = saved["predicted_labels"]
            if (
                metrics["dataset"] != "CIFAR10"
                or metrics["split"] != "test"
                or metrics["num_examples"] != 10_000
            ):
                raise ValueError("Clean reference must cover the 10,000 CIFAR-10 test examples.")
            if metrics["checkpoint_sha256"] != checkpoint_sha256:
                raise ValueError(
                    "Clean reference and corruption evaluation use different checkpoints."
                )
            if (
                labels.shape != (10_000,)
                or labels.dtype.kind not in "iu"
                or not ((labels >= 0) & (labels < 10)).all()
            ):
                raise ValueError("Clean reference has invalid test labels.")
            if not np.array_equal(indices, np.arange(10_000)):
                raise ValueError("Clean reference must preserve the original test-set ordering.")
            if logits.shape != (10_000, 10) or not np.isfinite(logits).all():
                raise ValueError("Clean reference has invalid logits.")
            if not np.array_equal(predictions, logits.argmax(1)):
                raise ValueError("Clean reference predictions do not match its logits.")
            accuracy = float(np.mean(predictions == labels))
            if not np.isclose(accuracy, metrics["accuracy"], rtol=0, atol=1e-12):
                raise ValueError("Clean reference accuracy does not match its predictions.")
    return metrics, labels


def validate_corruption_labels(path: Path, clean_labels: np.ndarray) -> np.ndarray:
    labels = np.load(path, allow_pickle=False)
    if labels.dtype.kind not in "iu" or labels.shape not in ((10_000,), (50_000,)):
        raise ValueError("Expected 10,000 labels or five repeated 10,000-label severity blocks.")
    blocks = labels.reshape(-1, 10_000)
    if not all(np.array_equal(block, clean_labels) for block in blocks):
        raise ValueError("Corruption labels do not match clean test labels at every severity.")
    return blocks[0]


class CorruptionDataset(Dataset):
    def __init__(self, path: Path, severity: int, labels: np.ndarray) -> None:
        if type(severity) is not int or not 1 <= severity <= 5:
            raise ValueError("Severity must be an integer from 1 to 5.")
        self.images = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.images.shape != (50_000, 32, 32, 3) or self.images.dtype != np.uint8:
            raise ValueError(f"Expected uint8 CIFAR-10-C images with shape (50000,32,32,3): {path}")
        if labels.shape != (10_000,):
            raise ValueError("A severity requires exactly 10,000 aligned labels.")
        self.labels = labels
        self.severity = severity
        self.offset = (severity - 1) * 10_000

    def __len__(self) -> int:
        return 10_000

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if not 0 <= index < 10_000:
            raise IndexError("Test index is outside the selected severity block.")
        image = torch.from_numpy(np.array(self.images[self.offset + index], copy=True))
        return image.permute(2, 0, 1).float().div_(255), int(self.labels[index])


def plot_corruption_results(rows: list[dict], clean_accuracy: float, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    grid = np.array(
        [
            [
                next(
                    row["accuracy"]
                    for row in rows
                    if row["corruption"] == name and row["severity"] == severity
                )
                for severity in range(1, 6)
            ]
            for name in CORRUPTIONS
        ]
    )
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(range(1, 6), 100 * grid.mean(0), marker="o", label="Mean corruption accuracy")
    axis.axhline(100 * clean_accuracy, linestyle="--", label="Clean test accuracy")
    axis.set(xlabel="Severity", ylabel="Accuracy (%)", xticks=range(1, 6), ylim=(0, 100))
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy-by-severity.png", dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 8))
    image = axis.imshow(100 * grid, aspect="auto", vmin=0, vmax=100)
    axis.set(
        xlabel="Severity",
        xticks=range(5),
        xticklabels=range(1, 6),
        yticks=range(len(CORRUPTIONS)),
        yticklabels=CORRUPTIONS,
    )
    fig.colorbar(image, ax=axis, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(output_dir / "corruption-heatmap.png", dpi=150)
    plt.close(fig)


def evaluate_corruptions(
    checkpoint_file: Path,
    *,
    corruption_dir: Path,
    clean_results_zip: Path,
    output_dir: Path,
    batch_size: int = 256,
    num_workers: int = 2,
    device_name: str = "auto",
) -> dict:
    for name, value, minimum in (("batch_size", batch_size, 1), ("num_workers", num_workers, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Corruption output is nonempty; retain it or choose a new directory.")
    checkpoint, checkpoint_sha256 = load_selected_checkpoint(checkpoint_file)
    clean_metrics, clean_labels = load_clean_reference(clean_results_zip, checkpoint_sha256)
    labels = validate_corruption_labels(corruption_dir / "labels.npy", clean_labels)
    for name in CORRUPTIONS:
        CorruptionDataset(corruption_dir / f"{name}.npy", 1, labels)
    device = select_device(device_name)
    model = CifarResNet18().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 5, figsize=(12, 7))
    for row, name in enumerate(("gaussian_noise", "defocus_blur", "jpeg_compression")):
        for column, severity in enumerate(range(1, 6)):
            image, label = CorruptionDataset(corruption_dir / f"{name}.npy", severity, labels)[0]
            axes[row, column].imshow(image.permute(1, 2, 0).numpy())
            axes[row, column].set_title(f"{name}\nseverity {severity}; label {label}", fontsize=8)
            axes[row, column].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "corruption-examples.png", dpi=150)
    plt.close(fig)
    started = time.perf_counter()
    rows = []
    for name in CORRUPTIONS:
        for severity in range(1, 6):
            dataset = CorruptionDataset(corruption_dir / f"{name}.npy", severity, labels)
            loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
            )
            logits, actual_labels = collect_predictions(
                model, loader, device, phase=f"{name} severity {severity}"
            )
            if actual_labels.numel() != 10_000 or not np.array_equal(actual_labels.numpy(), labels):
                raise ValueError("Incomplete or misaligned corruption evaluation.")
            loss = nn.functional.cross_entropy(logits, actual_labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite corruption loss; evaluation cannot complete.")
            accuracy = (logits.argmax(1) == actual_labels).sum().item() / 10_000
            rows.append(
                {
                    "corruption": name,
                    "severity": severity,
                    "num_examples": 10_000,
                    "accuracy": accuracy,
                    "cross_entropy": loss.item(),
                    "accuracy_drop_percentage_points": 100 * (clean_metrics["accuracy"] - accuracy),
                }
            )
            elapsed = time.perf_counter() - started
            LOGGER.info(
                "Condition %d/75 complete: %.2f%% accuracy; estimated remaining %.1fs.",
                len(rows),
                100 * accuracy,
                elapsed / len(rows) * (75 - len(rows)),
            )
    mean_accuracy = float(np.mean([row["accuracy"] for row in rows]))
    summary = {
        "dataset": "CIFAR10-C",
        "num_conditions": len(rows),
        "examples_per_condition": 10_000,
        "total_image_evaluations": 750_000,
        "corruptions": list(CORRUPTIONS),
        "severities": list(range(1, 6)),
        "clean_accuracy": clean_metrics["accuracy"],
        "mean_corruption_accuracy": mean_accuracy,
        "accuracy_drop_percentage_points": 100 * (clean_metrics["accuracy"] - mean_accuracy),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_epoch": checkpoint["epoch"],
        "protocol": checkpoint["protocol"],
        "device": str(device),
        "torch_version": str(torch.__version__),
        "evaluation_seconds": time.perf_counter() - started,
        "labels_sha256": hashlib.sha256((corruption_dir / "labels.npy").read_bytes()).hexdigest(),
        "dataset_source": json.loads((corruption_dir / "source.json").read_text())
        if (corruption_dir / "source.json").is_file()
        else {"path": str(corruption_dir), "archive_checksum_verified": False},
    }
    temporary = output_dir / "corruptions.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_dir / "corruptions.csv")
    plot_corruption_results(rows, clean_metrics["accuracy"], output_dir)
    temporary = output_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(output_dir / "summary.json")
    LOGGER.info("All 75 conditions complete; results saved to %s.", output_dir)
    return summary
