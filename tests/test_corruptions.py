import hashlib
import io
import json
import tarfile
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from robust_image_classification import corruptions
from robust_image_classification.train import TrainingConfig


@pytest.fixture(autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def create_image_file(path):
    images = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(50_000, 32, 32, 3))
    del images


@pytest.fixture
def corruption_inputs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    labels = np.arange(10_000, dtype=np.int64) % 10
    np.save(data / "labels.npy", np.tile(labels, 5))
    for name in corruptions.CORRUPTIONS:
        create_image_file(data / f"{name}.npy")
    model = nn.Linear(3, 10)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "protocol": {
                "dataset": "CIFAR10",
                "model": "CifarResNet18-v1",
                "config": asdict(TrainingConfig()),
                "split_sha256": "saved-split",
            },
            "epoch": 199,
            "validation_accuracy": 0.961,
        },
        checkpoint,
    )
    monkeypatch.setattr(corruptions, "CifarResNet18", lambda: model)
    clean = tmp_path / "clean-test-results.zip"
    logits = np.eye(10, dtype=np.float32)[labels]
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, indices=np.arange(10_000), labels=labels, logits=logits, predicted_labels=labels
    )
    metrics = {
        "dataset": "CIFAR10",
        "split": "test",
        "num_examples": 10_000,
        "accuracy": 1.0,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    with ZipFile(clean, "w") as archive:
        archive.writestr("clean-test-evaluation/metrics.json", json.dumps(metrics))
        archive.writestr("clean-test-evaluation/predictions.npz", buffer.getvalue())
    return data, labels, checkpoint, clean, model


@pytest.mark.parametrize("repeated", [False, True])
def test_corruption_labels_match_every_severity(tmp_path, repeated):
    clean = np.arange(10_000) % 10
    path = tmp_path / "labels.npy"
    labels = np.tile(clean, 5) if repeated else clean.copy()
    np.save(path, labels)
    np.testing.assert_array_equal(corruptions.validate_corruption_labels(path, clean), clean)
    labels[-1] = (labels[-1] + 1) % 10
    np.save(path, labels)
    with pytest.raises(ValueError, match="every severity"):
        corruptions.validate_corruption_labels(path, clean)


def test_severity_offsets_and_raw_rgb_conversion_do_not_mutate_images(tmp_path):
    path = tmp_path / "gaussian_noise.npy"
    create_image_file(path)
    images = np.load(path, mmap_mode="r+")
    images[0] = 0
    images[10_000] = 255
    images[49_999] = 128
    images.flush()
    del images
    labels = np.arange(10_000) % 10
    first = corruptions.CorruptionDataset(path, 1, labels)
    second = corruptions.CorruptionDataset(path, 2, labels)
    fifth = corruptions.CorruptionDataset(path, 5, labels)
    assert torch.equal(first[0][0], torch.zeros(3, 32, 32))
    assert torch.equal(second[0][0], torch.ones(3, 32, 32))
    assert fifth[9999][0].mean().item() == pytest.approx(128 / 255)
    assert fifth[9999][1] == labels[9999]
    assert np.load(path, mmap_mode="r")[10_000].min() == 255
    with pytest.raises(IndexError):
        second[10_000]
    with pytest.raises(ValueError, match="Severity"):
        corruptions.CorruptionDataset(path, 6, labels)
    short = tmp_path / "short.npy"
    np.save(short, np.zeros((1, 32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        corruptions.CorruptionDataset(short, 1, labels)


def test_all_75_conditions_are_equally_averaged_and_saved(tmp_path, monkeypatch, corruption_inputs):
    data, labels, checkpoint, clean, model = corruption_inputs
    original_checkpoint = checkpoint.read_bytes()
    original_model = {name: value.clone() for name, value in model.state_dict().items()}
    calls = []

    def predictions(model, loader, device, *, phase):
        model.eval()
        severity = loader.dataset.severity
        predicted = torch.from_numpy(labels.copy())
        predicted[-severity * 1000 :] = (predicted[-severity * 1000 :] + 1) % 10
        logits = torch.zeros(10_000, 10)
        logits.scatter_(1, predicted[:, None], 10)
        calls.append(phase)
        return logits, torch.from_numpy(labels.copy())

    monkeypatch.setattr(corruptions, "collect_predictions", predictions)
    output = tmp_path / "corruption-evaluation"
    summary = corruptions.evaluate_corruptions(
        checkpoint,
        corruption_dir=data,
        clean_results_zip=clean,
        output_dir=output,
        num_workers=0,
        device_name="cpu",
    )
    assert len(calls) == len(set(calls)) == summary["num_conditions"] == 75
    assert summary["total_image_evaluations"] == 750_000
    assert summary["mean_corruption_accuracy"] == pytest.approx(0.7)
    assert summary["accuracy_drop_percentage_points"] == pytest.approx(30)
    assert json.loads((output / "summary.json").read_text()) == summary
    assert len((output / "corruptions.csv").read_text().splitlines()) == 76
    for name in ("accuracy-by-severity.png", "corruption-heatmap.png", "corruption-examples.png"):
        assert (output / name).is_file()
    assert checkpoint.read_bytes() == original_checkpoint
    assert all(
        torch.equal(original_model[name], value) for name, value in model.state_dict().items()
    )
    assert not list(output.glob("*.tmp"))
    with pytest.raises(FileExistsError, match="nonempty"):
        corruptions.evaluate_corruptions(
            checkpoint, corruption_dir=data, clean_results_zip=clean, output_dir=output
        )
    notebook = json.loads(
        (
            Path(__file__).resolve().parents[1] / "notebooks/03_kaggle_corruption_evaluation.ipynb"
        ).read_text()
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "corruption-export" in cell["metadata"].get("tags", [])
    ).replace('Path("/kaggle/working")', f"Path({str(tmp_path)!r})")
    namespace = {}
    exec(compile(source, "corruption-export", "exec"), namespace)
    with ZipFile(namespace["destination"]) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == 5
        assert json.loads(archive.read("corruption-evaluation/summary.json")) == summary
    previous_archive = namespace["destination"].read_bytes()
    with (output / "corruptions.csv").open("a") as handle:
        handle.write((output / "corruptions.csv").read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="75 corruption"):
        exec(compile(source, "corruption-export", "exec"), {})
    assert namespace["destination"].read_bytes() == previous_archive


@pytest.mark.parametrize("expanded", [False, True])
def test_notebook_prepares_matching_model_and_clean_reference(
    tmp_path, corruption_inputs, expanded
):
    _, _, checkpoint, clean, _ = corruption_inputs
    input_root = tmp_path / "input"
    input_root.mkdir()
    working_root = tmp_path / "working"
    working_root.mkdir()
    if expanded:
        model_dir = input_root / "baseline-results/baseline-seed0"
        model_dir.mkdir(parents=True)
        (model_dir / "best.pt").write_bytes(checkpoint.read_bytes())
        with ZipFile(clean) as archive:
            archive.extractall(input_root / "clean-test-results")
    else:
        with ZipFile(input_root / "baseline-results.zip", "w") as archive:
            archive.writestr("baseline-seed0/best.pt", checkpoint.read_bytes())
        (input_root / "clean-test-results.zip").write_bytes(clean.read_bytes())
    originals = {path: path.read_bytes() for path in input_root.rglob("*") if path.is_file()}
    notebook = json.loads(
        (
            Path(__file__).resolve().parents[1] / "notebooks/03_kaggle_corruption_evaluation.ipynb"
        ).read_text()
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "corruption-reference" in cell["metadata"].get("tags", [])
    )
    namespace = {
        "input_root": input_root,
        "working_root": working_root,
        "ZipFile": ZipFile,
        "Path": Path,
    }
    exec(compile(source, "corruption-reference", "exec"), namespace)
    assert namespace["checkpoint_file"].read_bytes() == checkpoint.read_bytes()
    assert namespace["clean_metrics"]["accuracy"] == 1.0
    assert {
        path: path.read_bytes() for path in input_root.rglob("*") if path.is_file()
    } == originals


@pytest.mark.parametrize("unsafe", [False, True])
def test_notebook_rejects_missing_or_unsafe_project_before_installation(tmp_path, unsafe):
    if unsafe:
        (tmp_path / "input").mkdir()
        with ZipFile(tmp_path / "input/project-source.zip", "w") as archive:
            archive.writestr("../outside", "unsafe")
    notebook = json.loads(
        (
            Path(__file__).resolve().parents[1] / "notebooks/03_kaggle_corruption_evaluation.ipynb"
        ).read_text()
    )
    source = (
        next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if "corruption-project" in cell["metadata"].get("tags", [])
        )
        .replace('Path("/kaggle/input")', f"Path({str(tmp_path / 'input')!r})")
        .replace('Path("/kaggle/working")', f"Path({str(tmp_path / 'working')!r})")
    )
    with pytest.raises(ValueError if unsafe else FileNotFoundError):
        exec(compile(source, "corruption-project", "exec"), {})
    assert not (tmp_path / "working").exists()


@pytest.mark.parametrize("failure", ["labels", "missing-corruption", "checkpoint"])
def test_bad_inputs_fail_before_evaluation_outputs(tmp_path, corruption_inputs, failure):
    data, labels, checkpoint, clean, _ = corruption_inputs
    if failure == "labels":
        wrong = np.tile(labels, 5)
        wrong[10_001] = (wrong[10_001] + 1) % 10
        np.save(data / "labels.npy", wrong)
    elif failure == "missing-corruption":
        (data / "frost.npy").unlink()
    else:
        saved = torch.load(checkpoint, weights_only=True)
        saved["epoch"] = 198
        torch.save(saved, checkpoint)
    output = tmp_path / "results"
    with pytest.raises((ValueError, FileNotFoundError)):
        corruptions.evaluate_corruptions(
            checkpoint,
            corruption_dir=data,
            clean_results_zip=clean,
            output_dir=output,
            num_workers=0,
            device_name="cpu",
        )
    assert not output.exists()


@pytest.mark.parametrize("failure", [None, "checksum", "unsafe"])
def test_download_verifies_archive_and_cleans_temporary_files(tmp_path, monkeypatch, failure):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in (*[f"{name}.npy" for name in corruptions.CORRUPTIONS], "labels.npy"):
            member = tarfile.TarInfo(f"CIFAR-10-C/{name}")
            member.size = 4
            archive.addfile(member, io.BytesIO(b"data"))
        if failure == "unsafe":
            member = tarfile.TarInfo("../escape")
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
    payload = buffer.getvalue()
    monkeypatch.setattr(corruptions, "CIFAR10C_SIZE", len(payload))
    monkeypatch.setattr(
        corruptions,
        "CIFAR10C_MD5",
        "0" * 32 if failure == "checksum" else hashlib.md5(payload).hexdigest(),
    )
    monkeypatch.setattr(corruptions, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    destination = tmp_path / "dataset"
    if failure:
        with pytest.raises(ValueError, match="checksum|Unsafe"):
            corruptions.download_cifar10c(destination)
        assert not destination.exists()
        assert not (tmp_path / "escape").exists()
        assert not list(tmp_path.iterdir())
    else:
        assert corruptions.download_cifar10c(destination) == destination
        assert (destination / "gaussian_noise.npy").read_bytes() == b"data"
        assert (destination / "source.json").is_file()
        assert list(tmp_path.iterdir()) == [destination]
