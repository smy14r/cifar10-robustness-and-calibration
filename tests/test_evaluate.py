import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from robust_image_classification import evaluate
from robust_image_classification.train import TrainingConfig


@pytest.fixture(autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    model = nn.Linear(3, 10)
    path = tmp_path / "best.pt"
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
        path,
    )
    monkeypatch.setattr(evaluate, "CifarResNet18", lambda: model)
    return path, model


def test_clean_evaluation_uses_all_test_examples_and_preserves_checkpoint(
    tmp_path, monkeypatch, checkpoint
):
    path, model = checkpoint
    images, labels = torch.rand(10_000, 3), torch.arange(10_000) % 10
    calls = []

    def test_data(root, *, train, download, transform):
        calls.append((train, download, transform))
        return TensorDataset(images, labels)

    monkeypatch.setattr(evaluate, "CIFAR10", test_data)
    before = path.read_bytes()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    output = tmp_path / "evaluation"
    metrics = evaluate.evaluate_clean_checkpoint(
        path,
        data_dir=tmp_path / "data",
        output_dir=output,
        batch_size=333,
        num_workers=0,
        device_name="cpu",
    )
    with torch.no_grad():
        expected = model(images)
    assert calls[0][:2] == (False, True) and len(calls) == 1
    assert isinstance(calls[0][2], evaluate.transforms.ToTensor)
    assert metrics["accuracy"] == pytest.approx(
        (expected.argmax(1) == labels).sum().item() / 10_000
    )
    assert metrics["cross_entropy"] == pytest.approx(
        nn.functional.cross_entropy(expected, labels).item()
    )
    assert metrics["num_examples"] == 10_000
    assert metrics["checkpoint_epoch"] == 199
    assert metrics["checkpoint_sha256"] == hashlib.sha256(before).hexdigest()
    assert json.loads((output / "metrics.json").read_text()) == metrics
    with np.load(output / "predictions.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(predictions["indices"], np.arange(10_000))
        np.testing.assert_array_equal(predictions["labels"], labels.numpy())
        np.testing.assert_array_equal(predictions["predicted_labels"], expected.argmax(1).numpy())
        np.testing.assert_allclose(predictions["logits"], expected.numpy(), atol=1e-6)
    assert path.read_bytes() == before
    assert not model.training
    assert all(torch.equal(state[key], value) for key, value in model.state_dict().items())
    assert not list(output.glob("*.tmp"))
    with pytest.raises(FileExistsError, match="nonempty"):
        evaluate.evaluate_clean_checkpoint(path, data_dir=tmp_path, output_dir=output)


@pytest.mark.parametrize("kind", ["synthetic", "last", "short-test-set"])
def test_invalid_evaluation_fails_before_saving(tmp_path, monkeypatch, checkpoint, kind):
    path, _ = checkpoint
    saved = torch.load(path, weights_only=True)
    if kind == "synthetic":
        saved["protocol"]["dataset"] = "FakeData"
    elif kind == "last":
        del saved["validation_accuracy"]
    torch.save(saved, path)
    calls = []

    def test_data(*args, **kwargs):
        calls.append(kwargs)
        return TensorDataset(torch.rand(9, 3), torch.zeros(9, dtype=torch.long))

    monkeypatch.setattr(evaluate, "CIFAR10", test_data)
    output = tmp_path / "evaluation"
    with pytest.raises(ValueError):
        evaluate.evaluate_clean_checkpoint(
            path,
            data_dir=tmp_path,
            output_dir=output,
            num_workers=0,
            device_name="cpu",
        )
    assert not output.exists()
    assert len(calls) == (1 if kind == "short-test-set" else 0)


def test_prediction_collection_uses_eval_mode_and_rejects_nonfinite_logits():
    class FixedModel(nn.Module):
        def forward(self, images):
            assert not self.training and not torch.is_grad_enabled()
            return images

    images = torch.randn(3, 10)
    labels = torch.tensor([0, 1, 2])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    logits, actual_labels = evaluate.collect_predictions(FixedModel(), loader, torch.device("cpu"))
    assert torch.equal(logits, images) and torch.equal(actual_labels, labels)
    images[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite"):
        evaluate.collect_predictions(FixedModel(), loader, torch.device("cpu"))


def test_nonfinite_test_loss_is_not_saved(tmp_path, monkeypatch, checkpoint):
    path, _ = checkpoint
    dataset = TensorDataset(torch.zeros(10_000, 3), torch.ones(10_000, dtype=torch.long))
    monkeypatch.setattr(evaluate, "CIFAR10", lambda *args, **kwargs: dataset)
    logits = torch.full((10_000, 10), -3e38)
    logits[:, 0] = 3e38
    monkeypatch.setattr(evaluate, "collect_predictions", lambda *args: (logits, dataset.tensors[1]))
    output = tmp_path / "evaluation"
    with pytest.raises(RuntimeError, match="Non-finite test loss"):
        evaluate.evaluate_clean_checkpoint(
            path, data_dir=tmp_path, output_dir=output, num_workers=0, device_name="cpu"
        )
    assert not output.exists()


@pytest.fixture
def evaluation_cells(tmp_path):
    notebook = json.loads(
        (
            Path(__file__).resolve().parents[1] / "notebooks/02_kaggle_clean_evaluation.ipynb"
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
def test_evaluation_notebook_restores_inputs_without_modifying_originals(
    tmp_path, evaluation_cells, expanded
):
    input_root = tmp_path / "input/data"
    input_root.mkdir(parents=True)
    project = input_root / "project-source.zip"
    backup = input_root / "baseline-results.zip"
    with ZipFile(project, "w") as archive:
        archive.writestr("pyproject.toml", "[project]\nname = 'test'\n")
        archive.writestr("configs/baseline.json", "{}")
        archive.writestr("src/robust_image_classification/evaluate.py", "# test source\n")
    with ZipFile(backup, "w") as archive:
        archive.writestr("baseline-seed0/best.pt", b"saved weights")
        archive.writestr("baseline-seed0/config.json", "{}")
        archive.writestr("splits/cifar10-seed42.json", "{}")
    if expanded:
        for path in (project, backup):
            with ZipFile(path) as archive:
                archive.extractall(input_root)
            path.unlink()
    originals = {str(path): path.read_bytes() for path in input_root.rglob("*") if path.is_file()}
    namespace = {}
    exec(compile(evaluation_cells["clean-eval-inputs"], "evaluation-inputs", "exec"), namespace)
    assert namespace["checkpoint_file"].read_bytes() == b"saved weights"
    assert {
        str(path): path.read_bytes() for path in input_root.rglob("*") if path.is_file()
    } == originals
    with pytest.raises(FileExistsError, match="already restored"):
        exec(compile(evaluation_cells["clean-eval-inputs"], "evaluation-inputs", "exec"), {})


@pytest.mark.parametrize("unsafe", [False, True])
def test_evaluation_notebook_rejects_missing_or_unsafe_inputs(tmp_path, evaluation_cells, unsafe):
    if unsafe:
        input_root = tmp_path / "input"
        input_root.mkdir()
        with ZipFile(input_root / "project-source.zip", "w") as archive:
            archive.writestr("../outside", "unsafe")
    with pytest.raises(ValueError if unsafe else FileNotFoundError):
        exec(compile(evaluation_cells["clean-eval-inputs"], "evaluation-inputs", "exec"), {})
    assert not (tmp_path / "working").exists()


def test_evaluation_notebook_exports_saved_results_in_a_fresh_kernel(tmp_path, evaluation_cells):
    results = tmp_path / "working/clean-test-evaluation"
    results.mkdir(parents=True)
    metrics = {"num_examples": 10_000, "split": "test", "accuracy": 0.9}
    (results / "metrics.json").write_text(json.dumps(metrics))
    np.savez_compressed(results / "predictions.npz", labels=np.zeros(10_000, dtype=np.int64))
    namespace = {}
    exec(compile(evaluation_cells["clean-eval-export"], "evaluation-export", "exec"), namespace)
    with ZipFile(namespace["destination"]) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("clean-test-evaluation/metrics.json")) == metrics
        assert (
            archive.read("clean-test-evaluation/predictions.npz")
            == (results / "predictions.npz").read_bytes()
        )
    assert not namespace["temporary"].exists()
