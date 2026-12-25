import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from robust_image_classification.train import TrainingConfig


@pytest.fixture
def kaggle_cells(tmp_path: Path) -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / "notebooks/01_kaggle_baseline_training.ipynb"
    notebook = json.loads(path.read_text())
    return {
        tag: "".join(cell["source"])
        .replace('Path("/kaggle/input")', f"Path({str(tmp_path / 'input')!r})")
        .replace('Path("/kaggle/working")', f"Path({str(tmp_path / 'working')!r})")
        for cell in notebook["cells"]
        for tag in cell["metadata"].get("tags", [])
    }


@pytest.fixture
def kaggle_project(tmp_path: Path) -> Path:
    dataset = tmp_path / "input/project"
    dataset.mkdir(parents=True)
    archive_path = dataset / "project-source.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("pyproject.toml", "[project]\nname = 'baseline-test'\n")
        archive.writestr("src/robust_image_classification/train.py", "# test source\n")
        archive.writestr("configs/baseline.json", json.dumps(asdict(TrainingConfig())))
    return archive_path


def execute(source: str, namespace: dict) -> None:
    exec(compile(source, "kaggle-notebook-cell", "exec"), namespace)


def create_backup(path: Path, *, dataset: str = "CIFAR10", include_best: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("baseline-seed0/last.pt", b"saved checkpoint")
        if include_best:
            archive.writestr("baseline-seed0/best.pt", b"best checkpoint")
        archive.writestr(
            "baseline-seed0/history.csv",
            "epoch,training_loss,validation_loss,training_accuracy,validation_accuracy\n"
            "88,0.22,0.37,0.926,0.8812\n",
        )
        archive.writestr(
            "baseline-seed0/config.json",
            json.dumps({"config": asdict(TrainingConfig()), "dataset": dataset}),
        )
        archive.writestr("splits/cifar10-seed42.json", '{"saved": "original split"}')


@pytest.mark.parametrize("expanded", [False, True])
def test_kaggle_project_setup_and_new_run(tmp_path, kaggle_cells, kaggle_project, expanded):
    if expanded:
        with ZipFile(kaggle_project) as archive:
            archive.extractall(kaggle_project.parent)
        kaggle_project.unlink()
    namespace = {}
    execute(kaggle_cells["kaggle-extract"], namespace)
    assert (namespace["project"] / "src/robust_image_classification/train.py").is_file()
    execute(kaggle_cells["kaggle-restore"], namespace)
    assert not namespace["resume"]
    assert namespace["config"] == TrainingConfig()
    assert not namespace["run_dir"].exists()


def test_kaggle_missing_project_fails_without_creating_working_outputs(tmp_path, kaggle_cells):
    with pytest.raises(FileNotFoundError, match="Attach exactly one"):
        execute(kaggle_cells["kaggle-extract"], {})
    assert not (tmp_path / "working").exists()


def test_kaggle_rejects_unsafe_project_before_extraction(tmp_path, kaggle_cells, kaggle_project):
    with ZipFile(kaggle_project, "a") as archive:
        archive.writestr("../outside.py", "unsafe")
    with pytest.raises(ValueError, match="unsafe path"):
        execute(kaggle_cells["kaggle-extract"], {})
    assert not (tmp_path / "working/outside.py").exists()
    assert not (tmp_path / "working/robust-baseline").exists()


@pytest.mark.parametrize("expanded", [False, True])
def test_kaggle_restore_and_export_preserve_exact_backup_files(
    tmp_path, kaggle_cells, kaggle_project, expanded
):
    backup = tmp_path / "input/recovery/baseline-results.zip"
    create_backup(backup)
    with ZipFile(backup) as archive:
        expected = {name: archive.read(name) for name in archive.namelist()}
        if expanded:
            archive.extractall(backup.parent)
    if expanded:
        backup.unlink()
    namespace = {}
    execute(kaggle_cells["kaggle-extract"], namespace)
    execute(kaggle_cells["kaggle-restore"], namespace)
    assert namespace["resume"]
    assert namespace["config"] == TrainingConfig()
    assert namespace["split_file"].read_bytes() == expected["splits/cifar10-seed42.json"]
    # Re-running setup must not replace newer checkpoints with the attached older backup.
    (namespace["run_dir"] / "last.pt").write_bytes(b"newer checkpoint")
    execute(kaggle_cells["kaggle-restore"], namespace)
    assert (namespace["run_dir"] / "last.pt").read_bytes() == b"newer checkpoint"
    (namespace["run_dir"] / "last.pt.tmp").write_bytes(b"partial write")
    execute(kaggle_cells["kaggle-export"], namespace)
    with ZipFile(namespace["destination"]) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(expected)
        assert archive.read("baseline-seed0/last.pt") == b"newer checkpoint"
        for name in expected.keys() - {"baseline-seed0/last.pt"}:
            assert (
                hashlib.sha256(archive.read(name)).digest()
                == hashlib.sha256(expected[name]).digest()
            )
    assert not namespace["temporary"].exists()


@pytest.mark.parametrize(
    "dataset,include_best,error",
    [
        ("FakeData", True, ValueError),
        ("CIFAR10", False, FileNotFoundError),
    ],
)
def test_kaggle_rejects_synthetic_or_incomplete_recovery(
    tmp_path, kaggle_cells, kaggle_project, dataset, include_best, error
):
    create_backup(
        tmp_path / "input/recovery/baseline-results.zip",
        dataset=dataset,
        include_best=include_best,
    )
    namespace = {}
    execute(kaggle_cells["kaggle-extract"], namespace)
    with pytest.raises(error):
        execute(kaggle_cells["kaggle-restore"], namespace)


def test_kaggle_export_does_not_replace_backup_when_checkpoint_missing(
    tmp_path, kaggle_cells, kaggle_project
):
    namespace = {}
    execute(kaggle_cells["kaggle-extract"], namespace)
    previous = tmp_path / "working/baseline-results.zip"
    previous.write_bytes(b"previous backup")
    with pytest.raises(FileNotFoundError, match="Cannot export"):
        execute(kaggle_cells["kaggle-export"], namespace)
    assert previous.read_bytes() == b"previous backup"


@pytest.mark.parametrize("action", ["kaggle-plot", "kaggle-export"])
def test_kaggle_saved_results_work_without_prior_kernel_variables(
    tmp_path, kaggle_cells, action, capsys
):
    backup = tmp_path / "input/recovery/baseline-results.zip"
    create_backup(backup)
    experiment = tmp_path / "working/robust-image-classification"
    with ZipFile(backup) as archive:
        expected = {name: archive.read(name) for name in archive.namelist()}
        archive.extractall(experiment)
    namespace = {}
    execute(kaggle_cells[action], namespace)
    if action == "kaggle-plot":
        namespace["plt"].close(namespace["fig"])
        assert (experiment / "baseline-seed0/learning-curves.png").is_file()
        assert "Completed epoch: 88/200" in capsys.readouterr().out
    else:
        with ZipFile(namespace["destination"]) as archive:
            assert {name: archive.read(name) for name in archive.namelist()} == expected
    for name, content in expected.items():
        assert (experiment / name).read_bytes() == content


def test_kaggle_smoke_runs_real_trainer_and_removes_synthetic_outputs(
    tmp_path, kaggle_cells, kaggle_project, monkeypatch
):
    namespace = {}
    execute(kaggle_cells["kaggle-extract"], namespace)
    execute(kaggle_cells["kaggle-restore"], namespace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        execute(
            kaggle_cells["kaggle-smoke"].replace('device_name="cuda"', 'device_name="cpu"'),
            namespace,
        )
    finally:
        torch.set_num_threads(threads)
    assert namespace["smoke_summary"]["smoke_test"]
    assert namespace["smoke_summary"]["completed_epochs"] == 1
    assert not list(scratch.iterdir())
    assert not namespace["run_dir"].exists()
