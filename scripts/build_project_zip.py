"""Build the source-only Kaggle input and refresh archive checksums."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    archives = project / "archives"
    archives.mkdir(exist_ok=True)
    files = [
        project / "pyproject.toml",
        project / "README.md",
        project / "LICENSE",
        project / "configs/baseline.json",
        project / "splits/cifar10-seed42.json",
        Path(__file__).resolve(),
        *sorted((project / "src/robust_image_classification").glob("*.py")),
    ]
    destination = archives / "project-source.zip"
    with TemporaryDirectory(prefix="source-build-", dir=archives) as temporary:
        candidate = Path(temporary) / destination.name
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=path.relative_to(project).as_posix())
        with ZipFile(candidate) as archive:
            if archive.testzip() is not None:
                raise ValueError("Source ZIP failed its CRC check.")
        candidate.replace(destination)
    checksums = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(archives.glob("*.zip"))
    ]
    (archives / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(f"Created {destination.name}; {len(files)} source files.")


if __name__ == "__main__":
    main()
