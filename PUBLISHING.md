# Publishing this project

This directory contains the prepared project and its existing Git metadata.
Commit the project files from this root; do not create a nested repository.

## GitHub repository

The repository files include the main README, MIT license, source code, tests,
eight maintained notebooks, verified results, compact archives and the
technical report in `paper/` (PDF, LaTeX source and bibliography).

The `.gitignore` excludes `release-assets/`, model checkpoints, datasets and
local environments. Do not upload `release-assets/` through GitHub's regular
file uploader or commit those files.

## GitHub Release assets

Upload these files separately to a GitHub Release:

- `release-assets/baseline-results.zip`
- `release-assets/augmix-results.zip`
- `release-assets/cifar10-robustness-and-calibration.zip` (optional project bundle)

The two model backups are approximately 119 MiB each, above GitHub's regular
100 MiB file limit. The project bundle contains code and results, not the model
backups or Git metadata.

`archives/SHA256SUMS` verifies the compact archives.
`release-assets/SHA256SUMS` verifies the model backups and project bundle.

The files have been copied and verified; no commit or push was performed.
