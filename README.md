# CIFAR-10 Robustness and Confidence Calibration

A personal PyTorch study comparing a standard ResNet-18 with **augmentation-only
AugMix** on CIFAR-10. It measures clean accuracy, corruption robustness,
adversarial vulnerability and confidence calibration.

## Results

| Model | Clean accuracy | Mean CIFAR-10-C accuracy | Cumulative PGD20 + PGD50 x3 |
|---|---:|---:|---:|
| Baseline | 95.04% | 74.35% | 0.01% |
| AugMix | 95.22% | 86.77% | 0.00% |

- AugMix improved mean corruption accuracy by **12.4248 percentage points**.
- Validation-only temperature scaling reduced clean-test ECE:
  **2.75% to 1.31%** for the baseline and **2.55% to 1.13%** for AugMix.
- Clean NLL and Brier scores also improved. Accuracy did not change, and
  adversarial predictions remained highly overconfident.

See the [final report](results/calibration/final-report.md),
[metric table](results/calibration/scores.csv) and reliability plots for
[baseline](results/calibration/baseline/reliability.png) and
[AugMix](results/calibration/augmix/reliability.png).

## Technical report

Read the [research-style technical report](paper/paper.pdf), with
[LaTeX source](paper/manuscript.tex) and [references](paper/references.bib).
It describes the completed single-seed study, not a novel defense or a
peer-reviewed publication.

To rebuild with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd paper
tectonic manuscript.tex
mv manuscript.pdf paper.pdf
```

Alternatively, upload the repository contents to Overleaf and select
`paper/manuscript.tex` as the main document; keep the existing result images
at their relative paths. Review the draft before academic submission.

## Contents

- `src/`: training, evaluation, PGD, AugMix and temperature-scaling code.
- `configs/`, `splits/`, `tests/`: experiment settings, original split and tests.
- `notebooks/`: maintained Kaggle workflows, numbered in execution order.
- `results/`: verified training summaries, predictions, tables and plots.
- `archives/`: compact result ZIPs and the Kaggle project-source ZIP.
- `paper/`: technical-report manuscript, bibliography and compiled PDF.

## Setup and checks

Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests scripts
```

Offline smoke test; its synthetic accuracy is not a CIFAR-10 result:

```bash
python -m robust_image_classification.train \
  --smoke-test --epochs 1 --num-workers 0 --device cpu --output-dir runs/smoke
```

## Reproduce the experiments

| Step | Notebook |
|---|---|
| 1. Train baseline | [01_kaggle_baseline_training.ipynb](notebooks/01_kaggle_baseline_training.ipynb) |
| 2. Clean evaluation | [02_kaggle_clean_evaluation.ipynb](notebooks/02_kaggle_clean_evaluation.ipynb) |
| 3. Corruption evaluation | [03_kaggle_corruption_evaluation.ipynb](notebooks/03_kaggle_corruption_evaluation.ipynb) |
| 4. PGD evaluation | [04_kaggle_pgd_evaluation.ipynb](notebooks/04_kaggle_pgd_evaluation.ipynb) |
| 5. Train AugMix | [05_kaggle_augmix_training.ipynb](notebooks/05_kaggle_augmix_training.ipynb) |
| 6. Evaluate AugMix | [06_kaggle_augmix_evaluation.ipynb](notebooks/06_kaggle_augmix_evaluation.ipynb) |
| 7. Calibrate both models | [07_kaggle_temperature_scaling.ipynb](notebooks/07_kaggle_temperature_scaling.ipynb) |
| Optional timing pilot only | [08_kaggle_adversarial_training_pilot.ipynb](notebooks/08_kaggle_adversarial_training_pilot.ipynb) |

Attach `archives/project-source.zip` and the inputs listed in each notebook.
On Kaggle, enable Internet and use **Save Version > Save & Run All**.
Training and attack evaluation require suitable compute; calibration defaults to CPU.
Rebuild the source ZIP after code changes with `python scripts/build_project_zip.py`.

**Model weights and raw datasets are not tracked.** Supply `baseline-results.zip`
and `augmix-results.zip` from saved backups or separately published GitHub Release
assets when rerunning evaluation. Each model ZIP is approximately 119 MiB, above
GitHub's regular 100 MiB file limit. The included results can be inspected without
retraining.

## Scope and limitations

Both models used seed 0, 200 epochs and the same 45,000/5,000 training/validation
split. Temperature was fitted on validation data only, but that split was also
used for checkpoint selection. This is a completed **two-model study**, not an
adversarial defense or robustness certificate.

PGD calibration uses saved attacks on the original models, not fresh attacks
against temperature-scaled models. Raw corruption logits and adversarial pixels
were not retained. Full adversarial training, abstention and multiple seeds are
future work. Public calibration metadata uses repository-relative paths;
numeric results, predictions and original input checksums are unchanged.

## References and license

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) |
[CIFAR-10-C](https://zenodo.org/records/2535967) |
[AugMix](https://arxiv.org/abs/1912.02781) |
[Temperature scaling](https://arxiv.org/abs/1706.04599) |
[PGD adversarial training](https://arxiv.org/abs/1706.06083)

Project code is [MIT licensed](LICENSE). Third-party code and datasets retain
their respective licenses and terms.
