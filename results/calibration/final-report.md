# Baseline vs AugMix: Robustness and Calibration

## Scope

Two CIFAR ResNet-18 models, seed 0, the same 45,000/5,000 split and 200 training epochs.
AugMix is augmentation-only, not the three-view/JSD method.
This report covers the completed baseline and AugMix study.

## Robustness results

| Model | Selected epoch | Clean accuracy | Mean corruption accuracy | PGD20 | Cumulative PGD20 + PGD50 x3 |
|---|---:|---:|---:|---:|---:|
| baseline | 199 | 95.04% | 74.35% | 0.01% | 0.01% |
| augmix | 191 | 95.22% | 86.77% | 0.04% | 0.00% |

AugMix changes mean corruption accuracy by +12.4248 percentage points.
Strong-PGD results demonstrate vulnerability, not a robustness certificate.

## Calibration protocol

One positive scalar temperature per model minimizes NLL on the original 5,000 clean
validation images only. No model retraining, test fitting or attack-specific tuning.
Fit: float64 LBFGS on log-temperature. ECE: 15 equal-width top-label confidence bins
[i/15, (i+1)/15), with the final bin including 1; empty bins contribute zero weight.
Brier: mean sum of squared probability errors across all 10 classes (not divided by 10).

| Model | Temperature | Validation NLL before | Validation NLL after |
|---|---:|---:|---:|
| baseline | 1.306455 | 0.156061 | 0.142857 |
| augmix | 1.320743 | 0.150056 | 0.137110 |

## Test confidence metrics

| Model | Scope | State | Accuracy | NLL | ECE | Brier |
|---|---|---|---:|---:|---:|---:|
| baseline | clean | uncalibrated | 95.04% | 0.188779 | 0.027513 | 0.079176 |
| baseline | clean | calibrated | 95.04% | 0.169123 | 0.013086 | 0.075888 |
| baseline | pgd20 | uncalibrated | 0.01% | 15.480850 | 0.999167 | 1.998191 |
| baseline | pgd20 | calibrated | 0.01% | 11.850240 | 0.998779 | 1.997490 |
| baseline | pgd50 | uncalibrated | 0.01% | 17.779113 | 0.999785 | 1.999606 |
| baseline | pgd50 | calibrated | 0.01% | 13.608819 | 0.999689 | 1.999446 |
| augmix | clean | uncalibrated | 95.22% | 0.175488 | 0.025506 | 0.075810 |
| augmix | clean | calibrated | 95.22% | 0.157804 | 0.011281 | 0.072550 |
| augmix | pgd20 | uncalibrated | 0.04% | 18.094101 | 0.999572 | 1.998994 |
| augmix | pgd20 | calibrated | 0.04% | 13.700193 | 0.999385 | 1.998687 |
| augmix | pgd50 | uncalibrated | 0.00% | 20.672150 | 0.999949 | 1.999850 |
| augmix | pgd50 | calibrated | 0.00% | 15.651957 | 0.999917 | 1.999789 |

## Findings

- baseline: clean NLL 0.188779 -> 0.169123; ECE 0.027513 -> 0.013086.
- augmix: clean NLL 0.175488 -> 0.157804; ECE 0.025506 -> 0.011281.
- Every predicted class and accuracy is unchanged by the positive temperature.
- Lower validation NLL does not guarantee better test confidence metrics.

Calibrated ECE on the fixed cumulative-PGD50 predictions:
- baseline: 99.9689%.
- augmix: 99.9917%.
Temperature scaling is not an adversarial defense; the original attack failures remain.

## Reliability plots

Empty bins are omitted; nonempty bins can contain very different image counts.
Sparse bins can look noisy, while aggregate ECE weights each bin by its count.

![Baseline reliability plots](baseline/reliability.png)

![AugMix reliability plots](augmix/reliability.png)

Validation inference uses the fixed checkpoints on the recorded device; clean and PGD
test logits are reused from the original evaluation archives. Runtime versions and
device metadata are recorded in each model's calibration.json.

## Limitations and future work

- One training seed per method; no multi-seed uncertainty estimates.
- The same validation split was used for checkpoint selection and temperature fitting.
- PGD logits are reused from attacks on the uncalibrated models. This is post-hoc
  confidence evaluation on fixed attacked predictions, not a new calibrated-model attack.
- Corruption accuracy is included, but corruption calibration is not: per-image
  corruption logits were not saved. Raw adversarial pixels are also unavailable.
- Full adversarial training, abstention and multiple seeds are deferred.
- Model weights stay in their original backups, not in this calibration export.
