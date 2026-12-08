# Aerial Road Damage Detection and Classification Subsystem

Part of the master's thesis "Information System for Criticality Analysis of
Road Infrastructure Damage from Aerial Imagery" (specialty 124 — Systems
Analysis).

This module is the **data acquisition subsystem** of the information system:
it takes aerial images and returns defect geometry with a class label and
**uncertainty intervals**. The criticality assessment layers (L2–L4) are
implemented separately.

---

## What is off-the-shelf and what was built here

This is the key table for the defense. Every "own work" row has a separate,
measurable effect and a separate row in the ablation table.

| # | Component | Off-the-shelf solution | Own contribution | Where in code |
|---|---|---|---|---|
| 1 | Detector architecture | YOLO (Ultralytics) | — used as is | — |
| 2 | Initial weights | checkpoints trained on RDD2022 (ground-level imagery) | **initialization from a road-damage checkpoint instead of COCO**, with a measured effect | `train.py` (A0 vs A1) |
| 3 | **Class taxonomy** | each dataset has its own, incompatible one | **two-level taxonomy (FINE 5 / COARSE 3) with mappings from 7 sources, which makes it possible to use the largest aerial dataset without distorting its 12,365 annotations** | `taxonomy.py` |
| 4 | **Training scheme** | single-stage fine-tuning (all public repos) | **two-stage transfer: coarse aerial pre-training → fine-grained fine-tuning** | `train.py:two_stage` |
| 5 | Data preparation | scripts for a single dataset | **strict conversion with class projection, accounting of dropped annotations, and a hard failure on unknown classes** | `convert.py` |
| 6 | **Tiling of large frames** | SAHI (inference only) | **tiler for the training set with a controllable visibility threshold for clipped boxes** | `tile.py` |
| 7 | **Splits** | random per-file split | **group split that prevents tiles of the same frame from leaking between train/val** | `build.py` |
| 8 | Augmentations | typical dashcam settings | **augmentations for nadir imagery, consistent with the taxonomy** (rotation conflicts with the LC/TC classes) | `train.py:resolve_rotation` |
| 9 | **Evaluation of an off-the-shelf checkpoint** | none | **correct mapping between class spaces; a naive `val()` silently returns a wrong mAP** | `baseline.py` |
| 10 | **Uncertainty** | absent from every public repo | **split conformal prediction for box coordinates and for area, with a correction for conditional validity** | `conformal.py` |
| 11 | **Masks** | none | class-based routing: off-the-shelf SAM 2.1 (areal defects) + off-the-shelf crack-UNet (filamentary defects) — zero training | `taxonomy.py:MASKER_ROUTE` |
| 12 | **Metric layer** | none | **GSD treated as an uncertain input** with a documented prior per source; uncertainty propagated by Monte Carlo (JCGM 101) | `measure.py` |
| 13 | Tiled inference | SAHI | inference grid **identical** to the training grid + NMS in full-frame coordinates that accounts for the number of source tiles | `predict.py` |

**Statement for the defense:** public repositories do
`YOLO(COCO) → fine-tuning → RDD2022 (ground-level imagery)`. Here the model is
transferred to nadir aerial imagery via a two-level taxonomy, with leak-free
group splits, a correct comparison against the off-the-shelf checkpoint, and
quantified uncertainty. No new CNN is proposed — nor should one be, since the
contribution of the thesis lies in systems analysis, not in network
architecture.

---

## The most interesting result produced by `conformal.py`

A naive split conformal implementation claims a guarantee it does not have.
Experiment (`scripts/selftest.py`, 30 repetitions, calibration size 1500,
evaluation size 20,000, α = 0.10):

| Quantity | Mean coverage | Share of calibration samples with coverage ≥ 0.90 |
|---|---|---|
| per-coordinate (nominal 0.975) | 0.9755 | — |
| joint, marginal guarantee | 0.9073 | **87 %** |
| joint, with correction | 0.9337 | **100 %** |
| area, marginal guarantee | 0.9020 | **63 %** |
| area, with correction | 0.9116 | **97 %** |

In other words, the classical guarantee holds only **on average over
calibration samples**; for one specific sample, coverage falls below nominal
roughly half the time. The implemented correction (`conditional_delta`)
chooses the quantile index via the Beta(k, n+1−k) distribution so that
P(realized coverage ≥ 1−α) ≥ 1−δ. For n = 1500, α = 0.10, δ = 0.10 the
effective level rises from 0.9001 to 0.9101.

This is the difference between "I applied conformal prediction" and "I
applied conformal prediction correctly" — and it is fully reproducible with a
single command.

---

## Structure

```
rdc/
  taxonomy.py    two-level taxonomy + mappings for 7 sources + mask routing
  convert.py     VOC/YOLO -> unified YOLO with strict class projection
  tile.py        tiling of large frames with label recomputation
  build.py       dataset assembly + group split + composition report
  baseline.py    evaluation of an off-the-shelf checkpoint (zero training)
  train.py       two-stage transfer + ablation grid A0..A4
  predict.py     tiled inference + NMS in full-frame coordinates
  measure.py     layer L1: pixels -> metric units, GSD as an uncertain input
  conformal.py   split conformal for boxes and areas + conditional correction
  normative.py   layers L2/L3: normative severity + segment condition (DSTU/LTPP)
  criticality.py layer L4: weights (entropy/CRITIC/BWM), VIKOR, Monte Carlo/SMAA
  scenarios.py   road segments as ranking units + GIS context
scripts/
  selftest.py            self-check — run before every experiment
  fetch_data.py          dataset download (--list / --check / --minimal)
  make_fixtures.py       synthetic fixture for development without data
  run_pipeline.py        prepare-coarse / prepare-fine / baseline
  smoke_train.py         tiny training run — checks the training path
  calibrate_conformal.py calibration + in-domain and shifted coverage
  run_criticality.py     end-to-end L1->L2->L3->L4 run + report
docs/
  DATA.md         where to get each dataset, licenses, manual steps
  CHECKPOINTS.md  off-the-shelf checkpoints: what is downloaded, metrics, licenses
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make selftest                  # must finish with "Усі перевірки пройдено." (all checks passed)

make data                      # which sources are needed and which are present
make data-minimal              # download the required minimum
# or, while no data is available:
make fixtures                  # synthetic fixture in the source formats

make prepare                   # conversion + tiling + splits
make smoke DEVICE=mps EPOCHS=8 # check the training path locally
make criticality               # end-to-end L1-L4 run + ranking
make reports                   # metrology, normatives, taxonomy, criteria
```

The real training run is done on Kaggle: `make smoke DEVICE=0 IMGSZ=640 EPOCHS=30`.

## What has been verified in practice

The whole pipeline has been run end to end on the synthetic fixture
(`make fixtures && make prepare && make smoke && make calibrate`):

| Verified | Result |
|---|---|
| VOC and YOLO conversion with strict class projection | 5 classes, dropped classes accounted for |
| Tiling 2592×1944 -> 640 with label recomputation | 18 frames -> 157 tiles |
| Group split | 0 groups in two splits; `China_Drone` entirely in test |
| Two-stage transfer coarse3 -> fine5 | head re-initialized 3->5, backbone transferred, class space exact |
| Tiled inference + NMS in frame coordinates | works |
| Conformal calibration on real predictions | works, with a correct refusal when the sample is too small |
| **Layer L2**: value functions with breakpoints at DSTU 3587 thresholds | v(0.03 m²) = 0.5 by construction; P(exceedance) instead of yes/no |
| **Layer L3**: defectiveness per DSTU 8954 + non-compensatory screening | three INDEPENDENT indicators, "2 out of 3" rule |
| **Layer L4**: BWM, entropy, CRITIC, VIKOR, Monte Carlo | BWM reproduces the given weights with ξ* = 0; rank distributions |
| End-to-end L1->L4 run | 200 defects -> 50 segments -> ranking with P(rank ≤ 5) |

The fixture is a development tool, not scientific data. Each of its
directories contains a `FIXTURE.txt` marker, and `make fixtures` refuses to
overwrite real data.

### The target claim of the thesis is already produced

`make criticality` outputs rows like:

| Segment | Rank | Mean rank | P(rank ≤ 5) | P(first) |
|---|---|---|---|---|
| Н-38 km 27.8–27.9 | 1 | 1.0 | **0.999** | 0.976 |
| Т-18 km 81.8–81.9 | 2 | 2.7 | **0.965** | 0.001 |
| Т-36 km 148.4–148.5 | 5 | 5.0 | **0.813** | 0.017 |
| Т-23 km 105.8–105.9 | 6 | 7.2 | **0.161** | 0.000 |

The probability is computed jointly over measurement uncertainty and weight
uncertainty. The sharp drop between 5th and 6th place (0.813 -> 0.161) is a
justified cut-off point for a budget decision, not an arbitrary threshold.

### A planning figure produced by this run

For conformal box intervals at α = 0.10 with a Bonferroni correction over
4 coordinates (α per coordinate = 0.025), the requirements are:

- **n ≥ 39** matched pairs — for finite intervals (marginal guarantee);
- **n ≥ 146** — with the conditional-validity correction (δ = 0.10);
- for a scalar quantity (area) — n ≥ 9 and n ≥ 22 respectively.

This is a concrete requirement on validation split size that must be planned
in advance: conformal calibration on 24 pairs is impossible, and the code
reports this by default instead of passing off infinite intervals as a result.

## Experiment order

```
E0  baseline, no training   off-the-shelf checkpoint -> val() on China_Drone
E1  A0  COCO            -> fine5                      (as in public repos)
E2  A1  road ckpt       -> fine5                      (+initialization effect)
E3  A2  road ckpt       -> HighRPD coarse3 -> fine5    (+aerial pre-training effect)
E4  A3  A2 + tiling                                    (+tiling effect)
E5  A4  A2 @ imgsz=1024                                (+resolution effect)
E6  conformal: calibration + in-domain and shifted coverage
E7  masks: SAM 2.1 vs crack-UNet on filamentary classes
```

E0–E3 are the required minimum: they give the before/after table and three
isolated effects. The rest is done if time permits.

## Compute

Training is **not done on a Mac**: MPS runs at ≈ 1/6 of NVIDIA speed
([ultralytics#22778](https://github.com/ultralytics/ultralytics/issues/22778)).
Use Kaggle (2× T4, ~30 h/week) or Colab: `device="0"`.

Use the M4 Pro (`device="mps"`) for everything else: data preparation, SAM 2.1
labeling, inference, ONNX/CoreML export, and all conformal statistics — they
are CPU-bound.
