# AquaSustain-Bench 🐟

**A Standardised Multi-Farm Benchmark Dataset and Evaluation Framework for Aquaculture Water Quality Prediction, Disease Risk Detection, and Autonomous Sustainability Control**

[![License: CC BY 4.0](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgreen.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-orange.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Live-brightgreen.svg)](https://drwae.github.io/AquaSustain-Bench)
[![Paper](https://img.shields.io/badge/Paper-Scientific%20Data-red.svg)](#citation)

---

## Overview

AquaSustain-Bench is the **first open benchmark** for commercial aquaculture precision intelligence. It provides:

- **47.8 million** validated sensor-timestep observations from **12 commercial farms**
- **3 countries** (Egypt 🇪🇬 · Saudi Arabia 🇸🇦 · Bangladesh 🇧🇩)
- **3 system types** (Nile tilapia earthen ponds · whiteleg shrimp biofloc RAS · catla/rohu polyculture ponds)
- **551 IoT sensor nodes** across all farms
- **228 documented disease and anomaly events** with ground-truth labels
- **8 standardised benchmark tasks** with online leaderboard
- **12 baseline model implementations** (7 published + 5 AquaFarm stack models)

---

## Repository Structure

```
aquasustain-bench/
├── README.md                          ← This file
├── LICENSE                            ← MIT (code) / CC BY 4.0 (data)
├── CITATION.cff                       ← Citation metadata
├── requirements.txt                   ← Python dependencies
├── setup.py                           ← Package installer
│
├── data/                              ← Dataset loaders & schema
│   ├── README_data.md                 ← Data schema documentation
│   ├── farm_metadata/                 ← Farm configs, sensor topology, physics constants
│   │   ├── farm_configs.json          ← All 12 farm configurations
│   │   ├── sensor_adjacency/          ← ST-GNN adjacency matrices (per farm)
│   │   └── biogeochemical_constants/  ← UKF-calibrated rate constants (per farm)
│   ├── raw_sensors/                   ← Raw sensor readings with QC flags
│   ├── validated_sensors/             ← Validated + gap-filled time series
│   ├── disease_events/                ← Ground truth labels (228 events)
│   │   ├── disease_events_master.csv  ← All events, all farms
│   │   └── binary_labels/            ← 15-min resolution binary label files
│   ├── actuator_history/              ← CPS command logs (77,380 steps)
│   ├── digital_twin_states/           ← AquaFarm-DT state vectors
│   └── model_outputs/                 ← AquaFarm stack inference outputs
│
├── evaluation/                        ← Evaluation framework
│   ├── metrics.py                     ← All Task 1–8 metrics
│   ├── splits.py                      ← Chronological 70/15/15 split generator
│   ├── statistical_tests.py           ← Wilcoxon + Bonferroni correction
│   └── leaderboard/
│       ├── submit.py                  ← Submission validator & formatter
│       └── evaluate_submission.py     ← Server-side evaluator
│
├── tasks/                             ← Task definitions & protocols
│   ├── task1_wq_forecasting.py
│   ├── task2_event_detection.py
│   ├── task3_control.py
│   ├── task4_transfer_learning.py
│   ├── task5_onboarding.py
│   ├── task6_digital_twin.py
│   ├── task7_cps_latency.py
│   └── task8_federated.py
│
├── baselines/                         ← Baseline model implementations
│   ├── persistence/
│   ├── xgboost_baseline/
│   ├── lstm_baseline/
│   ├── gru_baseline/
│   ├── tcn_baseline/
│   ├── vanilla_transformer/
│   ├── st_gcn/
│   └── aquafarm_x/                    ← AquaFarm-X (PINN-Transformer)
│
├── scripts/                           ← Utility scripts
│   ├── download_data.py               ← Download dataset from Zenodo
│   ├── generate_splits.py             ← Reproduce train/val/test splits
│   ├── run_all_baselines.py           ← Reproduce all Table 5–7 results
│   └── validate_submission.py         ← Validate a submission file
│
├── figures/                           ← All paper figures (reproducible)
│   ├── reproduce_all_figures.py
│   └── *.png
│
├── docs/                              ← Extended documentation
│   ├── dataset_schema.md
│   ├── task_protocols.md
│   ├── submission_format.md
│   └── leaderboard_rules.md
│
└── tests/                             ← Unit tests
    ├── test_metrics.py
    ├── test_splits.py
    └── test_baselines.py
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/elmessery-lab/aquasustain-bench.git
cd aquasustain-bench
pip install -r requirements.txt
pip install -e .
```

### 2. Download the dataset

```bash
python scripts/download_data.py --output_dir ./data/downloaded
```

Or download manually from **Zenodo**: [https://doi.org/10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX)

### 3. Load data and run evaluation

```python
from aquasustain_bench import AquaSustainBench

# Load benchmark
bench = AquaSustainBench(data_dir='./data/downloaded')

# Get train/val/test split for one farm
train, val, test = bench.get_splits(farm_id='A1', task=1)

# Evaluate your model
from evaluation.metrics import task1_metrics
results = task1_metrics(predictions=your_preds, targets=test['wq'])
print(results)
# {'do_rmse_72h': 0.31, 'tan_rmse_72h': 0.12, 'skill_score': 0.78, 'picp_90': 0.89}
```

### 4. Reproduce all baseline results

```bash
python scripts/run_all_baselines.py --task 1 --farm all --output results/
```

---

## The 12 Partner Farms

| Farm | Location | Species | System type | Nodes | Months | Readings (×10⁶) | Events |
|:----:|----------|---------|-------------|:-----:|:------:|:---------------:|:------:|
| A1 | Kafr El-Sheikh, Egypt (31.1°N, 30.9°E) | *O. niloticus* | Earthen pond | 52 | 14 | 8.72 | 15 |
| A2 | Kafr El-Sheikh East, Egypt (31.2°N, 31.1°E) | *O. niloticus* | Earthen pond | 48 | 12 | 7.94 | 10 |
| A3 | Damanhour, Egypt (31.0°N, 30.5°E) | *O. niloticus* | Earthen pond | 44 | 10 | 6.82 | 7 |
| A4 | Kafr El-Sheikh West, Egypt (31.0°N, 30.7°E) | *O. niloticus* | Earthen pond | 41 | 9 | 5.96 | 6 |
| B1 | Riyadh, Saudi Arabia (24.8°N, 46.6°E) | *L. vannamei* | Biofloc RAS | 38 | 15 | 6.14 | 12 |
| B2 | Riyadh North, Saudi Arabia (25.0°N, 46.7°E) | *L. vannamei* | Biofloc RAS | 34 | 11 | 5.24 | 9 |
| B3 | Al-Kharj, Saudi Arabia (24.1°N, 47.3°E) | *L. vannamei* | Biofloc RAS | 31 | 9 | 4.18 | 6 |
| C1 | Mymensingh, Bangladesh (24.7°N, 90.4°E) | *C. catla / L. rohita* | Polyculture pond | 61 | 18 | 9.86 | 38 |
| C2 | Mymensingh South, Bangladesh (24.5°N, 90.5°E) | *C. catla / L. rohita* | Polyculture pond | 54 | 12 | 8.14 | 32 |
| C3 | Netrokona, Bangladesh (24.9°N, 90.7°E) | *C. catla / L. rohita* | Polyculture pond | 49 | 10 | 7.22 | 29 |
| C4 | Kishorganj, Bangladesh (24.4°N, 90.8°E) | *C. catla / L. rohita* | Polyculture pond | 47 | 9 | 6.64 | 28 |
| C5 | Jamalpur, Bangladesh (25.0°N, 89.9°E) | *C. catla / L. rohita* | Polyculture pond | 52 | 10 | 7.54 | 36 |
| **Total** | | 3 species | 3 system types | **551** | | **47.8** | **228** |

---

## Eight Benchmark Tasks

| Task | Name | Primary metric | Scope |
|:----:|------|----------------|-------|
| 1 | Water Quality Forecasting (72 h) | DO RMSE (mg/L) | All 12 farms |
| 2 | Event Detection & Early Warning | DO crash AUROC | All 12 farms |
| 3 | Autonomous Sustainability Control | Pareto Efficiency Score | 3 original sites |
| 4 | Cross-Farm Transfer Learning | 72-h DO RMSE | 12 farms × 6 scenarios |
| 5 | New-Farm Onboarding Speed | Weeks to target RMSE | Site D (Norway) |
| 6 | Digital Twin State Estimation | DT DO RMSE (mg/L) | All 12 farms |
| 7 | CPS Pipeline Latency | E2E latency P99 (ms) | 3 original sites |
| 8 | Federated Multi-Farm Learning | Fleet DO RMSE (mg/L) | 12-farm fleet |

---

## Baseline Results (Task 1 — 72-h DO RMSE)

| Model | Site A | Site B | Site C | Fleet mean | Skill Score |
|-------|:------:|:------:|:------:|:----------:|:-----------:|
| Persistence | 1.31 | 1.08 | 2.94 | 1.78 | 0.00 |
| XGBoost | 0.88 | 0.72 | 1.98 | 1.19 | 0.33 |
| LSTM | 0.67 | 0.54 | 1.51 | 0.91 | 0.49 |
| GRU | 0.64 | 0.52 | 1.46 | 0.87 | 0.51 |
| TCN | 0.58 | 0.47 | 1.34 | 0.80 | 0.55 |
| Vanilla Transformer | 0.52 | 0.42 | 1.14 | 0.69 | 0.61 |
| ST-GCN | 0.44 | 0.36 | 1.01 | 0.60 | 0.66 |
| **AquaFarm-X** | **0.24** | **0.27** | **0.33** | **0.28** | **0.84** |

Submit to the [leaderboard](https://aquasustain-bench.github.io) to compare your model.

---

## Citation

```bibtex
@article{elmessery2026aquasustain,
  title   = {{AquaSustain-Bench}: A Standardised Multi-Farm Benchmark Dataset
             and Evaluation Framework for Aquaculture Water Quality Prediction,
             Disease Risk Detection, and Autonomous Sustainability Control},
  author  = {El-Messery, Wael M.},
  journal = {Scientific Data},
  year    = {2026},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/elmessery-lab/aquasustain-bench}
}
```

---

## Licence

- **Dataset** (all files under `data/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Code** (all `.py` files): [MIT Licence](LICENSE)

---

## Contact

Wael M. El-Messery — wael.elmessery@agr.kfs.edu.eg  
Department of Agricultural Engineering, Kafrelsheikh University, Egypt

Issues and pull requests are welcome. For data access questions, open a GitHub Issue or contact via email.
