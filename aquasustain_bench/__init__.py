"""
aquasustain_bench/__init__.py
==============================
AquaSustain-Bench: Main entry point and dataset loader.

Usage
-----
    from aquasustain_bench import AquaSustainBench

    bench = AquaSustainBench(data_dir='./data/downloaded')

    # Get splits for one farm, Task 1
    train, val, test = bench.get_splits(farm_id='A1', task=1)

    # Evaluate predictions
    results = bench.evaluate(predictions, targets, task=1, farm_id='A1')
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from evaluation.metrics import (
    task1_metrics, task2_metrics, task3_metrics,
    task4_metrics, task5_metrics, task6_metrics,
    task7_metrics, task8_metrics
)
from evaluation.splits import get_all_splits, apply_split, FarmSplit

__version__ = "1.0.0"
__author__  = "Wael M. El-Messery"
__email__   = "wael.elmessery@agr.kfs.edu.eg"
__doi__     = "10.5281/zenodo.XXXXXXX"

# All 12 partner farm IDs
ALL_FARMS = ['A1','A2','A3','A4','B1','B2','B3','C1','C2','C3','C4','C5']

# Water quality parameter index mapping
WQ_PARAMS = {
    'DO':          0,   # Dissolved oxygen (mg/L)
    'TAN':         1,   # Total ammonia nitrogen (mg/L)
    'NO2':         2,   # Nitrite (mg/L)
    'pH':          3,   # pH
    'Turbidity':   4,   # Turbidity (NTU)
    'Temp':        5,   # Water temperature (°C)
}

# Task definitions
TASKS = {
    1: {'name': 'Water Quality Forecasting (72 h)',
        'primary_metric': 'DO RMSE (mg/L)',
        'scope': 'all_farms',
        'split': (0.70, 0.15, 0.15)},
    2: {'name': 'Event Detection & Early Warning',
        'primary_metric': 'DO crash AUROC',
        'scope': 'all_farms',
        'split': (0.70, 0.15, 0.15)},
    3: {'name': 'Autonomous Sustainability Control',
        'primary_metric': 'Pareto Efficiency Score',
        'scope': ['A1', 'B1', 'C1'],
        'split': 'deployment_period'},
    4: {'name': 'Cross-Farm Transfer Learning',
        'primary_metric': '72-h DO RMSE at Stage 3',
        'scope': 'transfer_scenarios',
        'n_scenarios': 6},
    5: {'name': 'New-Farm Onboarding Speed',
        'primary_metric': 'Weeks to target RMSE',
        'scope': 'onboarding_farm_D',
        'target_rmse': 0.38},
    6: {'name': 'Digital Twin State Estimation',
        'primary_metric': 'DT DO RMSE (mg/L)',
        'scope': 'all_farms',
        'n_state_vars': 7},
    7: {'name': 'CPS Pipeline Latency',
        'primary_metric': 'E2E latency P99 (ms)',
        'scope': ['A1', 'B1', 'C1'],
        'total_control_steps': 77380},
    8: {'name': 'Federated Multi-Farm Learning',
        'primary_metric': 'Fleet DO RMSE (mg/L)',
        'scope': 'all_farms',
        'negative_baselines': {'naive_fedavg_fleet': 0.384,
                               'local_only_fleet':   0.343}},
}


class AquaSustainBench:
    """
    AquaSustain-Bench dataset loader and evaluation interface.

    Parameters
    ----------
    data_dir : path to downloaded dataset (from Zenodo)

    Example
    -------
    >>> bench = AquaSustainBench('./data')
    >>> train, val, test = bench.get_splits('A1', task=1)
    >>> results = bench.evaluate(preds, test['wq'], task=1, farm_id='A1')
    """

    def __init__(self, data_dir: Union[str, Path] = './data'):
        self.data_dir  = Path(data_dir)
        self.splits    = get_all_splits()
        self._metadata = self._load_metadata()

    def _load_metadata(self) -> Dict:
        meta_path = self.data_dir / 'farm_metadata' / 'farm_configs.json'
        if meta_path.exists():
            with open(meta_path) as f:
                return json.load(f)
        return {}

    # ── Data loading ──────────────────────────────────────────────────────────
    def load_wq(self, farm_id: str, validated: bool = True) -> np.ndarray:
        """
        Load water quality time series for one farm.

        Returns
        -------
        np.ndarray of shape (T, 6) — timesteps × [DO, TAN, NO2, pH, Turb, Temp]
        """
        subdir = 'validated_sensors' if validated else 'raw_sensors'
        path = self.data_dir / subdir / f'{farm_id}_wq.npy'
        if path.exists():
            return np.load(path)
        raise FileNotFoundError(
            f"Data not found: {path}\n"
            f"Download with: python scripts/download_data.py")

    def load_disease_labels(self, farm_id: str) -> np.ndarray:
        """
        Load binary disease event labels at 15-minute resolution.

        Returns
        -------
        np.ndarray of shape (T,) — 1 = event active, 0 = normal
        """
        path = self.data_dir / 'disease_events' / 'binary_labels' / \
               f'{farm_id}_binary_labels.npy'
        if path.exists():
            return np.load(path)
        raise FileNotFoundError(f"Labels not found: {path}")

    def load_actuator_history(self, farm_id: str) -> np.ndarray:
        """
        Load CPS actuator command history.

        Returns
        -------
        np.ndarray of shape (T, 4) — [feed_rate, aeration_duty, exchange_flow, backwash]
        """
        path = self.data_dir / 'actuator_history' / f'{farm_id}_actuators.npy'
        if path.exists():
            return np.load(path)
        raise FileNotFoundError(f"Actuator data not found: {path}")

    def load_dt_states(self, farm_id: str) -> np.ndarray:
        """
        Load AquaFarm-DT digital twin state vectors.

        Returns
        -------
        np.ndarray of shape (T, 7) — [DO, TAN, NO2, pH, PO4, Temp, Turbidity]
        """
        path = self.data_dir / 'digital_twin_states' / f'{farm_id}_dt_states.npy'
        if path.exists():
            return np.load(path)
        raise FileNotFoundError(f"DT states not found: {path}")

    # ── Split interface ───────────────────────────────────────────────────────
    def get_splits(self, farm_id: str, task: int = 1
                   ) -> Tuple[Dict, Dict, Dict]:
        """
        Get train/val/test data dictionaries for one farm and task.

        Parameters
        ----------
        farm_id : farm identifier (e.g. 'A1')
        task    : benchmark task number (1–8)

        Returns
        -------
        (train_dict, val_dict, test_dict) each with relevant keys
        """
        split = self.splits[farm_id]
        wq    = self.load_wq(farm_id)

        def make_dict(partition):
            d = {'wq': apply_split(wq, split, partition)}
            if task in (2, 6):
                try:
                    labels = self.load_disease_labels(farm_id)
                    d['disease_labels'] = apply_split(labels, split, partition)
                except FileNotFoundError:
                    pass
            if task == 6:
                try:
                    dt = self.load_dt_states(farm_id)
                    d['dt_states'] = apply_split(dt, split, partition)
                except FileNotFoundError:
                    pass
            if task in (3, 7):
                try:
                    act = self.load_actuator_history(farm_id)
                    d['actuators'] = apply_split(act, split, partition)
                except FileNotFoundError:
                    pass
            return d

        return make_dict('train'), make_dict('val'), make_dict('test')

    def get_split_info(self, farm_id: str) -> FarmSplit:
        """Return the FarmSplit object for a farm."""
        return self.splits[farm_id]

    # ── Evaluation interface ──────────────────────────────────────────────────
    def evaluate(self, predictions: np.ndarray,
                 targets: np.ndarray,
                 task: int,
                 farm_id: Optional[str] = None,
                 **kwargs) -> Dict:
        """
        Evaluate predictions against targets for the specified task.

        Parameters
        ----------
        predictions : model predictions (shape depends on task)
        targets     : ground truth (same shape as predictions)
        task        : benchmark task number (1–8)
        farm_id     : farm identifier (required for Tasks 1,2,6)
        **kwargs    : additional task-specific arguments

        Returns
        -------
        dict with all metric values for the task
        """
        dispatch = {
            1: task1_metrics,
            2: task2_metrics,
            3: task3_metrics,
            4: task4_metrics,
            5: task5_metrics,
            6: task6_metrics,
            7: task7_metrics,
            8: task8_metrics,
        }
        if task not in dispatch:
            raise ValueError(f"Task must be 1–8, got {task}")

        fn = dispatch[task]
        return fn(predictions, targets, **kwargs)

    # ── Utility ───────────────────────────────────────────────────────────────
    def farm_info(self, farm_id: str) -> Dict:
        """Return metadata for one farm."""
        return self._metadata.get('farms', {}).get(farm_id, {})

    def task_info(self, task: int) -> Dict:
        """Return task definition for one task."""
        return TASKS.get(task, {})

    def list_farms(self) -> List[str]:
        """Return list of all 12 farm IDs."""
        return ALL_FARMS.copy()

    def benchmark_summary(self) -> str:
        """Print a summary of the benchmark."""
        lines = [
            "=" * 60,
            "AquaSustain-Bench v1.0.0",
            "=" * 60,
            f"  Farms:           {len(ALL_FARMS)} commercial partner farms",
            f"  Countries:       Egypt, Saudi Arabia, Bangladesh",
            f"  System types:    Earthen pond, Biofloc RAS, Polyculture pond",
            f"  Sensor nodes:    551 IoT nodes",
            f"  Total readings:  47.8 million (validated)",
            f"  Disease events:  228 (ground truth labelled)",
            f"  Benchmark tasks: 8 (Tasks 1–8)",
            f"  Split strategy:  Chronological 70/15/15",
            f"  Dataset licence: CC BY 4.0",
            f"  Code licence:    MIT",
            f"  DOI:             10.5281/zenodo.XXXXXXX",
            f"  Leaderboard:     https://aquasustain-bench.github.io",
            "=" * 60,
        ]
        return "\n".join(lines)

    def __repr__(self):
        return (f"AquaSustainBench(data_dir='{self.data_dir}', "
                f"farms={len(ALL_FARMS)}, tasks=8)")
