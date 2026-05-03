"""
evaluation/splits.py
====================
AquaSustain-Bench: Chronological 70/15/15 train/validation/test split generator.

CRITICAL: All splits are STRICTLY CHRONOLOGICAL.
Random splits are FORBIDDEN — they leak future data into training
and inflate reported metrics (see paper Section 7.1).

The server enforces this: submissions using random splits are rejected.
"""

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Exact split fractions (paper Section 4.1)
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15


@dataclass
class FarmSplit:
    """Train/val/test index split for one farm."""
    farm_id:    str
    n_total:    int
    train_end:  int    # exclusive upper index
    val_end:    int    # exclusive upper index
    test_end:   int    # = n_total
    train_frac: float  # actual fraction (may differ slightly from target)
    val_frac:   float
    test_frac:  float
    n_train:    int
    n_val:      int
    n_test:     int


def compute_split(n_timesteps: int,
                  farm_id: str,
                  train_frac: float = TRAIN_FRAC,
                  val_frac:   float = VAL_FRAC) -> FarmSplit:
    """
    Compute chronological split indices for a farm with n_timesteps observations.

    Parameters
    ----------
    n_timesteps : total number of 15-minute timesteps
    farm_id     : farm identifier
    train_frac  : fraction for training (default 0.70)
    val_frac    : fraction for validation (default 0.15)

    Returns
    -------
    FarmSplit with exact index boundaries
    """
    n_train = int(n_timesteps * train_frac)
    n_val   = int(n_timesteps * val_frac)
    n_test  = n_timesteps - n_train - n_val

    train_end = n_train
    val_end   = n_train + n_val
    test_end  = n_timesteps

    return FarmSplit(
        farm_id    = farm_id,
        n_total    = n_timesteps,
        train_end  = train_end,
        val_end    = val_end,
        test_end   = test_end,
        train_frac = round(n_train / n_timesteps, 4),
        val_frac   = round(n_val   / n_timesteps, 4),
        test_frac  = round(n_test  / n_timesteps, 4),
        n_train    = n_train,
        n_val      = n_val,
        n_test     = n_test,
    )


def apply_split(data: np.ndarray,
                split: FarmSplit,
                partition: str) -> np.ndarray:
    """
    Apply a FarmSplit to a data array.

    Parameters
    ----------
    data      : (T, ...) — time-first array
    split     : FarmSplit object
    partition : 'train' | 'val' | 'test'

    Returns
    -------
    Sliced array for the requested partition
    """
    if partition == 'train':
        return data[:split.train_end]
    elif partition == 'val':
        return data[split.train_end:split.val_end]
    elif partition == 'test':
        return data[split.val_end:split.test_end]
    else:
        raise ValueError(f"partition must be 'train', 'val', or 'test'; got '{partition}'")


# ── Pre-computed canonical splits (from paper) ────────────────────────────────
# All values in 15-minute timestep counts.
# Obs months × 30 days × 24 h × 4 steps/h (approx; exact values from paper)

FARM_READING_COUNTS = {
    'A1': 8_720_000,   # 8.72M retained readings (14 months)
    'A2': 7_940_000,
    'A3': 6_820_000,
    'A4': 5_960_000,
    'B1': 6_140_000,   # 15 months, 95.1% retention
    'B2': 5_240_000,
    'B3': 4_180_000,
    'C1': 9_860_000,   # 18 months, 88.1% retention
    'C2': 8_140_000,
    'C3': 7_220_000,
    'C4': 6_640_000,
    'C5': 7_540_000,
}


def get_all_splits(farm_ids: Optional[List[str]] = None) -> Dict[str, FarmSplit]:
    """
    Return canonical chronological splits for all (or specified) farms.

    Parameters
    ----------
    farm_ids : list of farm IDs to include (default: all 12)

    Returns
    -------
    {farm_id → FarmSplit}
    """
    if farm_ids is None:
        farm_ids = list(FARM_READING_COUNTS.keys())

    splits = {}
    for fid in farm_ids:
        n = FARM_READING_COUNTS.get(fid)
        if n is None:
            raise ValueError(f"Unknown farm_id: {fid}")
        splits[fid] = compute_split(n, fid)
    return splits


def validate_no_leakage(train_indices: np.ndarray,
                         test_indices:  np.ndarray) -> bool:
    """
    Verify that test indices are all strictly after training indices.
    Returns True if chronological ordering is maintained (no leakage).
    """
    if len(train_indices) == 0 or len(test_indices) == 0:
        return True
    return bool(train_indices.max() < test_indices.min())


def save_splits(splits: Dict[str, FarmSplit],
                output_path: str = 'splits.json'):
    """Save split definitions to JSON for reproducibility."""
    out = {}
    for fid, s in splits.items():
        out[fid] = {
            'farm_id':    s.farm_id,
            'n_total':    s.n_total,
            'train_end':  s.train_end,
            'val_end':    s.val_end,
            'test_end':   s.test_end,
            'n_train':    s.n_train,
            'n_val':      s.n_val,
            'n_test':     s.n_test,
            'train_frac': s.train_frac,
            'val_frac':   s.val_frac,
            'test_frac':  s.test_frac,
        }
    Path(output_path).write_text(json.dumps(out, indent=2))
    print(f"Splits saved to {output_path}")


def print_split_summary(splits: Dict[str, FarmSplit]):
    """Print a summary table of all splits."""
    print(f"{'Farm':>6} {'N_total':>10} {'N_train':>10} {'N_val':>8} "
          f"{'N_test':>8} {'Train%':>7} {'Val%':>6} {'Test%':>6}")
    print("-" * 70)
    for fid, s in splits.items():
        print(f"{fid:>6} {s.n_total:>10,} {s.n_train:>10,} {s.n_val:>8,} "
              f"{s.n_test:>8,} {s.train_frac*100:>6.1f}% "
              f"{s.val_frac*100:>5.1f}% {s.test_frac*100:>5.1f}%")


if __name__ == '__main__':
    splits = get_all_splits()
    print_split_summary(splits)
    save_splits(splits, 'canonical_splits.json')

    # Verify no leakage for each farm
    for fid, s in splits.items():
        train_idx = np.arange(s.train_end)
        test_idx  = np.arange(s.val_end, s.test_end)
        assert validate_no_leakage(train_idx, test_idx), \
            f"LEAKAGE DETECTED for farm {fid}!"
    print("\n✓ All splits verified: strictly chronological, no data leakage.")
