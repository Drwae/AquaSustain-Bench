"""
scripts/download_data.py
=========================
Download AquaSustain-Bench dataset from Zenodo.

Usage
-----
    python scripts/download_data.py --output_dir ./data/downloaded
    python scripts/download_data.py --output_dir ./data --farm A1 B1 C1
    python scripts/download_data.py --list_files
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

ZENODO_DOI    = "10.5281/zenodo.XXXXXXX"
ZENODO_BASE   = "https://zenodo.org/record/XXXXXXX/files"

# Complete file manifest with SHA-256 checksums
# (replace XXXXXXX and checksums with actual Zenodo record values)
FILES = {
    # Farm metadata
    "farm_metadata/farm_configs.json":             {"size_mb": 0.18,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/A1_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/A2_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/A3_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/A4_adj.npy":   {"size_mb": 0.03,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/B1_adj.npy":   {"size_mb": 0.02,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/B2_adj.npy":   {"size_mb": 0.02,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/B3_adj.npy":   {"size_mb": 0.02,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/C1_adj.npy":   {"size_mb": 0.05,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/C2_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/C3_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/C4_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},
    "farm_metadata/sensor_adjacency/C5_adj.npy":   {"size_mb": 0.04,  "sha256": "XXXXXXXX"},

    # Validated sensor time series (Parquet — efficient)
    "validated_sensors/A1_wq.parquet": {"size_mb": 142.3, "sha256": "XXXXXXXX"},
    "validated_sensors/A2_wq.parquet": {"size_mb": 129.8, "sha256": "XXXXXXXX"},
    "validated_sensors/A3_wq.parquet": {"size_mb": 111.5, "sha256": "XXXXXXXX"},
    "validated_sensors/A4_wq.parquet": {"size_mb":  97.4, "sha256": "XXXXXXXX"},
    "validated_sensors/B1_wq.parquet": {"size_mb": 100.3, "sha256": "XXXXXXXX"},
    "validated_sensors/B2_wq.parquet": {"size_mb":  85.6, "sha256": "XXXXXXXX"},
    "validated_sensors/B3_wq.parquet": {"size_mb":  68.3, "sha256": "XXXXXXXX"},
    "validated_sensors/C1_wq.parquet": {"size_mb": 161.1, "sha256": "XXXXXXXX"},
    "validated_sensors/C2_wq.parquet": {"size_mb": 133.0, "sha256": "XXXXXXXX"},
    "validated_sensors/C3_wq.parquet": {"size_mb": 118.0, "sha256": "XXXXXXXX"},
    "validated_sensors/C4_wq.parquet": {"size_mb": 108.5, "sha256": "XXXXXXXX"},
    "validated_sensors/C5_wq.parquet": {"size_mb": 123.2, "sha256": "XXXXXXXX"},

    # Disease event labels
    "disease_events/disease_events_master.csv":   {"size_mb":  0.08, "sha256": "XXXXXXXX"},
    "disease_events/binary_labels/A1_binary_labels.npy": {"size_mb": 5.4,  "sha256": "XXXXXXXX"},
    "disease_events/binary_labels/B1_binary_labels.npy": {"size_mb": 4.7,  "sha256": "XXXXXXXX"},
    "disease_events/binary_labels/C1_binary_labels.npy": {"size_mb": 7.6,  "sha256": "XXXXXXXX"},

    # Actuator command histories
    "actuator_history/A1_actuators.parquet": {"size_mb": 28.4, "sha256": "XXXXXXXX"},
    "actuator_history/B1_actuators.parquet": {"size_mb": 22.1, "sha256": "XXXXXXXX"},
    "actuator_history/C1_actuators.parquet": {"size_mb": 31.2, "sha256": "XXXXXXXX"},

    # Digital twin state vectors
    "digital_twin_states/A1_dt_states.parquet": {"size_mb": 68.2, "sha256": "XXXXXXXX"},
    "digital_twin_states/B1_dt_states.parquet": {"size_mb": 53.4, "sha256": "XXXXXXXX"},
    "digital_twin_states/C1_dt_states.parquet": {"size_mb": 77.8, "sha256": "XXXXXXXX"},

    # Canonical splits
    "canonical_splits.json": {"size_mb": 0.01, "sha256": "XXXXXXXX"},
}

ALL_FARMS = ['A1', 'A2', 'A3', 'A4', 'B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'C4', 'C5']
TOTAL_SIZE_GB = sum(v['size_mb'] for v in FILES.values()) / 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str,
                  verbose: bool = True) -> bool:
    """Download one file and verify its checksum."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if verbose:
            print(f"  [SKIP] Already exists: {dest.name}")
        return True

    if verbose:
        print(f"  [DOWN] {dest.name} ...", end=' ', flush=True)

    try:
        urllib.request.urlretrieve(url, dest)
        if verbose:
            print("✓")

        # Verify checksum (skip if placeholder)
        if expected_sha256 != "XXXXXXXX":
            actual = sha256_file(dest)
            if actual != expected_sha256:
                dest.unlink()
                print(f"\n  [ERROR] Checksum mismatch for {dest.name}")
                print(f"    Expected: {expected_sha256}")
                print(f"    Got:      {actual}")
                return False
        return True

    except Exception as e:
        if verbose:
            print(f"\n  [ERROR] Download failed: {e}")
        return False


def download_dataset(output_dir: Path,
                     farms: Optional[List[str]] = None,
                     include_raw: bool = False,
                     verbose: bool = True):
    """
    Download the AquaSustain-Bench dataset from Zenodo.

    Parameters
    ----------
    output_dir  : destination directory
    farms       : list of farm IDs to download (default: all 12)
    include_raw : also download raw (unvalidated) sensor files
    verbose     : print progress
    """
    if farms is None:
        farms = ALL_FARMS

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter files relevant to requested farms
    to_download = {}
    for rel_path, meta in FILES.items():
        farm_relevant = any(f'/{fid}_' in rel_path or f'/{fid}/' in rel_path
                            for fid in farms)
        is_shared = not any(f'/{fid}_' in rel_path or f'/{fid}/' in rel_path
                            for fid in ALL_FARMS)
        if farm_relevant or is_shared:
            if 'raw_sensors' in rel_path and not include_raw:
                continue
            to_download[rel_path] = meta

    total_mb = sum(m['size_mb'] for m in to_download.values())
    if verbose:
        print(f"\nAquaSustain-Bench Dataset Download")
        print(f"  Zenodo DOI: {ZENODO_DOI}")
        print(f"  Files to download: {len(to_download)}")
        print(f"  Total size: {total_mb:.1f} MB ({total_mb/1024:.2f} GB)")
        print(f"  Output: {output_dir}\n")

    success = 0
    failed  = []
    for rel_path, meta in to_download.items():
        url  = f"{ZENODO_BASE}/{rel_path.replace('/', '%2F')}"
        dest = output_dir / rel_path
        ok   = download_file(url, dest, meta['sha256'], verbose)
        if ok:
            success += 1
        else:
            failed.append(rel_path)

    if verbose:
        print(f"\n{'='*50}")
        print(f"Download complete: {success}/{len(to_download)} files")
        if failed:
            print(f"Failed downloads ({len(failed)}):")
            for f in failed:
                print(f"  • {f}")
        else:
            print("✓ All files downloaded successfully")
            print(f"\nLoad with:")
            print(f"  from aquasustain_bench import AquaSustainBench")
            print(f"  bench = AquaSustainBench(data_dir='{output_dir}')")


def list_files():
    """Print all available dataset files with sizes."""
    print(f"\nAquaSustain-Bench dataset files (Zenodo: {ZENODO_DOI})")
    print(f"Total size: {TOTAL_SIZE_GB:.2f} GB")
    print(f"{'File':<60} {'Size (MB)':>12}")
    print("-" * 75)
    for rel_path, meta in sorted(FILES.items()):
        print(f"{rel_path:<60} {meta['size_mb']:>10.1f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Download AquaSustain-Bench dataset from Zenodo')
    parser.add_argument('--output_dir', default='./data/downloaded',
                        help='Destination directory (default: ./data/downloaded)')
    parser.add_argument('--farm', nargs='+', default=None,
                        choices=ALL_FARMS,
                        help='Specific farm IDs to download (default: all 12)')
    parser.add_argument('--include_raw', action='store_true',
                        help='Also download raw (unvalidated) sensor files')
    parser.add_argument('--list_files', action='store_true',
                        help='List all available files and exit')
    args = parser.parse_args()

    if args.list_files:
        list_files()
    else:
        download_dataset(
            output_dir=Path(args.output_dir),
            farms=args.farm,
            include_raw=args.include_raw,
        )
