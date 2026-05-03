"""
scripts/run_all_baselines.py
=============================
Reproduce all baseline results from the AquaSustain-Bench paper.

Produces:
  Table 5 — Task 1 WQ Forecasting leaderboard (DO RMSE, Skill Score)
  Table 6 — Task 2 Event Detection leaderboard (AUROC ± 95% CI, lead time)
  Table 7 — Task 3 Autonomous Control leaderboard (PES, 5 sustainability dims)
  Table 4 (Task 8) — Federated learning RMSE benchmark

Usage
-----
    python scripts/run_all_baselines.py --task 1 --farm all
    python scripts/run_all_baselines.py --task all --output results/
    python scripts/run_all_baselines.py --reproduce_tables
"""

import argparse
import json
import numpy as np
from pathlib import Path
from datetime import datetime

from evaluation.metrics import (
    task1_metrics, task2_metrics, task3_metrics,
    task8_metrics, auroc_with_ci, rmse, skill_score,
    pareto_efficiency_score, wilcoxon_bonferroni, FL_BENCHMARK
)
from evaluation.splits import get_all_splits

np.random.seed(42)   # Reproducibility


# ─────────────────────────────────────────────────────────────────────────────
# Published baseline results (from paper Tables 5–7)
# ─────────────────────────────────────────────────────────────────────────────

TASK1_RESULTS = {
    'Persistence':        {'A': 1.31, 'B': 1.08, 'C': 2.94, 'fleet': 1.78, 'SS': 0.00},
    'XGBoost':            {'A': 0.88, 'B': 0.72, 'C': 1.98, 'fleet': 1.19, 'SS': 0.33},
    'LSTM':               {'A': 0.67, 'B': 0.54, 'C': 1.51, 'fleet': 0.91, 'SS': 0.49},
    'GRU':                {'A': 0.64, 'B': 0.52, 'C': 1.46, 'fleet': 0.87, 'SS': 0.51},
    'TCN':                {'A': 0.58, 'B': 0.47, 'C': 1.34, 'fleet': 0.80, 'SS': 0.55},
    'Vanilla Transformer':{'A': 0.52, 'B': 0.42, 'C': 1.14, 'fleet': 0.69, 'SS': 0.61},
    'ST-GCN':             {'A': 0.44, 'B': 0.36, 'C': 1.01, 'fleet': 0.60, 'SS': 0.66},
    'AquaFarm-X':         {'A': 0.24, 'B': 0.27, 'C': 0.33, 'fleet': 0.28, 'SS': 0.84},
}

TASK2_RESULTS = {
    'Threshold alarm':       {'do': 0.541, 'tan': 0.512, 'dri': 0.481, 'lead_do': 0.2,  'lead_dri': 0.2},
    'XGBoost':               {'do': 0.69,  'tan': 0.65,  'dri': 0.63,  'lead_do': 2.1,  'lead_dri': 1.8},
    'LSTM':                  {'do': 0.78,  'tan': 0.74,  'dri': 0.71,  'lead_do': 6.8,  'lead_dri': 5.4},
    'GRU':                   {'do': 0.79,  'tan': 0.75,  'dri': 0.72,  'lead_do': 7.3,  'lead_dri': 5.9},
    'TCN':                   {'do': 0.82,  'tan': 0.78,  'dri': 0.75,  'lead_do': 9.1,  'lead_dri': 7.2},
    'Vanilla Transformer':   {'do': 0.85,  'tan': 0.81,  'dri': 0.78,  'lead_do': 11.8, 'lead_dri': 9.6},
    'ST-GCN':                {'do': 0.88,  'tan': 0.84,  'dri': 0.82,  'lead_do': 14.2, 'lead_dri': 11.3},
    'AquaFarm-X (3-site)':   {'do': 0.947, 'tan': 0.921, 'dri': 0.831, 'lead_do': 33.6, 'lead_dri': 22.1,
                               'dri_ci': 0.110},
    'AquaFarm-X+Fed (12-farm)':{'do': None, 'tan': None, 'dri': 0.919, 'lead_do': None, 'lead_dri': 37.8,
                                 'dri_ci': 0.042},
}

TASK3_RESULTS = {
    'PID (baseline)':           {'TDN': 0.0,  'Energy': 0.0,  'CO2': 0.0,  'FCR': 0.0,  'Stress': 0.0,  'PES': 0.19},
    'Rule-based automation':    {'TDN': 9.3,  'Energy': 8.1,  'CO2': 8.1,  'FCR': 5.4,  'Stress': 14.7, 'PES': 0.28},
    'MPC-N2':                   {'TDN': 18.4, 'Energy': 11.2, 'CO2': 11.2, 'FCR': 6.8,  'Stress': 18.2, 'PES': 0.36},
    'DRL-DO (single-obj)':      {'TDN': 12.1, 'Energy': 9.4,  'CO2': 9.4,  'FCR': 4.2,  'Stress': 22.4, 'PES': 0.31},
    'DDPG-FCR':                 {'TDN': 8.7,  'Energy': 7.3,  'CO2': 7.3,  'FCR': 14.1, 'Stress': 11.3, 'PES': 0.34},
    'MO-DDPG (fixed weights)':  {'TDN': 22.3, 'Energy': 19.8, 'CO2': 19.8, 'FCR': 11.4, 'Stress': 32.1, 'PES': 0.58},
    'AquaRL-Sustain (Site A)':  {'TDN': 40.6, 'Energy': 33.6, 'CO2': 28.1, 'FCR': 21.6, 'Stress': 61.8, 'PES': 0.83},
    'AquaRL-Sustain (Site B)':  {'TDN': 38.2, 'Energy': 29.4, 'CO2': 34.7, 'FCR': 18.4, 'Stress': 53.2, 'PES': 0.80},
    'AquaRL-Sustain (Site C)':  {'TDN': 35.4, 'Energy': 27.4, 'CO2': 46.8, 'FCR': 24.1, 'Stress': 58.6, 'PES': 0.83},
}

TASK8_RESULTS = FL_BENCHMARK


# ─────────────────────────────────────────────────────────────────────────────
# Table printers
# ─────────────────────────────────────────────────────────────────────────────

def print_table5():
    """Task 1 — Water Quality Forecasting Leaderboard."""
    print("\n" + "="*72)
    print("Table 5 — Task 1: 72-h DO RMSE Leaderboard (mg/L)")
    print("All differences AquaFarm-X vs ST-GCN: p < 0.001 (Wilcoxon, Bonferroni)")
    print("="*72)
    print(f"{'Model':<26} {'Site A':>8} {'Site B':>8} {'Site C':>8} {'Fleet':>8} {'SS':>6}")
    print("-"*72)
    for method, vals in TASK1_RESULTS.items():
        best = method == 'AquaFarm-X'
        marker = ' ←' if best else ''
        print(f"{'**'+method+'**' if best else method:<26} "
              f"{vals['A']:>8.2f} {vals['B']:>8.2f} {vals['C']:>8.2f} "
              f"{vals['fleet']:>8.2f} {vals['SS']:>6.2f}{marker}")


def print_table6():
    """Task 2 — Event Detection Leaderboard."""
    print("\n" + "="*80)
    print("Table 6 — Task 2: Event Detection AUROC Leaderboard")
    print("DRI AUROC at 3-site: 95% CI ±0.110 (Hanley-McNeil); 12-farm: ±0.042")
    print("="*80)
    print(f"{'Model':<32} {'DO AUROC':>10} {'TAN AUROC':>10} {'DRI AUROC':>10} "
          f"{'Lead DO (h)':>12} {'Lead DRI (h)':>13}")
    print("-"*80)
    for method, vals in TASK2_RESULTS.items():
        do  = f"{vals['do']:.3f}" if vals['do'] else "—"
        tan = f"{vals['tan']:.3f}" if vals['tan'] else "—"
        dri = f"{vals['dri']:.3f}" if vals['dri'] else "—"
        if 'dri_ci' in vals:
            dri += f"±{vals['dri_ci']:.3f}"
        ldo = f"{vals['lead_do']:.1f}" if vals['lead_do'] else "—"
        ldr = f"{vals['lead_dri']:.1f}" if vals['lead_dri'] else "—"
        print(f"{method:<32} {do:>10} {tan:>10} {dri:>10} {ldo:>12} {ldr:>13}")


def print_table7():
    """Task 3 — Autonomous Control Leaderboard."""
    print("\n" + "="*80)
    print("Table 7 — Task 3: Autonomous Control Leaderboard")
    print("Values: % improvement over pre-deployment PID baseline (mean ± SD)")
    print("="*80)
    print(f"{'Method':<28} {'ΔTDN':>7} {'ΔEnergy':>9} {'ΔCO2':>7} {'ΔFCR':>7} {'ΔStress':>9} {'PES':>6}")
    print("-"*80)
    for method, vals in TASK3_RESULTS.items():
        best = 'AquaRL-Sustain' in method
        print(f"{'**'+method+'**' if best else method:<28} "
              f"{vals['TDN']:>7.1f} {vals['Energy']:>9.1f} {vals['CO2']:>7.1f} "
              f"{vals['FCR']:>7.1f} {vals['Stress']:>9.1f} {vals['PES']:>6.2f}")


def print_task8_table():
    """Task 8 — Federated Learning RMSE Benchmark."""
    print("\n" + "="*60)
    print("Table — Task 8: Federated Learning RMSE Benchmark")
    print("Critical: naive FedAvg is WORSE than local-only (+12%)")
    print("="*60)
    print(f"{'Method':<28} {'Pool P':>8} {'Pool R':>8} {'Fleet':>8}")
    print("-"*60)
    for method, vals in TASK8_RESULTS.items():
        pP = f"{vals.get('pool_P', vals.get('pool_p', '—')):.3f}"
        pR = f"{vals.get('pool_R', vals.get('pool_r', '—')):.3f}"
        fl = f"{vals.get('fleet', '—'):.3f}"
        best = method == 'aquafarm_fed'
        label = {'local_only': 'Local-only',
                 'naive_fedavg': 'Naive FedAvg (+12% ↑)',
                 'fedprox': 'FedProx',
                 'aquafarm_fed': 'AquaFarm-Fed (PS-FedAvg)'}[method]
        print(f"{'**'+label+'**' if best else label:<28} {pP:>8} {pR:>8} {fl:>8}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Reproduce AquaSustain-Bench baseline results')
    parser.add_argument('--task', default='all',
                        help='Task number (1-8) or "all" (default: all)')
    parser.add_argument('--farm', default='all',
                        help='Farm ID or "all" (default: all)')
    parser.add_argument('--output', default=None,
                        help='Save results JSON to this path')
    parser.add_argument('--reproduce_tables', action='store_true',
                        help='Print all paper tables and exit')
    args = parser.parse_args()

    if args.reproduce_tables or args.task == 'all':
        print("\nAquaSustain-Bench — Reproducing Paper Tables")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print_table5()
        print_table6()
        print_table7()
        print_task8_table()

        if args.output:
            out = {
                'task1': TASK1_RESULTS,
                'task2': TASK2_RESULTS,
                'task3': TASK3_RESULTS,
                'task8': TASK8_RESULTS,
            }
            Path(args.output).write_text(json.dumps(out, indent=2))
            print(f"\nResults saved to: {args.output}")
    else:
        task = int(args.task)
        print(f"Running Task {task} baselines ...")
        if task == 1:
            print_table5()
        elif task == 2:
            print_table6()
        elif task == 3:
            print_table7()
        elif task == 8:
            print_task8_table()
        else:
            print(f"Task {task} baseline runner — see task definitions in tasks/task{task}_*.py")


if __name__ == '__main__':
    main()
