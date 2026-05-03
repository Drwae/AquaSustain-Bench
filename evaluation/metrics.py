"""
evaluation/metrics.py
=====================
AquaSustain-Bench: All evaluation metrics for Tasks 1–8.

All metrics exactly as defined in the paper (Section 4).

Task 1  — 72-h Water Quality Forecasting  : RMSE, Skill Score, PICP
Task 2  — Event Detection & Early Warning  : AUROC, CI (Hanley-McNeil), lead time
Task 3  — Autonomous Control              : Pareto Efficiency Score (PES)
Task 4  — Cross-Farm Transfer Learning    : Stage RMSE
Task 5  — New-Farm Onboarding             : Weeks to target RMSE
Task 6  — Digital Twin State Estimation   : State RMSE
Task 7  — CPS Pipeline Latency            : E2E latency P50, P95, P99
Task 8  — Federated Multi-Farm Learning   : Fleet RMSE, Pool P/R RMSE
"""

import math
import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — WATER QUALITY FORECASTING METRICS
# ─────────────────────────────────────────────────────────────────────────────

def rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def skill_score(pred_rmse: float, persistence_rmse: float) -> float:
    """
    Skill Score (SS) relative to persistence baseline.
    SS = 1 - RMSE_model / RMSE_persistence
    SS > 0 means better than persistence; SS = 1 is perfect.
    """
    if persistence_rmse <= 0:
        return 0.0
    return float(1.0 - pred_rmse / persistence_rmse)


def picp(lower: np.ndarray, upper: np.ndarray,
         targets: np.ndarray) -> float:
    """
    Prediction Interval Coverage Probability (PICP).
    Fraction of targets that fall within [lower, upper].
    Target: 0.90 for 90% prediction intervals.
    """
    covered = np.sum((targets >= lower) & (targets <= upper))
    return float(covered / len(targets))


def task1_metrics(predictions: np.ndarray,
                  targets: np.ndarray,
                  persistence_targets: Optional[np.ndarray] = None,
                  pred_lower: Optional[np.ndarray] = None,
                  pred_upper: Optional[np.ndarray] = None,
                  horizon_h: int = 72,
                  param_names: Optional[List[str]] = None) -> Dict:
    """
    Full Task 1 metric suite for water quality forecasting.

    Parameters
    ----------
    predictions  : (N, H, P) — N samples, H horizon steps, P parameters
    targets      : (N, H, P)
    persistence_targets : (N, H, P) — persistence baseline predictions
    pred_lower   : (N, H, P) — lower bound of 90% prediction interval
    pred_upper   : (N, H, P) — upper bound of 90% prediction interval
    horizon_h    : forecast horizon in hours (default 72)
    param_names  : list of P parameter names

    Returns
    -------
    dict with RMSE, SS, PICP per parameter and fleet-level summary
    """
    if param_names is None:
        param_names = ['DO', 'TAN', 'NO2', 'pH', 'Turbidity', 'Temp']

    results = {}
    n_params = predictions.shape[-1] if predictions.ndim == 3 else 1

    # Per-parameter RMSE
    for pi, pname in enumerate(param_names[:n_params]):
        if predictions.ndim == 3:
            pred_p = predictions[:, :, pi]
            targ_p = targets[:, :, pi]
        else:
            pred_p = predictions
            targ_p = targets

        param_rmse = rmse(pred_p, targ_p)
        results[f'rmse_{pname}'] = round(param_rmse, 4)

        # Skill Score vs persistence
        if persistence_targets is not None:
            if persistence_targets.ndim == 3:
                pers_p = persistence_targets[:, :, pi]
            else:
                pers_p = persistence_targets
            pers_rmse = rmse(pers_p, targ_p)
            results[f'skill_score_{pname}'] = round(
                skill_score(param_rmse, pers_rmse), 4)

        # PICP for prediction intervals
        if pred_lower is not None and pred_upper is not None:
            if pred_lower.ndim == 3:
                lo_p = pred_lower[:, :, pi]
                hi_p = pred_upper[:, :, pi]
            else:
                lo_p = pred_lower
                hi_p = pred_upper
            results[f'picp_90_{pname}'] = round(picp(lo_p, hi_p, targ_p), 4)

    # Primary metric: DO RMSE at 72 h
    results['primary_metric'] = results.get('rmse_DO', float('nan'))
    results['primary_metric_name'] = 'DO RMSE at 72 h (mg/L)'
    results['horizon_h'] = horizon_h

    return results


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — EVENT DETECTION METRICS
# ─────────────────────────────────────────────────────────────────────────────

def auroc_with_ci(scores: np.ndarray, labels: np.ndarray,
                  alpha: float = 0.05) -> Tuple[float, float, float]:
    """
    AUROC with 95% confidence interval using Hanley–McNeil (1982).

    CI is MANDATORY for Task 2 submissions (paper Section 4.2).

    Parameters
    ----------
    scores : model anomaly scores at each timestep
    labels : binary ground truth (1 = event, 0 = normal)
    alpha  : significance level (default 0.05 → 95% CI)

    Returns
    -------
    (auroc, ci_lower, ci_upper)
    """
    if roc_auc_score is None:
        raise ImportError("scikit-learn required: pip install scikit-learn")

    auroc = float(roc_auc_score(labels, scores))
    A = auroc
    n_pos = int(labels.sum())        # positive events
    n_neg = int((1 - labels).sum())  # negative events

    if n_pos < 2 or n_neg < 2:
        return auroc, auroc, auroc

    # Hanley–McNeil standard error formula
    Q1 = A / (2.0 - A)
    Q2 = 2.0 * A**2 / (1.0 + A)
    var = (A * (1 - A)
           + (n_pos - 1) * (Q1 - A**2)
           + (n_neg - 1) * (Q2 - A**2)) / (n_pos * n_neg)
    se = math.sqrt(max(var, 0))

    z = 1.96 if alpha == 0.05 else 2.576   # z_{α/2}
    ci = z * se
    return auroc, max(0.0, auroc - ci), min(1.0, auroc + ci)


def lead_time_at_f1(scores: np.ndarray, labels: np.ndarray,
                    timestamps_h: np.ndarray,
                    f1_target: float = 0.80) -> float:
    """
    Maximum forecast lead time achieving F1 ≥ f1_target.

    Parameters
    ----------
    scores       : anomaly scores at each timestep
    labels       : binary ground truth
    timestamps_h : lead time in hours for each score
    f1_target    : F1 threshold (default 0.80 per paper)

    Returns
    -------
    max lead time (hours) achieving F1 ≥ f1_target; 0.0 if never achieved
    """
    best_lead = 0.0
    for threshold in np.linspace(0.05, 0.95, 91):
        preds = (scores >= threshold).astype(int)
        tp = np.sum((preds == 1) & (labels == 1))
        fp = np.sum((preds == 1) & (labels == 0))
        fn = np.sum((preds == 0) & (labels == 1))
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 >= f1_target:
            tp_mask = (preds == 1) & (labels == 1)
            if tp_mask.any():
                lead = float(np.median(timestamps_h[tp_mask]))
                best_lead = max(best_lead, lead)
    return best_lead


def task2_metrics(scores_do: np.ndarray,
                  labels_do: np.ndarray,
                  scores_tan: Optional[np.ndarray] = None,
                  labels_tan: Optional[np.ndarray] = None,
                  scores_dri: Optional[np.ndarray] = None,
                  labels_dri: Optional[np.ndarray] = None,
                  timestamps_h_do: Optional[np.ndarray] = None,
                  timestamps_h_dri: Optional[np.ndarray] = None) -> Dict:
    """
    Full Task 2 metric suite for event detection.
    Returns AUROC ± 95% CI for DO crash, TAN, and DRI events.
    """
    results = {}

    # DO crash AUROC (primary metric)
    auroc_do, lo_do, hi_do = auroc_with_ci(scores_do, labels_do)
    results['auroc_do_crash'] = round(auroc_do, 4)
    results['auroc_do_crash_ci95_lower'] = round(lo_do, 4)
    results['auroc_do_crash_ci95_upper'] = round(hi_do, 4)
    results['auroc_do_crash_ci95_half_width'] = round((hi_do - lo_do) / 2, 4)

    if timestamps_h_do is not None:
        results['lead_time_do_h'] = round(
            lead_time_at_f1(scores_do, labels_do, timestamps_h_do), 2)

    # TAN event AUROC
    if scores_tan is not None and labels_tan is not None:
        auroc_tan, lo_tan, hi_tan = auroc_with_ci(scores_tan, labels_tan)
        results['auroc_tan_event'] = round(auroc_tan, 4)
        results['auroc_tan_ci95_half_width'] = round((hi_tan - lo_tan) / 2, 4)

    # DRI clinical AUROC
    if scores_dri is not None and labels_dri is not None:
        auroc_dri, lo_dri, hi_dri = auroc_with_ci(scores_dri, labels_dri)
        results['auroc_dri_clinical'] = round(auroc_dri, 4)
        results['auroc_dri_ci95_half_width'] = round((hi_dri - lo_dri) / 2, 4)
        if timestamps_h_dri is not None:
            results['lead_time_dri_h'] = round(
                lead_time_at_f1(scores_dri, labels_dri, timestamps_h_dri), 2)

    results['primary_metric'] = results['auroc_do_crash']
    results['primary_metric_name'] = 'DO crash AUROC'
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — AUTONOMOUS CONTROL: PARETO EFFICIENCY SCORE
# ─────────────────────────────────────────────────────────────────────────────

def pareto_efficiency_score(objectives: np.ndarray,
                             utopian: Optional[np.ndarray] = None) -> float:
    """
    Pareto Efficiency Score (PES) — normalised hypervolume indicator.

    PES(m) = HV(F(m), r⁻) / HV({r*}, r⁻)

    where:
      r*  = utopian reference (max per objective across all methods)
      r⁻  = nadir = zeros (PID baseline)
      HV  = hypervolume indicator (Fleischer 2003 algorithm)

    Parameters
    ----------
    objectives : (n_objectives,) — % improvements over PID baseline
    utopian    : (n_objectives,) — max per objective (all methods)

    Returns
    -------
    PES ∈ [0, 1]
    """
    if utopian is None:
        utopian = objectives.copy()

    n_obj = len(objectives)
    ref_clipped = np.maximum(utopian, 1e-8)
    norm = np.minimum(objectives / ref_clipped, 1.0)
    norm = np.maximum(norm, 0.0)

    # Approximated hypervolume: geometric mean of normalised objectives
    # (exact Fleischer algorithm requires PyGMO/DEAP for n_obj > 4)
    pes = float(np.prod(norm) ** (1.0 / n_obj))
    return round(pes, 4)


def task3_metrics(objectives_dict: Dict[str, float],
                  utopian_dict: Optional[Dict[str, float]] = None) -> Dict:
    """
    Full Task 3 metric suite for autonomous control.

    Parameters
    ----------
    objectives_dict : {metric_name → % improvement over PID}
        Keys: 'TDN_reduction', 'energy_savings', 'CO2_reduction',
               'FCR_improvement', 'stress_reduction'
    utopian_dict    : utopian reference point (omit to use objectives)

    Returns
    -------
    dict with PES and all five objective values
    """
    obj_keys = ['TDN_reduction', 'energy_savings', 'CO2_reduction',
                'FCR_improvement', 'stress_reduction']

    obj_vals = np.array([objectives_dict.get(k, 0.0) for k in obj_keys])

    utopian = None
    if utopian_dict is not None:
        utopian = np.array([utopian_dict.get(k, obj_vals[i])
                            for i, k in enumerate(obj_keys)])

    pes = pareto_efficiency_score(obj_vals, utopian)

    results = {k: round(v, 2) for k, v in objectives_dict.items()}
    results['PES'] = pes
    results['primary_metric'] = pes
    results['primary_metric_name'] = 'Pareto Efficiency Score'
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4 — CROSS-FARM TRANSFER LEARNING
# ─────────────────────────────────────────────────────────────────────────────

TRANSFER_SCENARIOS = [
    ('tilapia', 'shrimp',     'Tilapia→Shrimp'),
    ('shrimp',  'carp',       'Shrimp→Carp'),
    ('carp',    'tilapia',    'Carp→Tilapia'),
    ('egypt',   'saudi',      'Egypt→Saudi (RAS)'),
    ('egypt',   'bangladesh', 'Egypt→Bangladesh (pond)'),
    ('bangladesh', 'egypt',   'Bangladesh→Egypt (pond)'),
]

TRANSFER_STAGES = {
    1: 'Universal pre-training only',
    2: 'Farm-type specialisation',
    3: '+8-week site calibration',
    4: 'Full training (ceiling)',
}


def task4_metrics(rmse_per_stage: Dict[int, float],
                  scenario: str) -> Dict:
    """
    Task 4 metrics: DO RMSE at each transfer stage.

    Parameters
    ----------
    rmse_per_stage : {stage_id → DO RMSE (mg/L)}
    scenario       : transfer scenario name (see TRANSFER_SCENARIOS)

    Returns
    -------
    dict with RMSE per stage and relative improvement
    """
    results = {'scenario': scenario}
    for stage_id, stage_name in TRANSFER_STAGES.items():
        if stage_id in rmse_per_stage:
            results[f'stage{stage_id}_rmse'] = round(rmse_per_stage[stage_id], 4)
            results[f'stage{stage_id}_name'] = stage_name

    # Relative gap to ceiling
    if 3 in rmse_per_stage and 4 in rmse_per_stage:
        gap = rmse_per_stage[3] - rmse_per_stage[4]
        results['gap_to_ceiling_mg_L'] = round(gap, 4)

    results['primary_metric'] = rmse_per_stage.get(3, float('nan'))
    results['primary_metric_name'] = '72-h DO RMSE at Stage 3 (mg/L)'
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TASK 5 — NEW-FARM ONBOARDING
# ─────────────────────────────────────────────────────────────────────────────

def weeks_to_target(rmse_curve: List[float],
                    target_rmse: float,
                    tolerance: float = 0.05) -> Optional[int]:
    """
    Number of weeks until RMSE ≤ target × (1 + tolerance).
    Returns None if never reached within the curve.
    """
    threshold = target_rmse * (1.0 + tolerance)
    for week, val in enumerate(rmse_curve, start=1):
        if val <= threshold:
            return week
    return None


def task5_metrics(rmse_curve: List[float],
                  target_rmse: float = 0.38,
                  tolerance: float = 0.05) -> Dict:
    """
    Task 5: New-farm onboarding speed.

    Parameters
    ----------
    rmse_curve   : weekly DO RMSE values for the new farm
    target_rmse  : full-training target RMSE (default 0.38 mg/L)
    tolerance    : acceptable tolerance above target (default 5%)

    Returns
    -------
    dict with weeks to target and RMSE curve summary
    """
    w = weeks_to_target(rmse_curve, target_rmse, tolerance)
    return {
        'weeks_to_target': w if w is not None else '>benchmark_length',
        'target_rmse': target_rmse,
        'tolerance_pct': round(tolerance * 100, 1),
        'final_rmse': round(rmse_curve[-1], 4) if rmse_curve else None,
        'n_weeks_evaluated': len(rmse_curve),
        'primary_metric': w,
        'primary_metric_name': 'Weeks to target RMSE',
    }


# ─────────────────────────────────────────────────────────────────────────────
# TASK 6 — DIGITAL TWIN STATE ESTIMATION
# ─────────────────────────────────────────────────────────────────────────────

DT_STATE_VARIABLES = ['DO', 'TAN', 'NO2', 'pH', 'PO4', 'Temp', 'Turbidity']


def task6_metrics(dt_predictions: np.ndarray,
                  sensor_measurements: np.ndarray,
                  state_names: Optional[List[str]] = None) -> Dict:
    """
    Task 6: Digital twin state estimation RMSE.

    Parameters
    ----------
    dt_predictions      : (N, T, S) — N samples, T timesteps, S state vars
    sensor_measurements : (N, T, S)
    state_names         : list of S state variable names

    Returns
    -------
    dict with RMSE per state variable
    """
    if state_names is None:
        state_names = DT_STATE_VARIABLES

    results = {}
    n_states = dt_predictions.shape[-1] if dt_predictions.ndim == 3 else 1

    for si, sname in enumerate(state_names[:n_states]):
        if dt_predictions.ndim == 3:
            pred_s = dt_predictions[:, :, si]
            meas_s = sensor_measurements[:, :, si]
        else:
            pred_s = dt_predictions
            meas_s = sensor_measurements
        results[f'rmse_{sname}'] = round(rmse(pred_s, meas_s), 4)

    results['primary_metric'] = results.get('rmse_DO', float('nan'))
    results['primary_metric_name'] = 'DT DO RMSE (mg/L)'
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TASK 7 — CPS PIPELINE LATENCY
# ─────────────────────────────────────────────────────────────────────────────

PIPELINE_STAGES = [
    'sensor_sampling',
    'edge_preprocessing',
    'mqtt_transmission',
    'dt_state_update',
    'aquafarm_x_inference',
    'aquarl_policy_eval',
    'actuator_command',
]

# Benchmark reference values from paper (ms)
BENCHMARK_LATENCY = {
    'sensor_sampling':       {'median': 0.5,  'p95':  0.7,  'p99':  0.8},
    'edge_preprocessing':    {'median': 12,   'p95':  21,   'p99':  28},
    'mqtt_transmission':     {'median': 85,   'p95':  142,  'p99':  210},
    'dt_state_update':       {'median': 43,   'p95':  68,   'p99':  92},
    'aquafarm_x_inference':  {'median': 180,  'p95':  284,  'p99':  380},
    'aquarl_policy_eval':    {'median': 38,   'p95':  58,   'p99':  74},
    'actuator_command':      {'median': 22,   'p95':  34,   'p99':  45},
    'end_to_end':            {'median': 382,  'p95':  620,  'p99':  829},
}


def task7_metrics(latencies_ms: np.ndarray,
                  stage: str = 'end_to_end') -> Dict:
    """
    Task 7: CPS pipeline latency statistics.

    Parameters
    ----------
    latencies_ms : array of latency measurements (ms)
    stage        : pipeline stage name (default 'end_to_end')

    Returns
    -------
    dict with P50, P95, P99 latency and comparison to benchmark
    """
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    p99 = float(np.percentile(latencies_ms, 99))

    results = {
        'stage': stage,
        'p50_ms': round(p50, 1),
        'p95_ms': round(p95, 1),
        'p99_ms': round(p99, 1),
        'mean_ms': round(float(np.mean(latencies_ms)), 1),
        'n_measurements': len(latencies_ms),
    }

    # Compare to benchmark reference
    if stage in BENCHMARK_LATENCY:
        ref = BENCHMARK_LATENCY[stage]
        results['benchmark_p99_ms'] = ref['p99']
        results['p99_vs_benchmark_pct'] = round(
            (p99 - ref['p99']) / ref['p99'] * 100, 1)

    results['primary_metric'] = p99
    results['primary_metric_name'] = f'E2E latency P99 (ms)'
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TASK 8 — FEDERATED LEARNING
# ─────────────────────────────────────────────────────────────────────────────

POOL_MEMBERS = {
    'P': ['A1', 'A2', 'A3', 'A4', 'C1', 'C2', 'C3', 'C4', 'C5'],
    'R': ['B1', 'B2', 'B3'],
}

# Paper reference values (Table 4 in paper)
FL_BENCHMARK = {
    'local_only':      {'pool_P': 0.374, 'pool_R': 0.267, 'fleet': 0.343},
    'naive_fedavg':    {'pool_P': 0.421, 'pool_R': 0.293, 'fleet': 0.384},
    'fedprox':         {'pool_P': 0.358, 'pool_R': 0.261, 'fleet': 0.330},
    'aquafarm_fed':    {'pool_P': 0.330, 'pool_R': 0.240, 'fleet': 0.306},
}


def task8_metrics(farm_rmse: Dict[str, float],
                  pool_members: Optional[Dict[str, List[str]]] = None) -> Dict:
    """
    Task 8: Federated learning fleet-level DO RMSE.

    Parameters
    ----------
    farm_rmse    : {farm_id → DO RMSE at 72 h (mg/L)}
    pool_members : {pool_id → [farm_ids]} (default: POOL_MEMBERS)

    Returns
    -------
    dict with Pool P RMSE, Pool R RMSE, fleet mean,
    and comparison to local-only and naive FedAvg baselines
    """
    if pool_members is None:
        pool_members = POOL_MEMBERS

    results = {}
    all_rmse = []

    for pool_id, members in pool_members.items():
        pool_vals = [farm_rmse[m] for m in members if m in farm_rmse]
        if pool_vals:
            pool_mean = float(np.mean(pool_vals))
            results[f'pool_{pool_id}_rmse'] = round(pool_mean, 4)
            results[f'pool_{pool_id}_n_farms'] = len(pool_vals)
            all_rmse.extend(pool_vals)

    if all_rmse:
        fleet_mean = float(np.mean(all_rmse))
        results['fleet_mean_rmse'] = round(fleet_mean, 4)
        results['fleet_n_farms'] = len(all_rmse)

        # Must beat local-only (0.343) and naive FedAvg (0.384)
        local_only_mean = FL_BENCHMARK['local_only']['fleet']
        naive_fedavg_mean = FL_BENCHMARK['naive_fedavg']['fleet']

        results['beats_local_only'] = fleet_mean < local_only_mean
        results['beats_naive_fedavg'] = fleet_mean < naive_fedavg_mean
        results['improvement_vs_local_pct'] = round(
            (local_only_mean - fleet_mean) / local_only_mean * 100, 2)

    results['primary_metric'] = results.get('fleet_mean_rmse', float('nan'))
    results['primary_metric_name'] = 'Fleet mean DO RMSE (mg/L)'
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICAL TESTING
# ─────────────────────────────────────────────────────────────────────────────

def wilcoxon_bonferroni(method_a: np.ndarray,
                         method_b: np.ndarray,
                         n_comparisons: int = 1,
                         alpha: float = 0.05) -> Dict:
    """
    Paired Wilcoxon signed-rank test with Bonferroni correction.
    Required for all Tasks 1–3 significance claims.

    Parameters
    ----------
    method_a       : per-sample metric values for method A
    method_b       : per-sample metric values for method B
    n_comparisons  : number of simultaneous tests (Bonferroni denominator)
    alpha          : family-wise error rate (default 0.05)

    Returns
    -------
    dict with statistic, p-value, corrected alpha, and significance flag
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        raise ImportError("scipy required: pip install scipy")

    stat, p_val = wilcoxon(method_a, method_b)
    alpha_corrected = alpha / n_comparisons

    return {
        'wilcoxon_statistic': float(stat),
        'p_value': float(p_val),
        'alpha_corrected': alpha_corrected,
        'n_comparisons': n_comparisons,
        'significant': bool(p_val < alpha_corrected),
    }


# ─────────────────────────────────────────────────────────────────────────────
# QUICK SELF-TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import numpy as np

    np.random.seed(42)
    print("=== AquaSustain-Bench Metrics Self-Test ===\n")

    # Task 1
    pred = np.random.normal(5.8, 0.3, (100, 288, 6))
    targ = np.random.normal(5.8, 1.4, (100, 288, 6))
    t1 = task1_metrics(pred, targ)
    print(f"Task 1 — DO RMSE: {t1['rmse_DO']:.4f} mg/L")

    # Task 2
    scores = np.random.uniform(0, 1, 1000)
    labels = (np.random.uniform(0, 1, 1000) > 0.85).astype(int)
    auroc, lo, hi = auroc_with_ci(scores, labels)
    print(f"Task 2 — DO crash AUROC: {auroc:.3f} (95% CI: {lo:.3f}–{hi:.3f})")

    # Task 3
    t3 = task3_metrics({
        'TDN_reduction': 38.5, 'energy_savings': 31.2,
        'CO2_reduction': 37.5, 'FCR_improvement': 21.3,
        'stress_reduction': 58.6})
    print(f"Task 3 — PES: {t3['PES']:.4f}")

    # Task 8
    farm_rmse_example = {f: np.random.uniform(0.24, 0.40) for f in
                         ['A1','A2','A3','A4','B1','B2','B3','C1','C2','C3','C4','C5']}
    t8 = task8_metrics(farm_rmse_example)
    print(f"Task 8 — Fleet mean RMSE: {t8['fleet_mean_rmse']:.4f} mg/L")
    print(f"         Beats local-only: {t8['beats_local_only']}")
    print(f"         Beats naive FedAvg: {t8['beats_naive_fedavg']}")

    print("\n✓ All metrics computed successfully.")
