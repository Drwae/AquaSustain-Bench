"""
evaluation/leaderboard/submit.py
=================================
AquaSustain-Bench: Submission validator and formatter.

Validates a submission file before upload to the leaderboard server.
The server enforces ALL rules below — invalid submissions are rejected.

Submission rules
----------------
1. File format: JSON (all tasks) or CSV (Tasks 1, 6)
2. Chronological split: test data only — no training data permitted
3. Task 2: AUROC CI must be reported (not optional)
4. Task 8: Method must beat BOTH local-only (0.343) AND naive FedAvg (0.384)
5. Model card: must be included in every submission
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any


# ── Required model card fields ────────────────────────────────────────────────
REQUIRED_MODEL_CARD_FIELDS = [
    'model_name',
    'architecture_description',
    'training_data_used',           # must not include test partition
    'n_parameters',
    'training_compute_gpu_hours',
    'inference_time_ms_per_step',
    'key_hyperparameters',
    'contact_email',
    'submission_date',
]

# ── Task-specific submission schemas ─────────────────────────────────────────
TASK_SCHEMAS = {
    1: {
        'description': 'Water Quality Forecasting',
        'required_keys': ['farm_id', 'predictions', 'model_card'],
        'predictions_shape': '(N_test_samples, 288_horizon_steps, 6_params)',
        'param_order': ['DO', 'TAN', 'NO2', 'pH', 'Turbidity', 'Temp'],
    },
    2: {
        'description': 'Event Detection & Early Warning',
        'required_keys': ['farm_id', 'anomaly_scores', 'auroc_ci', 'model_card'],
        'auroc_ci_required': True,   # MANDATORY per paper Section 4.2
        'predictions_shape': '(N_test_samples,) — scalar anomaly score per step',
    },
    3: {
        'description': 'Autonomous Sustainability Control',
        'required_keys': ['site_id', 'objectives', 'model_card'],
        'objectives': ['TDN_reduction_pct', 'energy_savings_pct',
                       'CO2_reduction_pct', 'FCR_improvement_pct',
                       'stress_reduction_pct'],
        'scope': ['A1', 'B1', 'C1'],
    },
    4: {
        'description': 'Cross-Farm Transfer Learning',
        'required_keys': ['scenario', 'stage', 'do_rmse_72h', 'model_card'],
        'valid_stages': [1, 2, 3],
        'valid_scenarios': 6,
    },
    5: {
        'description': 'New-Farm Onboarding Speed',
        'required_keys': ['rmse_curve_weekly', 'target_rmse', 'model_card'],
        'target_rmse': 0.38,
    },
    6: {
        'description': 'Digital Twin State Estimation',
        'required_keys': ['farm_id', 'state_predictions', 'model_card'],
        'state_variables': ['DO', 'TAN', 'NO2', 'pH', 'PO4', 'Temp', 'Turbidity'],
        'predictions_shape': '(N_test_samples, T_steps, 7_state_vars)',
    },
    7: {
        'description': 'CPS Pipeline Latency',
        'required_keys': ['latencies_ms', 'stage', 'model_card'],
        'valid_stages': ['sensor_sampling','edge_preprocessing',
                         'mqtt_transmission','dt_state_update',
                         'aquafarm_x_inference','aquarl_policy_eval',
                         'actuator_command','end_to_end'],
    },
    8: {
        'description': 'Federated Multi-Farm Learning',
        'required_keys': ['farm_rmse', 'fl_method', 'model_card'],
        'must_beat': {'local_only_fleet': 0.343, 'naive_fedavg_fleet': 0.384},
        'farm_rmse_keys': ['A1','A2','A3','A4','B1','B2','B3','C1','C2','C3','C4','C5'],
    },
}


class SubmissionValidator:
    """
    Validates an AquaSustain-Bench submission before leaderboard upload.

    Usage
    -----
    >>> validator = SubmissionValidator(task=1)
    >>> errors = validator.validate(submission_dict)
    >>> if not errors:
    ...     validator.save_submission(submission_dict, 'my_submission_task1.json')
    """

    def __init__(self, task: int):
        if task not in TASK_SCHEMAS:
            raise ValueError(f"Task must be 1–8, got {task}")
        self.task   = task
        self.schema = TASK_SCHEMAS[task]

    def validate(self, submission: Dict) -> List[str]:
        """
        Validate a submission dict. Returns list of error messages.
        Empty list means the submission is valid.
        """
        errors = []

        # 1. Check required top-level keys
        for key in self.schema['required_keys']:
            if key not in submission:
                errors.append(f"Missing required field: '{key}'")

        # 2. Validate model card
        if 'model_card' in submission:
            mc_errors = self._validate_model_card(submission['model_card'])
            errors.extend(mc_errors)

        # 3. Task-specific validation
        task_errors = getattr(self, f'_validate_task{self.task}',
                              lambda s: [])(submission)
        errors.extend(task_errors)

        return errors

    def _validate_model_card(self, model_card: Dict) -> List[str]:
        errors = []
        for field in REQUIRED_MODEL_CARD_FIELDS:
            if field not in model_card:
                errors.append(f"Model card missing field: '{field}'")
            elif not model_card[field]:
                errors.append(f"Model card field '{field}' is empty")
        # Check training data doesn't claim test set
        td = str(model_card.get('training_data_used', ''))
        if 'test' in td.lower():
            errors.append(
                "Model card 'training_data_used' mentions 'test' — "
                "submissions must NOT use test data for training")
        return errors

    def _validate_task1(self, sub: Dict) -> List[str]:
        errors = []
        preds = sub.get('predictions')
        if preds is not None:
            preds_arr = np.array(preds)
            if preds_arr.ndim != 3:
                errors.append(
                    f"Task 1 predictions must be 3-D (N, 288, 6), got {preds_arr.ndim}-D")
            elif preds_arr.shape[1] != 288:
                errors.append(
                    f"Task 1 horizon must be 288 steps (72 h × 4/h), got {preds_arr.shape[1]}")
            elif preds_arr.shape[2] != 6:
                errors.append(
                    f"Task 1 needs 6 output parameters [DO,TAN,NO2,pH,Turb,Temp], got {preds_arr.shape[2]}")
            if np.any(np.isnan(preds_arr)):
                errors.append("Task 1 predictions contain NaN values")
        return errors

    def _validate_task2(self, sub: Dict) -> List[str]:
        errors = []
        # AUROC CI is MANDATORY
        if 'auroc_ci' not in sub:
            errors.append(
                "Task 2: 'auroc_ci' is MANDATORY (paper Section 4.2). "
                "Must include {'auroc': float, 'ci_lower': float, 'ci_upper': float}")
        else:
            ci = sub['auroc_ci']
            for field in ['auroc', 'ci_lower', 'ci_upper']:
                if field not in ci:
                    errors.append(f"Task 2 auroc_ci missing field: '{field}'")
            if all(f in ci for f in ['ci_lower', 'ci_upper']):
                if ci['ci_lower'] >= ci['ci_upper']:
                    errors.append("Task 2: ci_lower must be < ci_upper")
        scores = sub.get('anomaly_scores')
        if scores is not None:
            s = np.array(scores)
            if np.any((s < 0) | (s > 1)):
                errors.append("Task 2: anomaly_scores must be in [0, 1]")
        return errors

    def _validate_task3(self, sub: Dict) -> List[str]:
        errors = []
        obj = sub.get('objectives', {})
        for key in self.schema['objectives']:
            if key not in obj:
                errors.append(f"Task 3 objectives missing: '{key}'")
            elif obj[key] < -100 or obj[key] > 100:
                errors.append(f"Task 3 '{key}' value {obj[key]} is out of range [-100, 100]")
        if sub.get('site_id') not in self.schema['scope']:
            errors.append(f"Task 3 site_id must be one of {self.schema['scope']}")
        return errors

    def _validate_task8(self, sub: Dict) -> List[str]:
        errors = []
        farm_rmse = sub.get('farm_rmse', {})
        for fid in self.schema['farm_rmse_keys']:
            if fid not in farm_rmse:
                errors.append(f"Task 8 farm_rmse missing farm: '{fid}'")

        # Must beat both baselines
        if farm_rmse:
            vals = [v for v in farm_rmse.values() if isinstance(v, (int, float))]
            if vals:
                fleet_mean = np.mean(vals)
                for baseline_name, ref_val in self.schema['must_beat'].items():
                    if fleet_mean >= ref_val:
                        errors.append(
                            f"Task 8: Fleet mean RMSE ({fleet_mean:.4f}) does NOT beat "
                            f"{baseline_name} ({ref_val:.4f}). "
                            f"All FL methods must beat both local-only and naive FedAvg.")
        return errors

    def save_submission(self, submission: Dict, output_path: str):
        """Save validated submission to JSON."""
        errors = self.validate(submission)
        if errors:
            raise ValueError(
                f"Cannot save invalid submission. Errors:\n" +
                "\n".join(f"  • {e}" for e in errors))
        Path(output_path).write_text(json.dumps(submission, indent=2))
        print(f"✓ Valid submission saved to: {output_path}")
        print(f"  Task {self.task}: {self.schema['description']}")


def create_submission_template(task: int) -> Dict:
    """
    Create an empty submission template with placeholder values.
    Replace all '<FILL>' entries with your actual results.
    """
    schema = TASK_SCHEMAS.get(task, {})
    base = {
        'task': task,
        'task_name': schema.get('description', ''),
        'benchmark_version': '1.0.0',
        'model_card': {field: '<FILL>' for field in REQUIRED_MODEL_CARD_FIELDS},
    }

    task_templates = {
        1: {'farm_id': '<FILL e.g. A1>',
            'predictions': '<np.ndarray shape (N, 288, 6)>'},
        2: {'farm_id': '<FILL>',
            'anomaly_scores': '<np.ndarray shape (N,) values in [0,1]>',
            'auroc_ci': {'auroc': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0,
                         'method': 'Hanley-McNeil 1982'}},
        3: {'site_id': '<A1 | B1 | C1>',
            'objectives': {k: 0.0 for k in schema.get('objectives', [])}},
        4: {'scenario': '<e.g. Tilapia→Shrimp>',
            'stage': '<1 | 2 | 3>',
            'do_rmse_72h': 0.0},
        5: {'rmse_curve_weekly': '<list of weekly DO RMSE values>',
            'target_rmse': 0.38},
        6: {'farm_id': '<FILL>',
            'state_predictions': '<np.ndarray shape (N, T, 7)>'},
        7: {'latencies_ms': '<list of latency measurements>',
            'stage': 'end_to_end'},
        8: {'fl_method': '<method name>',
            'farm_rmse': {fid: 0.0 for fid in
                          ['A1','A2','A3','A4','B1','B2','B3','C1','C2','C3','C4','C5']}},
    }

    base.update(task_templates.get(task, {}))
    return base
