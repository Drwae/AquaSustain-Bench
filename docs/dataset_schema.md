# AquaSustain-Bench: Dataset Schema Documentation

## Overview

All data files are in **Parquet** (primary) and **CSV** (compatibility) formats.
All timestamps are **UTC**. Resolution is **15 minutes** throughout.

---

## Table 1: Validated Sensor Time Series

**Files:** `validated_sensors/{FARM_ID}_wq.parquet`

| Column | Type | Unit | Description | Alert threshold |
|---|---|---|---|---|
| `timestamp_utc` | datetime | UTC | 15-min interval start | — |
| `farm_id` | string | — | Farm identifier (e.g. A1) | — |
| `node_id` | int | — | Sensor node index (0 to N-1) | — |
| `DO_mg_L` | float32 | mg/L | Dissolved oxygen | > 4.0 (tilapia/carp), > 5.0 (shrimp) |
| `TAN_mg_L` | float32 | mg/L | Total ammonia nitrogen | < 1.5 (tilapia/carp), < 1.0 (shrimp) |
| `NO2_mg_L` | float32 | mg/L | Nitrite | < 0.5 (all species) |
| `pH` | float32 | — | pH | 6.5–8.5 (ponds), 7.6–8.4 (shrimp RAS) |
| `Turbidity_NTU` | float32 | NTU | Turbidity | < 25 (ponds), < 50 (biofloc) |
| `Temp_C` | float32 | °C | Water temperature | Species-specific |
| `DO_CO2_mg_L` | float32 | mg/L | Dissolved CO₂ (Fleet A/C only) | — |
| `Solar_irradiance_W_m2` | float32 | W/m² | Solar irradiance (floating nodes) | — |
| `Salinity_ppt` | float32 | ppt | Salinity (Fleet B only) | 28–32 |
| `ORP_mV` | float32 | mV | ORP (Fleet B only) | — |
| `Biofilter_backpressure_mbar` | float32 | mbar | Biofilter back-pressure (Fleet B) | — |
| `qc_flag` | int8 | — | Quality flag: 0=valid, 1=range, 2=rate, 3=physics | — |
| `gap_filled` | bool | — | True if value was gap-filled | — |

---

## Table 2: Disease Event Ground Truth Labels

**Files:** `disease_events/binary_labels/{FARM_ID}_binary_labels.npy`
**Format:** NumPy array, shape `(T,)`, dtype `int8`, values `{0, 1}`

`1` = at least one active disease/anomaly event at this 15-min timestep
`0` = normal conditions

**Master file:** `disease_events/disease_events_master.csv`

| Column | Description |
|---|---|
| `event_id` | Unique event identifier (e.g. EVT_A1_001) |
| `farm_id` | Farm where event occurred |
| `fleet` | Fleet (A/B/C) |
| `pool` | Pool (P/R) |
| `event_type` | Short code (DO_crash, TAN_accumulation, bacterial_disease, HAB_onset, equipment_failure) |
| `event_category` | Integer category 1–5 |
| `onset_datetime_utc` | Event onset time (UTC) |
| `peak_datetime_utc` | Peak severity time (UTC) |
| `recovery_datetime_utc` | Recovery time (UTC) |
| `duration_hours` | Duration from onset to recovery |
| `peak_severity` | Severity description (species and parameter) |
| `documentation_source` | sensor_threshold \| sensor_and_veterinary \| sensor_and_visual |
| `species` | Species affected |
| `notes` | Additional notes |

**Event category definitions:**

| Category | Name | Criterion |
|:---:|---|---|
| 1 | DO crash | Sustained DO < 3 mg/L for ≥ 30 minutes |
| 2 | TAN accumulation | TAN > 2 mg/L sustained for ≥ 1 hour |
| 3 | Bacterial disease outbreak | Confirmed by farm veterinarian with mortality records |
| 4 | Harmful algal bloom (HAB) onset | Chlorophyll-a exceedance + visual confirmation |
| 5 | Equipment failure | Pump/aerator failure causing measurable WQ degradation |

---

## Table 3: Actuator Command History

**Files:** `actuator_history/{FARM_ID}_actuators.parquet`

| Column | Type | Unit | Description |
|---|---|---|---|
| `timestamp_utc` | datetime | UTC | 15-min control step start |
| `farm_id` | string | — | Farm identifier |
| `feed_rate_kg_h` | float32 | kg/h | Total farm feed delivery rate |
| `aeration_duty_pct` | float32 | % | Aeration duty cycle (0–100) |
| `exchange_flow_m3_h` | float32 | m³/h | Water exchange flow rate |
| `biofilter_backwash` | int8 | binary | Biofilter backwash active (0/1) |
| `control_tier` | int8 | — | 1=DRL autonomous, 2=safety response, 3=fail-safe |
| `manual_override` | bool | — | True if farm manager overrode the system |

---

## Table 4: Digital Twin State Vectors

**Files:** `digital_twin_states/{FARM_ID}_dt_states.parquet`

| Column | Type | Unit | Description |
|---|---|---|---|
| `timestamp_utc` | datetime | UTC | 15-min cycle start |
| `farm_id` | string | — | Farm identifier |
| `DT_DO_mg_L` | float32 | mg/L | AquaFarm-DT virtual DO estimate |
| `DT_TAN_mg_L` | float32 | mg/L | AquaFarm-DT virtual TAN estimate |
| `DT_NO2_mg_L` | float32 | mg/L | AquaFarm-DT virtual NO₂ estimate |
| `DT_pH` | float32 | — | AquaFarm-DT virtual pH estimate |
| `DT_PO4_mg_L` | float32 | mg/L | AquaFarm-DT virtual phosphate estimate |
| `DT_Temp_C` | float32 | °C | AquaFarm-DT virtual temperature estimate |
| `DT_Turbidity_NTU` | float32 | NTU | AquaFarm-DT virtual turbidity estimate |
| `ukf_innovation_norm` | float32 | — | Normalised UKF innovation (DT health indicator) |
| `divergence_score` | float32 | — | Mahalanobis divergence score (Eq. 3 of paper) |

---

## Table 5: Farm Metadata

**File:** `farm_metadata/farm_configs.json`

Complete JSON configuration for all 12 farms including:
- Location (latitude, longitude, country, region)
- Species, system type, tank/pond configuration
- Sensor node count and communication protocol
- Dataset statistics (obs months, readings, disease events)
- Sustainability baselines (TDN, energy, FCR, stress)
- Physics constants (k1, kn, k2, SOD, Rresp, kP)
- Grid emission factors (kg CO₂-eq/kWh)

**Files:** `farm_metadata/sensor_adjacency/{FARM_ID}_adj.npy`

NumPy adjacency matrix (N × N, float32) for each farm's sensor network.
Used as input to ST-GCN and AquaFarm-X graph neural network encoders.

---

## Split Definition

All splits are **strictly chronological** (no data leakage):

| Partition | Fraction | Usage |
|---|---|---|
| Train | 70% | Model training |
| Validation | 15% | Hyperparameter tuning |
| Test | 15% | Final evaluation (accessed once) |

See `canonical_splits.json` for exact index boundaries per farm.
