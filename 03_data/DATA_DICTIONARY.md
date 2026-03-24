# Data Dictionary

## Dataset: dataset_complete.xlsx

### Demographic Variables

| Variable | Description | Values |
|----------|-------------|--------|
| `id` | Anonymized participant identifier | Alphanumeric code |
| `group` | Group assignment | `experimental` / `control` |
| `faculty` | Faculty cluster | 1–6 (Engineering, Natural Sciences, Education, Social Sciences, Health Sciences, Arts & Humanities) |
| `gender` | Self-reported gender | `M` / `F` |
| `semester` | Academic semester | Numeric |
| `ai_experience` | Prior AI experience level | `None` / `Basic` / `Intermediate` / `Advanced` |

### Self-Perception Scale (26 items, 5-point Likert: 1–5)

| Dimension | Items | Code prefix |
|-----------|-------|-------------|
| D1 – Conceptual Understanding | 6 items | `SP_D1_01` to `SP_D1_06` |
| D2 – Technical Skills | 6 items | `SP_D2_01` to `SP_D2_06` |
| D3 – Ethics and Social Impact | 8 items | `SP_D3_01` to `SP_D3_08` |
| D4 – Collaboration and Knowledge Transfer | 6 items | `SP_D4_01` to `SP_D4_06` |

### Objective Knowledge Test (26 items, dichotomous: 0/1)

| Dimension | Items | Code prefix |
|-----------|-------|-------------|
| D1 – Conceptual Understanding | 6 items | `OK_D1_01` to `OK_D1_06` |
| D2 – Technical Skills | 6 items | `OK_D2_01` to `OK_D2_06` |
| D3 – Ethics and Social Impact | 8 items | `OK_D3_01` to `OK_D3_08` |
| D4 – Collaboration and Knowledge Transfer | 6 items | `OK_D4_01` to `OK_D4_06` |

### Time Points

| Suffix | Measurement point | Description |
|--------|-------------------|-------------|
| `_T0` | Pre-test | Baseline (Week 0) |
| `_T1` | Post-test | End of intervention (Week 10) |
| `_T2` | Follow-up | Four weeks after intervention |

### Derived Scores

| Variable | Description |
|----------|-------------|
| `SP_D1_total_T0` ... `_T2` | Sum score for self-perception D1 at each time point |
| `SP_D2_total_T0` ... `_T2` | Sum score for self-perception D2 |
| `SP_D3_total_T0` ... `_T2` | Sum score for self-perception D3 |
| `SP_D4_total_T0` ... `_T2` | Sum score for self-perception D4 |
| `SP_total_T0` ... `_T2` | Global self-perception sum (26 items) |
| `OK_D1_total_T0` ... `_T2` | Sum score for objective knowledge D1 |
| `OK_D2_total_T0` ... `_T2` | Sum score for objective knowledge D2 |
| `OK_D3_total_T0` ... `_T2` | Sum score for objective knowledge D3 |
| `OK_D4_total_T0` ... `_T2` | Sum score for objective knowledge D4 |
| `OK_total_T0` ... `_T2` | Global objective knowledge sum (26 items) |

## Pilot Dataset: pilot_validation.xlsx

Pilot study with n = 30 students used for instrument validation (Cronbach's α, KR-20, item analysis).

## Instrument: instrument_validated.xlsx

Contains the full text of all 26 self-perception items and 26 objective knowledge items in Spanish and English, with dimension mapping and scoring keys.
