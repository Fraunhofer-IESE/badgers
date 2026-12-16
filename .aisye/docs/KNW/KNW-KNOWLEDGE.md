# KNW — Knowledge & Model Base

> **Purpose:** Defines which physical models, algorithms, reference data and knowledge
> assets the system needs, where they come from, how they are structured and versioned,
> and how they are kept current over time. Models are maintained artifacts — they degrade
> when the environment changes.
>
> **Tailoring:** whole document [option: OPT-MODELS] (see APPROACH §8).
>
> **ASPICE relation:** Project extension without a direct ASPICE counterpart; complements
> SWE.3 (algorithm design as part of the detailed design, see SWE3). If ML models are part
> of the system, see MLE.1–MLE.4 and SUP.11.
>
> **Prerequisites:** The domain model from SYS1 defines the entities the models describe.
> The system architecture from SYS3 defines the storage and processing elements. The
> software requirements (SWE1) define which algorithms and models are needed. The software
> architecture (SWE2) defines the container level.
>
> **Output used by:** SWE3 (the algorithm implementation uses these models), SWE4 (critical
> units implementing models get the strictest verification), SYS5 (model validation
> against reference data), OPS (model update procedures).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Draft / In review / Agreed | `<0.1>` | `<human:name, agent:name>` | `<names>` | `<affected parties>` | `<YYYY-MM-DD>` |

---

## 1. Model Inventory

> Identify all models and knowledge assets. For each model, record type, source, access
> method and update frequency. This inventory drives the operational procedures in OPS.

| ID | Model / knowledge asset | Type | Source / owner | Update frequency | Criticality |
|---|---|---|---|---|---|
| MOD-01 | `<e.g., sensor noise model (manufacturer data sheet)>` | Physical model | `<Source>` | `<e.g., on new sensor generation>` | High / Medium / Low |
| MOD-02 | `<e.g., tracking algorithm (Kalman filter)>` | Algorithm | `<Source / team>` | `<e.g., on algorithmic improvement>` | High |
| MOD-03 | `<e.g., reference catalog>` | Reference data | `<External source>` | `<e.g., daily>` | Medium |
| MOD-04 | `<e.g., calibration constants>` | Calibration data | `<Team / measurement>` | `<e.g., per calibration campaign>` | High |

---

## 2. Model Schemas

> Define the structure of each model type. Use domain terms from SYS1.

### 2.1 <Model type A — e.g., physical model>

```yaml
model:
  model_id: "MOD-01"
  name: "<Model name>"
  version: "<SemVer>"
  source: "<Source / standard reference>"
  last_calibrated: "<YYYY-MM-DD>"
  parameters:
    <param1>: <value1>
    <param2>: <value2>
  valid_range:
    <param1>: [min, max]
  calibration_data_ref: "<Reference to calibration data set>"
```

### 2.2 <Model type B — e.g., algorithm parameters>

```yaml
algorithm:
  algo_id: "MOD-02"
  name: "<Algorithm name>"
  version: "<SemVer>"
  description: "<What the algorithm does>"
  configuration:
    <config_key1>: <value1>
    <config_key2>: <value2>
  performance_baseline:
    accuracy: <metric>
    throughput: <metric>
    validated_against: "<Reference data set>"
```

### 2.3 <Model type C — e.g., reference data / catalog>

```yaml
reference_data:
  data_id: "MOD-03"
  name: "<Data set name>"
  source: "<Source system>"
  import_frequency: "<daily / weekly / manual>"
  format: "<CSV / JSON / proprietary>"
  schema:
    field1: <type, description>
    field2: <type, description>
  validation_rules:
    - "<Rule 1 — e.g., range > 0>"
    - "<Rule 2>"
```

---

## 3. Model Interfaces

> How do the system elements (SYS3) and software components (SWE2) access the models?
> Defines the data flows between model storage, processing and use.

| System element / component | Model used | Access type | Frequency |
|---|---|---|---|
| `SYE-<NAME>` / `SWC-<NAME>` | MOD-01 | `<Read / write / configuration>` | `<e.g., per processing cycle>` |
| `SYE-<NAME>` / `SWC-<NAME>` | MOD-02 | `<Read — configured parameters>` | `<e.g., at startup>` |
| `SYE-<NAME>` / `SWC-<NAME>` | MOD-03 | `<Import / write>` | `<e.g., daily>` |

---

## 4. Model Versioning Policy

| Event | Action |
|---|---|
| New model version published | Increment version number; update change log; run regression (QA §5) |
| Calibration performed | Document calibration date and results; update model parameters |
| Model marked as obsolete | Mark the source as obsolete in the inventory; set an expiry date |
| Algorithm update | Create an ADR; validate against the reference scenarios (QA §3) |
| Reference data format change | Update import validation; increment schema version |

> Model changes are release events. A change to a critical model (criticality: high)
> requires a full regression run and an ADR.

---

## 5. Calibration Procedures

> For models that need calibration: define procedure, frequency and acceptance criteria.

### 5.1 <Model name> — Calibration

| Aspect | Description |
|---|---|
| **Trigger** | `<e.g., scheduled every X months, after an environment change, after sensor maintenance>` |
| **Calibration source** | `<e.g., known reference objects, external reference data>` |
| **Procedure** | `<Step-by-step description>` |
| **Acceptance criterion** | `<e.g., deviation < X % from the reference value>` |
| **Documentation** | `<Where the results are logged>` |

---

## 6. Model Validation

> How do we ensure that models are correct and current? This is the basis for system
> validation in SYS5.

### 6.1 Validation Metrics

| Model | Metric | Target | Measurement method |
|---|---|---|---|
| MOD-01 | `<e.g., deviation from reference>` | `<e.g., < X % RMS>` | `<e.g., comparison with an independent reference>` |
| MOD-02 | `<e.g., accuracy>` | `<Target>` | `<e.g., against a golden data set>` |

### 6.2 Validation Points in Time

| Trigger | Scope | Responsible |
|---|---|---|
| Model update | Full validation against reference data | `<Role>` |
| Calibration | Partial validation with calibration results | `<Role>` |
| Scheduled (monthly) | Spot-check validation | `<Role>` |
| Anomaly detection (QA/OPS) | Ad-hoc validation of the affected model | `<Role>` |

---

## 7. Model Gap Register

> Track known modeling inaccuracies, missing parameters or areas in which the model is
> insufficiently validated.

| # | Description of the gap | Affected model | Impact | Status | Resolution |
|---|---|---|---|---|---|
| ML-01 | `<e.g., noise model not validated below −10 °C>` | MOD-01 | `<e.g., increased measurement uncertainty>` | Open | `<e.g., validation campaign Q3>` |
| ML-02 | `<e.g., missing calibration data for a new sensor>` | MOD-04 | `<Impact>` | Open | `<Resolution plan>` |

---

## 8. Obsolescence Detection

> Models become obsolete when the environment or the state of knowledge changes. Define
> triggers and checks.

| Trigger | Check | Action |
|---|---|---|
| New version of an external standard / model | Compare the version tag in the inventory with the latest source | Update the model; ADR |
| Systematic deviation in validation metrics (SYS5) | Trend analysis of validation results | Trigger calibration or model update |
| New environmental conditions | Impact analysis on the affected models | Update parameters; ADR if needed |
| Scheduled review | Quarterly model inventory audit | Update inventory status; review the gap register |
