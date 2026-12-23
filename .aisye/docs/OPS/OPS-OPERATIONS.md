# OPS — Operations & Evolution

> **Purpose:** Defines how the system is deployed, monitored and kept in good condition
> over time. This covers deployment procedures, operational monitoring, maintenance
> procedures, incident management and the controlled evolution of the system over its
> life cycle.
>
> **Tailoring:** whole document [option: OPT-OPS] (see APPROACH §8).
>
> **ASPICE relation:** SPL.2 (Product Release); operation and maintenance are project
> extensions without a direct ASPICE counterpart.
>
> **Prerequisites:** The SYS5 validation baselines define the thresholds used for
> operational monitoring. The KNW model inventory and its calibration procedures define
> what is updated and how often.
>
> **Feedback into:** KNW (operational experience reveals model gaps), SYS2 (new or changed
> requirements), SWE3 (operational problems trigger development reviews), SYS5 (production
> validation updates the baseline).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Draft / In review / Agreed | `<0.1>` | `<human:name, agent:name>` | `<names>` | `<affected parties>` | `<YYYY-MM-DD>` |

---

## 1. Deployment

### 1.1 Prerequisites

| Prerequisite | Development | Staging | Production |
|---|---|---|---|
| `<e.g., operating system>` | `<Linux>` | `<Linux>` | `<Linux (hardened)>` |
| `<e.g., container runtime>` | `<Docker>` | `<Docker>` | `<Podman (rootless)>` |
| `<e.g., network access>` | `<Full>` | `<Restricted>` | `<Restricted network>` |
| `<e.g., external services>` | `<Allowed>` | `<Simulated>` | `<Not available>` |

### 1.2 Initial Setup

```bash
# 1. Clone the repository
git clone <repo-url> && cd <repo-name>

# 2. Create the configuration from the template
cp config/config.example.yaml config/config.yaml
# Adapt config.yaml: environment variables, model parameters, interfaces

# 3. Install dependencies / load container images
<build-tool> install
# Production: load images from the offline registry

# 4. (If needed) import external reference data
<build-tool> run-tool import-reference-data

# 5. Start the system
<build-tool> start

# 6. Check system health
<build-tool> health-check

# 7. Run the test suite (staging)
<build-tool> test
```

### 1.3 Configuration Management

| Configuration area | Source | Update procedure |
|---|---|---|
| System configuration | `config/config.yaml` | Change → staging validation → production deployment |
| Model parameters (KNW) | `config/models.yaml` | After calibration → SYS5 validation → deployment |
| Security parameters | `config/security.yaml` | Security officer only; audit log entry |
| Environment-specific overrides | `config/<env>.yaml` | Never in Git; maintained manually on the target system |

---

## 2. Monitoring

### 2.1 Operational Health Metrics

> These metrics are collected during operation. Set up a dashboard or log aggregation to
> track them. Raise an alert when metrics exceed their thresholds.

| Metric | Source | Alert threshold | Action |
|---|---|---|---|
| `<e.g., operational availability (rolling 7 days)>` | Operational logs | `<e.g., < 95 %>` | Alert the maintenance team |
| `<e.g., end-to-end latency (p95)>` | Processing metrics | `<e.g., > 1 s>` | Analyze the bottleneck |
| `<e.g., subsystem health>` | Health beacons (SYS3 §7.1) | `<Subsystem does not respond (timeout 5 s)>` | Initiate failover; notify maintenance |
| `<e.g., error rate>` | Application logs | `<e.g., > 0.01 errors/s>` | Investigate error types |
| `<e.g., database fill level>` | DB metrics | `<e.g., > 80 %>` | Plan archiving / scaling |
| `<e.g., resource utilization (CPU, RAM)>` | System metrics | `<e.g., > 85 % over 5 min>` | Check scaling / optimization |

### 2.2 Logging Requirements

Every production session / operating cycle must log:
- System start / stop with version, mode, timestamp
- Subsystem status changes (start, stop, error, failover)
- Security-relevant events (permission changes, security violations)
- Errors: full context (subsystem, timestamp, stack trace if applicable)
- Performance metrics: latency, throughput, resource consumption

Log format: structured JSON (one event per line) or syslog-compatible.
Audit log: append-only, with cryptographic integrity protection.

---

## 3. Maintenance Procedures

### 3.1 Scheduled Maintenance

| Maintenance type | Interval | Duration (max.) | Procedure |
|---|---|---|---|
| Software update (patch) | `<e.g., monthly>` | `<e.g., 2 h>` | Staging validation → rolling update → health check |
| Software update (minor) | `<e.g., quarterly>` | `<e.g., 4 h>` | Full SYS5 validation → scheduled maintenance window → deployment |
| Model calibration | `<As per KNW §5>` | `<Time>` | Calibration procedure KNW §5 → SYS5 validation → parameter update |
| Reference data update | `<As per KNW §1>` | `<Time>` | Import → validation → activation |
| Hardware maintenance | `<e.g., yearly>` | `<e.g., 48 h>` | Planned offline mode → maintenance → system test → recommissioning |

### 3.2 Degraded Operation

> On partial failure of a subsystem: how does the overall system behave?

| Failure scenario | System behavior | Affected functions | Recovery |
|---|---|---|---|
| `<Subsystem A> failed` | `<e.g., basic monitoring continues>` | `<e.g., automatic alerts unavailable>` | `<e.g., failover to replica; ≤ 30 s>` |
| `<Subsystem B> failed` | `<Behavior>` | `<Affected functions>` | `<Recovery>` |
| `<Database primary> failed` | `<Behavior>` | `<Affected functions>` | `<Recovery>` |

---

## 4. Model Update Procedure [option: OPT-MODELS]

> Run when a physical model, an algorithm or a model configuration (KNW) is updated.

```bash
# 1. Prepare the model update (new parameters / version)
# 2. Update the model inventory in KNW §1
# 3. Run validation in the staging environment
<build-tool> test --filter "golden"

# 4. Compare validation results with the SYS5 baseline
<build-tool> run-tool compare-baseline --run latest --baseline <date>

# 5. On regression (> tolerance):
#    - Analyze the cause (model error? parameter error?)
#    - Revise the model or roll back
#    - ADR for significant changes

# 6. On successful validation:
#    - Document the model version in KNW
#    - Update the SYS5 baseline with the new results
#    - Deploy to production according to the maintenance plan
```

---

## 5. Software Update Procedure

> Run for every software release.

```bash
# 1. Create the release branch
git checkout -b release/v<MAJOR>.<MINOR>.<PATCH>

# 2. Run the verification levels SWE4–SWE6 (complete test suite)
<build-tool> test

# 3. Run the reference scenarios (golden scenarios, SYS5)
<build-tool> test --filter "golden"

# 4. Build the release artifact
<build-tool> build --release

# 5. Publish the artifact to the registry
<build-tool> publish

# 6. Deploy to production according to the maintenance plan
#    - Announce the maintenance window
#    - Create a backup
#    - Perform the update
#    - Health check
#    - Intensify monitoring for 24 h

# 7. Write the release notes (CHANGELOG.md)
```

---

## 6. Rollback Procedures

### 6.1 Software Rollback

```bash
# Deploy the previous version
<build-tool> deploy --version <previous-version>
# Health check
<build-tool> health-check
# Run the reference scenarios
<build-tool> test --filter "golden" --smoke
```

### 6.2 Model Rollback [option: OPT-MODELS]

```bash
# Restore the previous model parameters
<build-tool> run-tool restore-model --model MOD-XX --version <previous-version>
# Run validation
<build-tool> test --filter "golden"
```

### 6.3 Configuration Rollback

```bash
# Restore the previous configuration from backup
<build-tool> run-tool restore-config --backup <timestamp>
# Restart the system with the restored configuration
<build-tool> restart
```

---

## 7. Incident Response

> The severity classes are defined in QA §6.1; this table adds the operational response.

| Severity (QA §6.1) | Typical operational condition | Response |
|---|---|---|
| P1 — Critical | System failure; security breach; data loss | Immediately: activate the incident response team; 24/7 on-call |
| P2 — High | Core function failed; MTTR > 4 h; critical monitoring alert | Same day: identify the cause; implement a workaround |
| P3 — Medium | Degraded performance; non-critical function impaired | Next maintenance cycle: plan the fix |
| P4 — Low | Cosmetic defect; single occurrence | Backlog; escalate on recurrence |

### 7.1 Incident Documentation

Write a post-mortem for every P1/P2 incident:

```
Post-mortem: <Title>
Date: YYYY-MM-DD
Severity: P1 / P2
Affected subsystem: <SYE reference>
Duration of impact: <from – to>

What failed?
- <Description>

What was the cause?
- <Root cause analysis>

What was the impact on users / the mission?
- <Description>

What was done immediately?
- <Immediate actions>

What will be done to prevent recurrence?
- <Long-term actions with owners and deadlines>

Lessons learned:
- <Insights for KNW / SWE3 / process improvement>
```

Store post-mortems as `docs/incidents/YYYY-MM-DD-<short-title>.md`. Defects found in
operation are recorded in QA §6.

---

## 8. Life Cycle Management

### 8.1 Version History

| Version | Date | Key changes | SYS5 validation |
|---|---|---|---|
| `<v0.1.0>` | `<Date>` | `<First working subsystem>` | `<Status>` |
| `<v1.0.0>` | `<Date>` | `<First release with full MVP scope>` | `<Passed>` |

### 8.2 Technology Roadmap

| Version | Planned features | SYF reference | Target date |
|---|---|---|---|
| `<v1.1>` | `<e.g., extended algorithms; additional interface>` | `<SYF-XX>` | `<Quarter/year>` |
| `<v2.0>` | `<e.g., multi-site operation; new user interface>` | `<SYF-YY>` | `<Quarter/year>` |

### 8.3 Decommissioning

| Aspect | Procedure |
|---|---|
| **Data migration** | `<How is data transferred to a successor system?>` |
| **Data deletion** | `<How is sensitive data securely deleted?>` |
| **Hardware disposal** | `<Procedure for IT hardware; certified disposal>` |
| **Knowledge transfer** | `<Documentation; handover to the operations team / successor project>` |

---

## 9. User Feedback Loop

> Operation is the richest source of improvement opportunities. Set up a systematic
> channel so that user feedback reaches SYS2 (requirements), KNW (models) and SWE3
> (development).

| Feedback type | Capture | Routing |
|---|---|---|
| Incorrect system behavior | User reports via ticket system | QA §6 defect tracking |
| Missing or insufficient functionality | User survey or requirements workshop | SYS2 requirements review |
| Usability problems | Usability test; user survey | SWE3 UI development |
| Insufficient system performance | Monitoring alerts; user feedback | SYS5 validation; KNW model update |
| Security concerns | Direct report to the security officer | Immediate P1 handling |

Review the feedback backlog monthly. Prioritize entries that occur more than once or are
security-relevant.
