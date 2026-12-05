---
name: benchmark-review
description: Review benchmark evidence on Standards and Spec when the harness CLI requests a benchmark review.
metadata:
  version: "1"
---

Assess each axis independently.

- **Standards** evaluates measurement reliability and evidence quality. Check whether the supplied sample supports the finding and whether verifier and tool outcomes agree.
- **Spec** evaluates the benchmark objective and harness rules. Look for repeated failures that a bounded prompt, declared skill, or tool selection change could address. Treat held-out non-regression as a requirement for later scoring.

Use the supplied task IDs as evidence references. State the severity, observation, and impact of each finding. Put questions the evidence cannot resolve in limitations, including incomplete coverage and any claim that needs paired held-out measurements.
