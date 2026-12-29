# ANATOX AI 2.0 — Demo Guide

1. **Overview & 3 Independent Pipelines:** Open the app and choose **Report Analysis**, **Image Analysis**, or **3D Viewer / Volumetric Scan**.
2. **Report-to-3D Demo:** Load a sample report or paste findings including a negated sentence (e.g., *"No evidence of acute fracture"*). Confirm negated findings are marked `negated` and do not generate fake scan-slice references.
3. **Uncertainty Honesty Check:** On the results screen, click **Run Uncertainty Analysis**. Confirm that when model probability tensors are absent, numeric uncertainty shows `UNKNOWN` (Grey) with qualitative evidence states (`Documented`, `Approximate location`, `Suspected`, `Conflicting`) rather than treating image brightness as probability.
4. **40-Algorithm Registry Status (v2.0.0):** Expand **Show EGASI 40-Algorithm Status Grouped by Engine** to inspect `A01–A40` grouped by Engine 1–5 and Additional Techniques (`A26–A40`, migrated from legacy `A11–A25`).
5. **Longitudinal Study Comparison:** Open **History**, select two studies of the same organ/modality, and review the **Engine 4 Longitudinal Match Summary (A18 / A20)** distinguishing matched, new, unmatched/resolved, and ambiguous findings.
