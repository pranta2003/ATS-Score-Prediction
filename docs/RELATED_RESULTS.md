# Related Results & Protocol Comparability

This document surveys prior academic papers, model cards, and student projects on resume-to-job matching and resume screening, explicitly recording label provenance, split protocol, and whether each result is comparable to our cold-entity evaluation protocol (`S1`, `S2`, `S3` on `C5`).

> **Note:** Student projects and Hugging Face model cards are **not peer-reviewed**. Where a primary source could not be opened directly during verification, unverified figures are explicitly marked `not verified`. We do not make "better than" claims across non-matching datasets, label definitions, or split protocols.

---

## Comparison Table

| Study / Project | Peer-Reviewed? | Task | Labels | Split Protocol (if stated) | Reported Metric | URL | Comparable to Our Protocol? |
|---|---|---|---|---|---|---|---|
| **CareerLens (`careerlens-fit-classifier`)** | **No** (model card / student capstone, not peer-reviewed) | 3-class resume–JD fit (`Good Fit`, `Potential Fit`, `No Fit`) using fine-tuned `jjzha/jobbert-base-cased` (512 tokens) | Category (`Good` / `Potential` / `No Fit` on C5) | Resume-level group-stratified split (`1,011` test pairs) | Accuracy **63.60%**, Macro-F1 **0.63** | https://huggingface.co/parvez30/careerlens-fit-classifier | **yes** (comparable to **S1 Cold-Resume** on C5; different split size 1,011 vs 5-fold 8,000) |
| **EviMatch (`Resume-Analyser`)** | **No** (student project, not peer-reviewed) | Resume–JD matching / scoring | Category / benchmark fit | Doubly-disjoint split (`not verified` — README could not be opened) | Macro-F1 `0.47` vs `0.41` / `0.42` prior (`not verified`) | https://github.com/Naveen-Boddepalli/Resume-Analyser | **unknown** (`not verified` directly from README) |
| **PJFNN** (Zhu et al., 2018) | Yes (arXiv 1810.04040) | Person–job fit prediction via CNN bipartite representation | Human outcome (historical recruitment logs) | Proprietary recruitment log train/test split | Semi-synthetic AUC **0.85026** vs real-world AUC **0.75852** | https://arxiv.org/abs/1810.04040 | **no** (proprietary human-outcome logs, binary task) |
| **APJFNN** (Qin et al., 2018) | Yes (arXiv 1812.08947) | Ability-aware person–job fit with hierarchical RNN attention | Human outcome (historical recruitment logs) | Proprietary recruitment log train/test split | Accuracy **0.7559**, AUC **0.8316** | https://arxiv.org/abs/1812.08947 | **no** (proprietary human-outcome logs, binary task) |
| **Evaluating the Promise and Pitfalls of LLMs in Hiring Decisions** (Anzenberg et al., Eightfold.ai) | Preprint (arXiv 2507.02087) | Domain-specific matching model vs foundational LLMs | Proprietary hiring / candidate-job match outcomes | Held-out evaluation on ~10,000 real candidate-job pairs (proprietary) | ROC-AUC **0.85** vs **~0.76–0.77** for LLMs | https://arxiv.org/abs/2507.02087 | **no** (proprietary dataset and different label/model setup) |
| **Emory Competence-Level** (Li et al., EMNLP 2020) | Yes (arXiv 2011.02998) | Competence-level prediction & resume–JD matching for Clinical Research Coordinators | Expert labels (inter-annotator $\kappa = 0.61$) | Domain-specific CRC dataset split | **79.2%** accuracy on Task 2 resume–JD matching | https://arxiv.org/abs/2011.02998 | **no** (domain-specific CRC expert labels, not C5) |
| **ResumeAtlas** (arXiv 2406.18125) | Preprint (arXiv 2406.18125) | Single-resume occupation category classification (13,389 resumes) | Occupation category of a single resume | Stratified single-resume split | **92%** top-1 category accuracy | https://arxiv.org/abs/2406.18125 | **no** (single-resume category classification, not pairwise fit) |
| **AI Security / Human-Agreement Study** (arXiv 2512.20164) | Preprint (arXiv 2512.20164) | Human annotator agreement & adversarial LLM resume screening | Human-annotated screening labels | 61-pair human annotation subset | Cohen's $\kappa =$ **0.122** (3-class) / **0.167** (binary) on **61** pairs | https://arxiv.org/abs/2512.20164 | **no** (human agreement baseline on 61 pairs, not a classifier) |
| **Measuring Validity in LLM-based Resume Screening** (Castleman & Shen) | Preprint (arXiv 2602.18550) | Criterion/discriminant validity & leakage audit | Controlled resume–JD pairs | Leakage ablation (`0.2348 -> 0.9076 -> 1.0` — `not verified` directly from paper body) | Validity & leakage ablation (`not verified`) | https://arxiv.org/abs/2602.18550 | **no** (controlled perturbation audit; also notes lack of standardized public PJF datasets — ConFit statement `not verified` directly) |

---

## Positioning Relative to Comparable Entries

- **Versus CareerLens (S1 Cold-Resume on C5):** Under resume-level grouping on C5, our canonical J1 5-fold LightGBM (`T2 Dense`) achieves **66.03%** 3-class accuracy (95% CI `[63.75%, 68.37%]`; OOF pooled `66.50%` `[64.35%, 68.60%]`, Macro-F1 `0.6385`), overlapping CareerLens's **63.60%** accuracy / **0.63** Macro-F1 on its 1,011-pair held-out resume-grouped split within confidence bounds.
- **Versus Official-Split / Cold-JD Models (S2):** On C5 under Cold-JD evaluation (S2), our canonical J1 LightGBM achieves **55.45%** accuracy (`[53.36%, 57.89%]`, Macro-AUC `0.7267`), whereas un-grouped or official C5 splits leak `66.16%` of test resumes into training (`reports/c5_verification_results.json`), preventing direct comparison with models evaluated on un-grouped splits.
- **Versus EviMatch (S3 Double-Cold):** Our canonical J1 20-seed S3 LightGBM achieves **51.15%** accuracy (`[39.21%, 63.38%]`) and **0.3751** Macro-F1 (pooled 20-seed Macro-F1 `0.3814` `[0.3620, 0.3992]`). Because EviMatch's README figures (`0.47` vs `0.41` / `0.42`) could not be verified directly from the repository, protocol equivalence remains unconfirmed.
