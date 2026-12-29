# FinTech Adoption, Internal Governance & Corporate Violation Risk

A reproducible causal machine learning and annual report NLP pipeline investigating whether broad corporate FinTech and digital-technology disclosure mitigates or amplifies next-period regulatory violation and exchange inquiry risk across Chinese A-share non-financial listed companies (2012–2025).

> **Reproducibility & Compliance:** All tables, diagnostics, and publication-grade figures are generated automatically from Python scripts with fixed `seed = 42`. No proprietary databases or raw large `.parquet` archives are redistributed; full public API endpoints, 2026 event cutoff dates (`2026-12-04` sanctions / `2026-11-27` inquiries), and construction rules are documented in [`DATA_SOURCES.md`](DATA_SOURCES.md).

---

## Core Empirical Findings

1. **Risk Amplification via Causal ML:** Across a stratified panel of **446 non-financial A-share firms (4,301 firm-years, ~8.7% of comparable non-financial A-shares; 99.03% Table 2-1 annual report PDF match)**, a `+1 SD` increase in broad 76-term FinTech/digital-technology disclosure intensity raises next-period regulatory violation or exchange inquiry probability by **+4.25 percentage points** (+16.15% of the 26.34% sample mean; LightGBM baseline `+2.95 pp***`, 95% CI `[+1.33, +4.57]`, *p* = 0.0004). Results remain directionally consistent across Random Forest (`+2.47 pp***`), Lasso (`+3.37 pp***`), **zero-leakage in-fold TF-IDF+SVD** (`+2.07 pp***`, `+2.98 pp` per SD / 11.33% of mean), excluding static governance controls (`+3.06 pp***`), Mundlak CRE (`+2.60 pp***`), lagged `t−1` SVD-20 (`+2.87 pp***`), auxiliary leave-own-province-out peer **PLIV** (`F = 110.65`, Anderson-Rubin robust), and temporal placebo checks (including controlling for `D_t`: `−1.12 pp`, *p* = 0.2824).
2. **Mechanism Calibration & Exploratory Bivariate Probit Decomposition:** Two-step mechanism tests (avoiding bad-control bias) show FinTech disclosure neither curbs discretionary accruals (`|DA| ≈ 0`) nor upgrades internal control indices (`IC_Index`: `−0.0136`, *p* = 0.2936; time-varying `IC_Index_TV`: `−0.0166`, *p* = 0.2411). The apparent Hadlock-Pierce `SA` reduction (`−0.0174**`) disappears completely once `FirmAge` is controlled (`+0.0007`, *p* = 0.4028, `R²_l = 0.9858`). Risk amplification appears in both MD&A substantive disclosure (`+2.98 pp***`, `+4.02 pp` per SD) and non-substantive hype gap (`+3.05 pp**`, `+1.80 pp` per SD); proactive risk-factor disclosure (`D_risk`) is negatively associated **only** with next-period annual report inquiries (`−2.97 pp**`), not total violations (`−1.69 pp`, *p* = 0.3085) or formal sanctions (`+0.74 pp`, *p* = 0.6143). Exploratory partial-observability Bivariate Probit decomposition points to higher ex-ante misconduct propensity on formal sanctions (`+5.39 pp` APE, *p* = 0.0012).
3. **Heterogeneity (R-Learner CATE & 1,000× Cluster Bootstrap):** Marginal heterogeneity at the 10% BH-FDR threshold concentrates in **non-high-tech firms** (`+3.73 pp***`, mean CATE `+0.0382`) versus non-significant effects in high-tech firms (`+1.28 pp`, mean CATE `+0.0150`; pooled residual interaction `−0.0422`, *p* = 0.0112, 1,000× bootstrap *p* = 0.0160, FDR *q* = 0.0672; BLP interaction `−0.0448***`, *q* = 0.0704), while the disjoint two-sample Wald difference is `−0.0245` (*p* = 0.1649). Ownership, size, region, regulatory cycle, and internal control splits show no significant differentiation.
4. **Exogenous Policy Pilots (Low-Power Null, 126-City Clustering):** **National AI Innovation Pilot Zones** and **PBOC FinTech Regulatory Sandbox** pilots significantly boost firm technology disclosure (`+0.228**` / `+0.267**`). Reduced-form violation estimates hover near zero (slightly negative in DML-DID, slightly positive in TWFE/Stacked DID), with 80%-power minimum detectable effects (**MDE**) of **5.90–11.12 pp**—far above the implied baseline-slope reduced-form effects of `0.47–0.89 pp`—so current city-clustered data cannot rule out effects comparable to the baseline.

---

## Visual Diagnostics

| Baseline DML vs. Econometric Benchmarks | Heterogeneity & R-Learner CATE Distribution |
| :---: | :---: |
| ![Baseline Coefficient Comparison](outputs/figures/fig2_baseline_coef_comparison.png) | ![Heterogeneity and CATE](outputs/figures/fig4_heterogeneity_cate.png) |

---

## Repository Structure

```text
.
├── README.md                          # Overview, results, quick start & script-to-table map
├── DATA_SOURCES.md                    # Public API endpoints, cleaning rules & sample funnel
├── requirements.txt                   # Python dependencies
├── code/
│   ├── 00_master.py                   # Single-command end-to-end reproduction runner
│   ├── dml_utils.py                   # Shared DoubleML PLR/PLIV, Anderson-Rubin CI & benchmarks
│   ├── 01_fetch_and_clean_data.py     # Public data fetching, cleaning & representativeness checks
│   ├── 02_build_fintech_text_index.py # 5-dim lexicon, section splitting, Big4 audit & TF-IDF+SVD
│   ├── 03_doubleml_baseline.py        # Descriptive stats (Table 3-1) & baseline DML (Table 3-2)
│   ├── 04_mechanism_heterogeneity.py  # 2-step mechanisms, Bivariate Probit, BLP & R-Learner CATE
│   ├── 05_robustness_pliv.py          # Peer-IV PLIV, 126-city Stacked DID & robustness battery
│   ├── 06_export_tables_figures.py    # Automated CSV/MD/TeX tables & 600-DPI figures
│   ├── 07_compile_docx_pdf.py         # Automated SWUFE Word/PDF manuscript compilation
│   └── 08_p1_diagnostics.py           # Supplemental diagnostics (CRE, lag SVD, IC_TV, SA FirmAge, MDE)
├── outputs/
│   ├── tables/                        # Exported empirical tables (CSV / MD / LaTeX / JSON)
│   └── figures/                       # Publication-ready figures (PNG / PDF / SVG)
└── paper/
    ├── manuscript.md                  # Full working paper (Markdown, Chinese)
    ├── manuscript.pdf                 # Compiled working paper (PDF, 42 pages)
    ├── manuscript.docx                # Compiled working paper (Word)
    └── sections/                      # Section-by-section Markdown parity files
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Run full end-to-end pipeline (fetches public data, builds features, exports all tables & figures)
python code/00_master.py

# 3. Run P1 supplemental diagnostics (CRE, lagged SVD, IC_Index_TV, SA+FirmAge, placebo, MDE)
python code/08_p1_diagnostics.py
```

Core libraries: `doubleml`, `lightgbm`, `scikit-learn`, `statsmodels`, `linearmodels`, `scipy`, `pandas`, `numpy`, `pyarrow`, `PyMuPDF`, `matplotlib`, `seaborn`.

### Script-to-Output Mapping

| Manuscript Table / Figure | Generating Script(s) | Output Artefact(s) |
| :--- | :--- | :--- |
| Table 2-1 (Sample Funnel) | `code/01_fetch_and_clean_data.py` | `sample_funnel.json`, `sample_representativeness_final.json` |
| Table 3-1 (Descriptive Stats) | `code/03_doubleml_baseline.py`, `code/06_export_tables_figures.py` | `outputs/tables/Table1_descriptive_stats.{csv,md,tex}` |
| Fig 3-1 (Annual Trends) | `code/06_export_tables_figures.py` | `outputs/figures/fig1_fintech_violation_trends.*` |
| Table 3-2 & Fig 3-2 (Baseline DML) | `code/03_doubleml_baseline.py`, `code/06_export_tables_figures.py` | `Table2_baseline_dml_twfe.*`, `fig2_baseline_coef_comparison.*` |
| Table 3-3 & Fig 3-3 (Mechanisms & Probit) | `code/04_mechanism_heterogeneity.py`, `code/08_p1_diagnostics.py`, `code/06_export_tables_figures.py` | `Table3_mechanisms.*`, `p1_supplemental_diagnostics.json`, `fig3_mechanism_comparison.*` |
| Table 3-4 & Fig 3-4 (Heterogeneity & CATE) | `code/04_mechanism_heterogeneity.py`, `code/06_export_tables_figures.py` | `Table4_heterogeneity_cate.*`, `fig4_heterogeneity_cate.*` |
| Table 3-5 & Fig 3-5 (PLIV & Stacked DID) | `code/05_robustness_pliv.py`, `code/08_p1_diagnostics.py`, `code/06_export_tables_figures.py` | `Table5a_*`, `Table5c_*`, `Table5d_*`, `fig6_biprobit_policy_did.*` |
| Table 3-6 (Robustness & Placebo) | `code/05_robustness_pliv.py`, `code/08_p1_diagnostics.py`, `code/06_export_tables_figures.py` | `Table5b_robustness_results.csv`, `p1_supplemental_diagnostics.json`, `fig5_robustness_pliv.*` |

Full Chinese working paper: [`paper/manuscript.pdf`](paper/manuscript.pdf) | [`paper/manuscript.md`](paper/manuscript.md) | Data documentation: [`DATA_SOURCES.md`](DATA_SOURCES.md).
