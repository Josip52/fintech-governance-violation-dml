# FinTech Adoption, Internal Governance & Corporate Violation Risk

A reproducible causal machine learning and annual report NLP pipeline investigating whether corporate FinTech adoption mitigates or amplifies next-period regulatory violation and exchange inquiry risk across Chinese A-share non-financial listed companies (2012–2025).

> **Reproducibility & Compliance:** All tables, diagnostics, and publication-grade figures are generated automatically from Python scripts with fixed `seed = 42`. No proprietary databases or raw large `.parquet` archives are redistributed; full public API endpoints and construction rules are documented in [`DATA_SOURCES.md`](DATA_SOURCES.md).

---

## Core Empirical Findings

1. **Risk Amplification via Causal ML:** Across a stratified panel of **446 non-financial A-share firms (4,301 firm-years; 99.03% annual report PDF match)**, a `+1 SD` increase in FinTech adoption intensity raises next-period regulatory violation or exchange inquiry probability by **+4.25 percentage points** (+16.15% of the 26.34% sample mean; LightGBM baseline `+2.95 pp***`, 95% CI `[+1.33, +4.57]`, *p* = 0.0004). Results remain consistent across Random Forest (`+2.47 pp***`), Lasso (`+3.37 pp***`), zero-leakage in-fold TF-IDF+SVD (`+2.07 pp***`), leave-own-province-out peer IV **PLIV** (`F = 110.65`, Anderson-Rubin robust), and temporal placebo checks.
2. **Mechanism & Bivariate Probit Decomposition:** Two-step mechanism tests (avoiding bad-control bias) show FinTech expansion neither curbs discretionary accruals (`|DA| ≈ 0`) nor upgrades internal control indices; risk amplification is driven by **ex-ante misconduct propensity** (`+5.39 pp` APE, *p* = 0.0012), MD&A technical complexity (`+2.98 pp***`), and non-substantive concept hype (`+3.05 pp**`). Conversely, proactive technology risk disclosure in Risk Factors sections significantly reduces next-period inquiry risk (`-2.97 pp**`).
3. **Heterogeneity (R-Learner CATE & 1,000× Cluster Bootstrap):** Risk amplification concentrates strictly in **non-high-tech firms** (`+3.73 pp***`, mean CATE `+0.0383`) versus non-significant effects in high-tech firms (`+1.28 pp`, mean CATE `+0.0150`; firm-clustered interaction *p* = 0.0112, 1,000× bootstrap *p* = 0.0160, BLP interaction `-4.48 pp***`).
4. **Exogenous Policy Boundary (126-City Stacked DID):** In contrast to uncoordinated corporate expansion, **National AI Innovation Pilot Zones** and **PBOC FinTech Regulatory Sandbox** pilots significantly boost firm FinTech adoption (`+0.228**` / `+0.267**`) without triggering next-period violation risk increases under city-clustered DML-DID, TWFE-DID, and clean-cohort Stacked DID.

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
│   └── 07_compile_docx_pdf.py         # Automated Word/PDF manuscript compilation
├── outputs/
│   ├── tables/                        # Exported empirical tables (CSV / Markdown / LaTeX)
│   └── figures/                       # Publication-ready figures (PNG / PDF / SVG)
└── paper/
    ├── manuscript.md                  # Full working paper (Markdown, Chinese)
    ├── manuscript.pdf                 # Compiled working paper (PDF)
    └── manuscript.docx                # Compiled working paper (Word)
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Run full end-to-end pipeline (fetches public data, builds features, exports all tables & figures)
python code/00_master.py
```

Core libraries: `doubleml`, `lightgbm`, `scikit-learn`, `statsmodels`, `linearmodels`, `scipy`, `pandas`, `numpy`, `pyarrow`, `PyMuPDF`, `matplotlib`, `seaborn`.

### Script-to-Output Mapping

| Manuscript Table / Figure | Generating Script(s) | Output Artefact(s) |
| :--- | :--- | :--- |
| Table 2-1 (Sample Funnel) | `code/01_fetch_and_clean_data.py` | `sample_funnel.json`, `sample_representativeness_final.json` |
| Table 3-1 (Descriptive Stats) | `code/03_doubleml_baseline.py`, `code/06_export_tables_figures.py` | `outputs/tables/Table1_descriptive_stats.{csv,md,tex}` |
| Fig 3-1 (Annual Trends) | `code/06_export_tables_figures.py` | `outputs/figures/fig1_fintech_violation_trends.*` |
| Table 3-2 & Fig 3-2 (Baseline DML) | `code/03_doubleml_baseline.py`, `code/06_export_tables_figures.py` | `Table2_baseline_dml_twfe.*`, `fig2_baseline_coef_comparison.*` |
| Table 3-3 & Fig 3-3 (Mechanisms & Probit) | `code/04_mechanism_heterogeneity.py`, `code/06_export_tables_figures.py` | `Table3_mechanisms.*`, `fig3_mechanism_comparison.*` |
| Table 3-4 & Fig 3-4 (Heterogeneity & CATE) | `code/04_mechanism_heterogeneity.py`, `code/06_export_tables_figures.py` | `Table4_heterogeneity_cate.*`, `fig4_heterogeneity_cate.*` |
| Table 3-5 & Fig 3-5 (PLIV & Stacked DID) | `code/05_robustness_pliv.py`, `code/06_export_tables_figures.py` | `Table5a_*`, `Table5c_*`, `Table5d_*`, `fig6_biprobit_policy_did.*` |
| Table 3-6 (Robustness & Placebo) | `code/05_robustness_pliv.py`, `code/06_export_tables_figures.py` | `Table5b_robustness_results.csv`, `fig5_robustness_pliv.*` |

Full Chinese working paper: [`paper/manuscript.pdf`](paper/manuscript.pdf) | [`paper/manuscript.md`](paper/manuscript.md) | Data documentation: [`DATA_SOURCES.md`](DATA_SOURCES.md).
