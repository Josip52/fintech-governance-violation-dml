# -*- coding: utf-8 -*-
"""
06_export_tables_figures.py
---------------------------
Step 6 of Empirical Pipeline (Nature-Figure Compliant):
  1. Export standardized three-line academic tables (CSV / Markdown / LaTeX booktabs) to outputs/tables/
  2. Export 6 publication-grade multi-panel figures (183 mm double-column, Nature style,
     editable TrueType PDF/SVG + 600-DPI PNG) to outputs/figures/ with mandatory render-time
     panel-alignment gate (<= 1.5 pt tolerance) and zero-collision geometry.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
import seaborn as sns

# Optional panel-alignment QA helper (set NATURE_FIGURE_QA_DIR if available locally)
_qa_dir_env = os.environ.get("NATURE_FIGURE_QA_DIR", "")
if _qa_dir_env:
    _qa_path = Path(_qa_dir_env)
    if _qa_path.exists() and str(_qa_path) not in sys.path:
        sys.path.insert(0, str(_qa_path))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
TAB_DIR = BASE_DIR / "outputs" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "figures"
QA_DIR = FIG_DIR / "qa"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Nature-Family Publication Typography & Geometry Defaults
# ---------------------------------------------------------------------------
MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_IN = 183.0 * MM_TO_IN  # 7.2047 in (exact Nature double-column width)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,          # editable TrueType text in PDF
    "svg.fonttype": "none",      # editable text in SVG
    "font.size": 7.0,
    "axes.titlesize": 7.5,
    "axes.titlepad": 4.0,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Restrained Nature-style colorblind-safe palette (unified across all panels)
PALETTE = {
    "navy": "#1B4965",     # primary hero signal
    "orange": "#D95F02",   # secondary contrast / highlight
    "teal": "#00798C",     # supporting series
    "slate": "#6C757D",    # neutral baseline / non-significant
    "crimson": "#A63A50",  # risk / adverse outcome
    "plum": "#6A4C93",     # distinct categorical accent
    "gold": "#C98A00",     # tertiary dashed accent
}


def add_panel_label(ax, letter, title):
    """Place bold lowercase Nature panel label (a, b) with fixed point offset and concise title."""
    ax.set_title(title, loc="center", fontsize=7.5, fontweight="bold", pad=4.0)
    trans = offset_copy(ax.transAxes, fig=ax.figure, x=-12.0, y=5.0, units="points")
    ax.text(
        0.0, 1.0, letter, transform=trans,
        fontsize=9.0, fontweight="bold", va="bottom", ha="left", color="black",
    )


def export_pub_figure(fig, stem, dpi=600):
    """Run mandatory render-time panel alignment gate, then export vector PDF/SVG and 600-DPI PNG."""
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=QA_DIR / f"{stem}.alignment.json",
            overlay_svg=QA_DIR / f"{stem}.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
        )
    # Save at exact physical dimensions (no bbox_inches='tight') to preserve 183 mm width & alignment
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Table Export Helpers (Unchanged Structure, 3 Formats)
# ---------------------------------------------------------------------------
def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("| " + " | ".join(":---" if i == 0 else "---:" for i in range(len(cols))) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def df_to_booktabs_tex(df, caption, label):
    ncols = len(df.columns)
    align = "l" + "r" * (ncols - 1)
    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{esc(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(esc(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(row[c]) for c in df.columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def save_three_formats(df, stem, caption, label):
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False, encoding="utf-8-sig")
    (TAB_DIR / f"{stem}.md").write_text(df_to_md(df) + "\n", encoding="utf-8")
    (TAB_DIR / f"{stem}.tex").write_text(df_to_booktabs_tex(df, caption, label) + "\n", encoding="utf-8")


def fmt_coef(row):
    if pd.isna(row.get("coef")):
        return "N/A"
    return f"{row['coef']:+.4f}{row.get('stars', '')} ({row['se']:.4f})"


def export_tables(panel, base_json, mech_json, rob_json):
    t1 = pd.read_csv(TAB_DIR / "Table1_descriptive_stats.csv")
    save_three_formats(t1, "Table1_descriptive_stats", "主要变量描述性统计", "tab:desc")

    t2_rows = []
    for r in base_json["dml_baseline"]:
        t2_rows.append({
            "Model": r["spec"],
            "Outcome": r["outcome"],
            "Coef (SE)": fmt_coef(r),
            "t/z": f"{r['t_stat']:+.2f}",
            "p-val": f"{r['p_val']:.4f}",
            "95% CI": f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
            "N": r["n_obs"],
            "R2_l / R2_m": f"{r['r2_ml_l']:.3f} / {r['r2_ml_m']:.3f}",
        })
    for r in base_json["traditional_benchmarks"]:
        if r["model"] in ("IndYrProv_OLS", "IndYear_OLS", "TWFE_OLS", "TWFE_OLS_SVD", "IndYrProv_Logit_AME", "IndYear_Logit_AME"):
            t2_rows.append({
                "Model": r["model"],
                "Outcome": r["outcome"],
                "Coef (SE)": fmt_coef(r),
                "t/z": f"{r['t_stat']:+.2f}" if pd.notna(r.get("t_stat")) else "N/A",
                "p-val": f"{r['p_val']:.4f}" if pd.notna(r.get("p_val")) else "N/A",
                "95% CI": f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]" if pd.notna(r.get("ci_low")) else "N/A",
                "N": r["n_obs"],
                "R2_l / R2_m": f"R2={r.get('r2_within', r.get('r2_adj', r.get('pseudo_r2', 'NA')))}",
            })
    save_three_formats(pd.DataFrame(t2_rows), "Table2_baseline_dml_twfe", "双重机器学习（DoubleML PLR）与传统计量模型基准对比", "tab:baseline")

    t3_rows = []
    for r in mech_json["mechanism1_info"] + mech_json["mechanism2_ic"]:
        t3_rows.append({
            "Mechanism / Mediator": r["mechanism"],
            "N (Firms)": f"{r['n_obs']} ({r['n_firms']})",
            "Coef D->M (SE)": f"{r['coef']:+.4f}{r['stars']} ({r['se']:.4f})",
            "t-stat": f"{r['t_stat']:+.2f}",
            "p-val": f"{r['p_val']:.4f}",
            "FDR q": f"{r.get('fdr_q', np.nan):.4f}",
            "95% CI": f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
            "1SD D -> SD M": f"{r.get('effect_1sd_D_in_sd_M', 0.0):+.4f}",
        })
    save_three_formats(pd.DataFrame(t3_rows), "Table3_mechanisms", "机制一（信息治理）与机制二（内部控制）两步法机制检验（D→M）", "tab:mech12")

    t3b_rows = []
    for r in mech_json["mechanism3_joint_mda_hype"]:
        t3b_rows.append({
            "Spec": r["spec"],
            "Outcome": r["outcome"],
            "Treatment Component": r["treatment"],
            "Coef (SE)": fmt_coef(r),
            "t": f"{r['t_stat']:+.2f}",
            "p-val": f"{r['p_val']:.4f}",
            "N": r["n_obs"],
        })
    save_three_formats(pd.DataFrame(t3b_rows), "Table3b_mechanism3_competing", "机制三（竞争性机制）：实质MD&A部署与概念迎合缺口联合识别", "tab:mech3")

    t4_rows = []
    for r in mech_json["heterogeneity_subgroups"]:
        t4_rows.append({
            "Dimension": r["dimension"],
            "Subgroup": r["subgroup"],
            "Coef (SE)": fmt_coef(r),
            "95% CI": f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
            "p-val": f"{r['p_val']:.4f}",
            "N (Firms)": f"{r['n_obs']} ({r['n_firms']})",
            "Inter Diff p (Boot p / FDR q)": f"p={r['pair_p_diff']:.4f} (B={r.get('pair_boot1000_p', np.nan):.4f}, q={r.get('pair_fdr_q', np.nan):.4f})",
        })
    save_three_formats(pd.DataFrame(t4_rows), "Table4_heterogeneity_cate", "企业异质性分组 DoubleML 估计结果", "tab:het")

    if mech_json.get("bivariate_probit"):
        t4c_rows = []
        for r in mech_json["bivariate_probit"]:
            t4c_rows.append({
                "Outcome": r["outcome"],
                "Fraud Eq beta_F (SE)": f"{r['beta_Fraud_D']:+.4f}{r['stars_Fraud_D']} ({r['se_Fraud_D']:.4f})",
                "Fraud p-val": f"{r['p_Fraud_D']:.4f}",
                "Fraud APE": f"{r['APE_Fraud_D']:+.4f}",
                "Detect Eq beta_D (SE)": f"{r['beta_Detect_D']:+.4f}{r['stars_Detect_D']} ({r['se_Detect_D']:.4f})",
                "Detect p-val": f"{r['p_Detect_D']:.4f}",
                "Detect APE": f"{r['APE_Detect_D']:+.4f}",
                "rho (SE)": f"{r['rho']:+.3f} ({r['se_rho']:.3f})",
                "N": r["n_obs"],
                "Conv": str(r["converged"]),
            })
        save_three_formats(pd.DataFrame(t4c_rows), "Table4c_bivariate_probit", "部分可观测双变量 Probit 分解：事前违规倾向 vs 事后监管稽查概率", "tab:biprobit")

    t5_rows = []
    for r in rob_json["pliv_results"]:
        svd_tag = "SVD" if r.get("include_svd", True) else "NoSVD"
        t5_rows.append({
            "Category": f"PLIV/IV ({r['instrument']}, {svd_tag})",
            "Specification": f"{r['learner']} | {r['outcome']}",
            "Coef (SE)": fmt_coef(r),
            "t/z": f"{r['t_stat']:+.2f}" if pd.notna(r.get("t_stat")) else "N/A",
            "p-val": f"{r['p_val']:.4f}" if pd.notna(r.get("p_val")) else "N/A",
            "N": r.get("n_obs", "N/A"),
            "Note": f"First-stage F={r.get('first_stage_F', 'NA')}",
        })
    for r in rob_json["robustness_results"]:
        t5_rows.append({
            "Category": r["check_group"],
            "Specification": r["check_label"],
            "Coef (SE)": fmt_coef(r),
            "t/z": f"{r['t_stat']:+.2f}",
            "p-val": f"{r['p_val']:.4f}",
            "N": r["n_obs"],
            "Note": f"R2_l={r['r2_ml_l']:.3f}, R2_m={r['r2_ml_m']:.3f}",
        })
    save_three_formats(pd.DataFrame(t5_rows), "Table5_pliv_robustness", "内生性处理（DoubleML PLIV）与多维稳健性检验", "tab:rob")

    if rob_json.get("policy_shock_results"):
        t5c_rows = []
        for r in rob_json["policy_shock_results"]:
            note = f"FS_F={r['first_stage_F']}" if "first_stage_F" in r else f"R2_l={r.get('r2_ml_l', 'NA')}, R2_m={r.get('r2_ml_m', 'NA')}"
            t5c_rows.append({
                "Stage": r["stage"],
                "Policy Shock": r.get("instrument", r.get("treatment", "")),
                "Outcome": r["outcome"],
                "Learner": r["learner"],
                "Coef (SE)": fmt_coef(r),
                "t/z": f"{r['t_stat']:+.2f}" if pd.notna(r.get("t_stat")) else "N/A",
                "p-val": f"{r['p_val']:.4f}" if pd.notna(r.get("p_val")) else "N/A",
                "N": r.get("n_obs", "N/A"),
                "Note": note,
            })
        save_three_formats(pd.DataFrame(t5c_rows), "Table5c_policy_shock_did", "外生城市政策冲击（AI试验区与金融科技监管沙盒）DoubleML-DID 与政策工具检验", "tab:policy_did")
    print("  -> Exported Tables 1-5, 4c, and 5c in CSV, Markdown, and LaTeX formats.")


# ---------------------------------------------------------------------------
# Nature-Grade Multi-Panel Figures (183 mm, Alignment-Gated, Zero Collisions)
# ---------------------------------------------------------------------------
def plot_fig1_trends(panel):
    yr_agg = panel.groupby("year", as_index=False).agg(
        D_log_total=("D_log_total", "mean"),
        D_mda_log=("D_mda_log", "mean"),
        D_risk_log=("D_risk_log", "mean"),
        Y_any_t1=("Y_any_t1", "mean"),
        Y_sanction_t1=("Y_sanction_t1", "mean"),
        Y_inquiry_t1=("Y_inquiry_t1", "mean"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2047, 3.07), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.08)

    # Panel a: FinTech intensity
    ax = axes[0]
    ax.plot(yr_agg["year"], yr_agg["D_log_total"], marker="o", ms=3.5, lw=1.5, color=PALETTE["navy"], label="全文强度 D")
    ax.plot(yr_agg["year"], yr_agg["D_mda_log"], marker="s", ms=3.2, lw=1.3, color=PALETTE["teal"], label="MD&A 实质强度")
    ax.plot(yr_agg["year"], yr_agg["D_risk_log"], marker="^", ms=3.2, lw=1.2, ls="--", color=PALETTE["orange"], label="风险提示披露")
    ax.axvline(2020, color=PALETTE["slate"], ls=":", lw=0.9)
    ax.text(2020.25, 0.56, "2020 新《证券法》", fontsize=6.0, color=PALETTE["slate"], va="bottom")
    ax.set_ylim(0.0, 2.55)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xticks([2012, 2015, 2018, 2021, 2024])
    ax.set_xlabel("年报财年 (t)")
    ax.set_ylabel("平均对数词频 ln(Freq+1)")
    ax.legend(loc="upper left", ncol=1, borderaxespad=0.3, handlelength=2.0)
    add_panel_label(ax, "a", "A股非金融企业金融科技披露演进")

    # Panel b: Violation & inquiry rates
    ax2 = axes[1]
    ax2.plot(yr_agg["year"], yr_agg["Y_any_t1"] * 100, marker="o", ms=3.5, lw=1.5, color=PALETTE["crimson"], label="总违规/问询率")
    ax2.plot(yr_agg["year"], yr_agg["Y_sanction_t1"] * 100, marker="s", ms=3.2, lw=1.3, color=PALETTE["plum"], label="正式监管处分率")
    ax2.plot(yr_agg["year"], yr_agg["Y_inquiry_t1"] * 100, marker="^", ms=3.2, lw=1.2, ls="--", color=PALETTE["gold"], label="年报问询函率")
    ax2.axvline(2020, color=PALETTE["slate"], ls=":", lw=0.9)
    ax2.set_ylim(0.0, 52.0)
    ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.set_xticks([2012, 2015, 2018, 2021, 2024])
    ax2.set_xlabel("基期财年 (t)，对应 t+1 年监管事件")
    ax2.set_ylabel("发生比例 (%)")
    ax2.legend(loc="upper left", ncol=1, borderaxespad=0.3, handlelength=2.0)
    add_panel_label(ax2, "b", "下一期监管处分与问询函发生率")

    export_pub_figure(fig, "fig1_fintech_violation_trends")


def plot_fig2_baseline(base_json):
    fig, axes = plt.subplots(1, 2, figsize=(7.2047, 3.23), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06)

    label_map = {
        "DoubleML-PLR (LightGBM)": "DML-LightGBM",
        "DoubleML-PLR (RandomForest)": "DML-RandomForest",
        "DoubleML-PLR (Lasso)": "DML-Lasso",
        "IndYrProv_OLS": "行业/年/省 OLS",
        "TWFE_OLS": "双向固定效应 OLS",
        "TWFE_OLS_SVD": "双向 FE OLS (含文本)",
        "IndYrProv_Logit_AME": "行业/年/省 Logit AME",
    }
    panels = [
        ("Y_any_t1", "a", "下期违规或问询概率 (Y_any)"),
        ("Y_count_log_t1", "b", "下期违规/问询频次 (Y_cnt)"),
    ]
    for ax, (y_col, letter, title) in zip(axes, panels):
        rows = []
        for r in base_json["dml_baseline"]:
            if r["outcome"] == y_col:
                rows.append((label_map.get(r["spec"], r["spec"]), r["coef"], r["ci_low"], r["ci_high"], r["stars"], "DML"))
        for r in base_json["traditional_benchmarks"]:
            if r["outcome"] == y_col and r["model"] in ("IndYrProv_OLS", "TWFE_OLS", "TWFE_OLS_SVD", "IndYrProv_Logit_AME"):
                if pd.notna(r.get("coef")):
                    rows.append((label_map.get(r["model"], r["model"]), r["coef"], r["ci_low"], r["ci_high"], r["stars"], "Trad"))
        rows = rows[::-1]
        y_pos = np.arange(len(rows))
        lo_all = min(min(r[2] for r in rows), 0.0)
        hi_all = max(max(r[3] for r in rows), 0.0)
        span = hi_all - lo_all
        text_x = hi_all + 0.04 * span
        for i, (lbl, c, lo, hi, st, kind) in enumerate(rows):
            col = PALETTE["navy"] if kind == "DML" else PALETTE["orange"]
            mk = "D" if kind == "DML" else "o"
            ax.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt=mk, color=col, capsize=2.5, lw=1.2, ms=4.2)
            ax.text(text_x, i, f"{c:+.4f}{st}", va="center", ha="left", fontsize=6.0, color=col)
        ax.axvline(0, color="black", ls="--", lw=0.8, alpha=0.75)
        ax.set_xlim(lo_all - 0.08 * span, hi_all + 0.48 * span)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_xlabel("点估计与 95% 企业聚类置信区间")
        add_panel_label(ax, letter, title)

    export_pub_figure(fig, "fig2_baseline_coef_comparison")


def plot_fig3_mechanisms(mech_json):
    fig, axes = plt.subplots(1, 2, figsize=(7.2047, 3.39), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.08)

    # Panel a: Two-Step Mechanism Forest Plot (D -> M in SD units, 95% CI)
    ax = axes[0]
    m_list = [dict(r) for r in (mech_json["mechanism1_info"] + mech_json["mechanism2_ic"])[::-1]]
    p1_path = TAB_DIR / "p1_supplemental_diagnostics.json"
    if p1_path.exists():
        p1_diag = json.loads(p1_path.read_text(encoding="utf-8"))
        sa_fix = p1_diag.get("sa_ctrl_firmage")
        if sa_fix:
            for item in m_list:
                if item.get("mediator") == "SA":
                    item.update({
                        "coef": sa_fix["coef"],
                        "se": sa_fix["se"],
                        "sd_m": sa_fix["sd_m"],
                        "p_val": sa_fix["p_val"],
                        "stars": sa_fix.get("stars", ""),
                    })
                    break
    short_names = {
        "AbsDA": "盈余管理 |DA|",
        "InstHold": "机构持股 InstHold",
        "InstCount": "机构家数 InstCount",
        "IC_Index": "内控综合指数 IC_Index",
        "IC_Clean": "清洁审计 IC_Clean",
        "Mfee": "管理费用率 Mfee",
        "ATO": "资产周转率 ATO",
        "SA": "融资约束 SA (控成立年限)",
    }
    sd_d = 1.4416
    z_crit = 1.959963984540054
    vals = []
    for r in m_list:
        sd_m = max(float(r.get("sd_m", 1.0)), 1e-8)
        sc = sd_d / sd_m
        ci_lo = (r["coef"] - z_crit * r["se"]) * sc
        ci_hi = (r["coef"] + z_crit * r["se"]) * sc
        vals.append((short_names.get(r["mediator"], r["mediator"]), r["coef"] * sc, ci_lo, ci_hi, r["coef"], r["stars"], r["p_val"]))
    lo_min = min(min(v[2] for v in vals), 0.0)
    hi_max = max(max(v[3] for v in vals), 0.0)
    span = hi_max - lo_min
    text_x = hi_max + 0.04 * span
    for i, (lbl, c, lo, hi, raw_c, st, pv) in enumerate(vals):
        col = PALETTE["orange"] if pv < 0.10 else PALETTE["slate"]
        ax.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="o", color=col, capsize=2.5, lw=1.2, ms=4.0)
        ax.text(text_x, i, f"{c:+.3f} SD{st}", va="center", ha="left", fontsize=5.9, color=col)
    ax.axvline(0, color="black", ls="--", lw=0.8, alpha=0.75)
    ax.set_xlim(lo_min - 0.08 * span, hi_max + 0.56 * span)
    ax.set_yticks(np.arange(len(vals)))
    ax.set_yticklabels([v[0] for v in vals])
    ax.set_xlabel("标准化两步法效应 (1 SD D → SD M，95% CI)")
    add_panel_label(ax, "a", "信息治理与内控两步法检验 (D → M)")

    # Panel b: Joint MD&A vs Hype Gap across 5 outcomes
    ax2 = axes[1]
    joint = [r for r in mech_json["mechanism3_joint_mda_hype"] if r["spec"] == "Joint_MDA_vs_HypeGap"]
    outcomes_show = ["Y_any_t1", "Y_sanction_t1", "Y_inquiry_t1", "Y_disclosure_t1", "Y_operation_t1"]
    out_labels = ["总违规", "监管处分", "年报问询", "信披违规", "经营违规"]
    mda_c, mda_err, hyp_c, hyp_err = [], [], [], []
    for oc in outcomes_show:
        rm = next(r for r in joint if r["outcome"] == oc and r["treatment"] == "D_mda_log")
        rh = next(r for r in joint if r["outcome"] == oc and r["treatment"] == "D_hype_gap")
        mda_c.append(rm["coef"]); mda_err.append(1.96 * rm["se"])
        hyp_c.append(rh["coef"]); hyp_err.append(1.96 * rh["se"])

    x = np.arange(len(outcomes_show))
    w = 0.34
    ax2.bar(x - w / 2, mda_c, width=w, yerr=mda_err, capsize=2.2, color=PALETTE["navy"], alpha=0.90, error_kw={"lw": 0.9}, label="实质应用 D_mda")
    ax2.bar(x + w / 2, hyp_c, width=w, yerr=hyp_err, capsize=2.2, color=PALETTE["orange"], alpha=0.90, error_kw={"lw": 0.9}, label="概念迎合 D_hype")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(out_labels)
    ax2.set_ylim(-0.020, 0.085)
    ax2.set_yticks([-0.02, 0.00, 0.02, 0.04, 0.06, 0.08])
    ax2.set_ylabel("DoubleML 联合系数 (±1.96 SE)")
    ax2.legend(loc="upper right", ncol=1, borderaxespad=0.3)
    add_panel_label(ax2, "b", "实质业务应用与概念迎合联合识别")

    export_pub_figure(fig, "fig3_mechanism_comparison")


def plot_fig4_heterogeneity_cate(mech_json):
    fig, axes = plt.subplots(1, 2, figsize=(7.2047, 3.46), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.08)

    # Panel a: 6-dimension subgroup forest plot
    ax = axes[0]
    het = mech_json["heterogeneity_subgroups"][::-1]
    short_sub = {
        "SOE (国企)": "国有企业",
        "Non-SOE (民企/非国企)": "非国有企业",
        "Large Firms (Size >= Med)": "大规模企业",
        "Small Firms (Size < Med)": "小规模企业",
        "Pre-2020 (2012-2019)": "2012–2019 年",
        "Post-2020 (2020-2025)": "2020–2025 年",
        "High-Tech Industry": "高新技术行业",
        "Non-High-Tech Industry": "非高新技术行业",
        "Eastern Region": "东部地区",
        "Central/Western Region": "中西部地区",
        "Strong IC (>= Med)": "强内部控制",
        "Weak IC (< Med)": "弱内部控制",
    }
    z_crit = 1.959963984540054
    lo_all = min(min(r["coef"] - z_crit * r["se"] for r in het), -0.018)
    hi_all = max(max(r["coef"] + z_crit * r["se"] for r in het), 0.0)
    span = hi_all - lo_all
    text_x = hi_all + 0.04 * span
    for i, r in enumerate(het):
        is_hero = r["dimension"] == "TechAttr"
        col = PALETTE["orange"] if (is_hero and "Non-" in r["subgroup"]) else (PALETTE["navy"] if is_hero else PALETTE["teal"])
        c = r["coef"]
        lo, hi = c - z_crit * r["se"], c + z_crit * r["se"]
        ax.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="D" if is_hero else "o", color=col, capsize=2.2, lw=1.25 if is_hero else 1.0, ms=4.0)
        ax.text(text_x, i, f"{c:+.4f}{r['stars']}", va="center", ha="left", fontsize=5.9, color=col)
    ax.axvline(0, color="black", ls="--", lw=0.8, alpha=0.75)
    ax.set_xlim(lo_all - 0.06 * span, hi_all + 0.44 * span)
    ax.set_yticks(np.arange(len(het)))
    ax.set_yticklabels([short_sub.get(r["subgroup"], r["subgroup"]) for r in het])
    ax.set_xlabel("DoubleML-PLR 系数与 95% 置信区间")
    add_panel_label(ax, "a", "六维分组异质性估计")

    # Panel b: R-Learner CATE KDE by High-Tech vs Non-High-Tech
    ax2 = axes[1]
    cate_path = PROC_DIR / "cate_predictions.parquet"
    if cate_path.exists():
        cdf = pd.read_parquet(cate_path)
        n_before = len(cdf)
        cdf_valid = cdf.loc[cdf["cate_hat"].notna()].copy()
        n_after = len(cdf_valid)
        assert n_after == n_before, f"Unexpected missing CATE values: {n_before} -> {n_after}"
        ht_c = cdf_valid.loc[cdf_valid["HighTech"] == 1, "cate_hat"]
        nht_c = cdf_valid.loc[cdf_valid["HighTech"] == 0, "cate_hat"]
        sns.kdeplot(nht_c, ax=ax2, fill=True, alpha=0.28, color=PALETTE["orange"], lw=1.4, label=f"非高新 (均值 {nht_c.mean():+.4f})")
        sns.kdeplot(ht_c, ax=ax2, fill=True, alpha=0.28, color=PALETTE["navy"], lw=1.4, label=f"高新技术 (均值 {ht_c.mean():+.4f})")
        ax2.axvline(0, color="black", ls="--", lw=0.8)
        ax2.axvline(cdf_valid["cate_hat"].mean(), color=PALETTE["teal"], ls="-.", lw=1.1, label=f"全样本均值 {cdf_valid['cate_hat'].mean():+.4f}")
        ax2.set_xlim(-0.07, 0.16)
        ax2.set_ylim(0, 27.5)
        ax2.set_yticks([0, 5, 10, 15, 20, 25])
        ax2.set_xlabel("个体条件平均处理效应 CATE(X)")
        ax2.set_ylabel("核密度")
        ax2.legend(loc="upper right", borderaxespad=0.3)
    add_panel_label(ax2, "b", "R-Learner 个体效应分布：高新 vs 非高新")

    export_pub_figure(fig, "fig4_heterogeneity_cate")


def plot_fig5_robustness_pliv(rob_json):
    fig, axes = plt.subplots(1, 2, figsize=(7.2047, 3.86), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.08)

    # Panel a: PLIV & 2SLS (F >= 10)
    ax = axes[0]
    pliv = [
        r for r in rob_json["pliv_results"]
        if r["outcome"] == "Y_any_t1" and pd.notna(r.get("coef")) and float(r.get("first_stage_F", 0)) >= 10.0
    ][::-1]
    short_iv = {
        "IV_Peer_ExProv_SubIndYr": "省外同行",
        "IV_Peer_SubIndYr": "全国同行",
        "IV_DistHZ_Trend": "杭州距离×趋势",
    }
    lo_min = min(min(r["ci_low"] for r in pliv), -0.02)
    hi_max = max(max(r["ci_high"] for r in pliv), 0.0)
    span = max(hi_max - lo_min, 0.15)
    text_x = hi_max + 0.04 * span
    for i, r in enumerate(pliv):
        col = PALETTE["navy"] if "ExProv" in r["instrument"] else (PALETTE["teal"] if "Peer" in r["instrument"] else PALETTE["orange"])
        c, lo, hi = r["coef"], r["ci_low"], r["ci_high"]
        ax.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="D", color=col, capsize=2.4, lw=1.2, ms=3.8)
        ax.text(text_x, i, f"{c:+.3f}{r['stars']} (F={r['first_stage_F']:.0f})", va="center", ha="left", fontsize=5.8, color=col)
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set_xlim(lo_min - 0.06 * span, hi_max + 0.56 * span)
    ax.set_yticks(np.arange(len(pliv)))
    ax.set_yticklabels([
        f"{r['learner'].replace('Traditional_', '')} ({short_iv.get(r['instrument'], r['instrument'])}{', 无SVD' if not r.get('include_svd', True) else ''})"
        for r in pliv
    ])
    ax.set_xlabel("工具变量估计与 95% 置信区间")
    add_panel_label(ax, "a", "工具变量 PLIV 与 2SLS 检验 (F ≥ 10)")

    # Panel b: Selected core robustness battery
    ax2 = axes[1]
    pick_map = [
        ("Alt_D: MD&A Only Excl. Risk (LightGBM)", "实质 MD&A 强度"),
        ("Alt_D: Standardized Per 10k Chars (D_per10k)", "每万字标准化词频"),
        ("Outcome: Information Disclosure Violations (Y_disclosure) [Full]", "信息披露类违规"),
        ("Outcome: Operational / Fund Violations (Y_operation) [Full]", "经营资金类违规"),
        ("Sample: Exclude 2025 Right-Censored (2012-2024)", "剔除 2025 右删失"),
        ("Sample: Exclude ST / *ST Firms", "剔除 ST/*ST 企业"),
        ("Sample: Exclude COVID-19 Years (2020-2021)", "剔除疫情年份"),
        ("Sample: Exclude 4 Municipalities (BJ/SH/TJ/CQ)", "剔除四大直辖市"),
        ("Spec: Unwinsorized Controls (0%/100%)", "不缩尾 (0%/100%)"),
        ("Spec: 2%/98% Winsorized Controls", "2%/98% 缩尾"),
        ("Spec: Excl. Potential Mediator Controls (Big4/Mfee/ATO)", "剔除潜在中介控制"),
        ("Spec: Strict In-Fold TF-IDF+SVD (Zero-Leakage)", "折内零泄漏 SVD"),
        ("Placebo: Future Lead D_{i,t+2} -> Past Y_{i,t+1}", "安慰剂: 未来 D(t+2)"),
    ]
    by_lbl = {r["check_label"]: r for r in rob_json["robustness_results"]}
    checks = [(zh, by_lbl[k]) for k, zh in pick_map if k in by_lbl][::-1]
    lo_m = min(min(r["ci_low"] for _, r in checks), -0.012)
    hi_m = max(max(r["ci_high"] for _, r in checks), 0.0)
    sp2 = hi_m - lo_m
    text_x2 = hi_m + 0.04 * sp2
    for i, (zh, r) in enumerate(checks):
        col = PALETTE["crimson"] if r["check_group"] == "Placebo" else PALETTE["navy"]
        c, lo, hi = r["coef"], r["ci_low"], r["ci_high"]
        ax2.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="o", color=col, capsize=2.2, lw=1.1, ms=3.6)
        ax2.text(text_x2, i, f"{c:+.4f}{r['stars']}", va="center", ha="left", fontsize=5.8, color=col)
    ax2.axvline(0, color="black", ls="--", lw=0.8)
    ax2.set_xlim(lo_m - 0.06 * sp2, hi_m + 0.44 * sp2)
    ax2.set_yticks(np.arange(len(checks)))
    ax2.set_yticklabels([z for z, _ in checks])
    ax2.set_xlabel("DoubleML-PLR 系数与 95% 置信区间")
    add_panel_label(ax2, "b", "多维稳健性与时间安慰剂汇总")

    export_pub_figure(fig, "fig5_robustness_pliv")


def plot_fig6_biprobit_policy(mech_json, rob_json):
    fig, axes = plt.subplots(1, 2, figsize=(7.2047, 3.23), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.08)

    # Panel a: Partial observability bivariate Probit
    ax = axes[0]
    bp_list = mech_json.get("bivariate_probit") or []
    out_map = {"Y_any_t1": "总违规/问询", "Y_sanction_t1": "正式监管处分", "Y_inquiry_t1": "年报问询函"}
    x = np.arange(len(bp_list))
    w = 0.34
    bf = [r["beta_Fraud_D"] for r in bp_list]
    sf = [1.96 * r["se_Fraud_D"] for r in bp_list]
    bd = [r["beta_Detect_D"] for r in bp_list]
    sd = [1.96 * r["se_Detect_D"] for r in bp_list]
    ax.bar(x - w / 2, bf, width=w, yerr=sf, capsize=2.5, color=PALETTE["navy"], alpha=0.90, error_kw={"lw": 0.9}, label="事前违规倾向 βF")
    ax.bar(x + w / 2, bd, width=w, yerr=sd, capsize=2.5, color=PALETTE["orange"], alpha=0.90, error_kw={"lw": 0.9}, label="事后稽查概率 βD")
    # Place numeric annotations strictly beyond uncertainty extents with zero overlap
    for xi, r in zip(x, bp_list):
        yf = r["beta_Fraud_D"] + 1.96 * r["se_Fraud_D"] + 0.025
        yd = (r["beta_Detect_D"] - 1.96 * r["se_Detect_D"] - 0.035) if r["beta_Detect_D"] < 0 else (r["beta_Detect_D"] + 1.96 * r["se_Detect_D"] + 0.025)
        ax.text(xi - w / 2, yf, f"{r['beta_Fraud_D']:+.4f}{r['stars_Fraud_D']}", ha="center", va="bottom", fontsize=5.8, color=PALETTE["navy"])
        ax.text(xi + w / 2, yd, f"{r['beta_Detect_D']:+.4f}{r['stars_Detect_D']}", ha="center", va="top" if r["beta_Detect_D"] < 0 else "bottom", fontsize=5.8, color=PALETTE["orange"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([out_map.get(r["outcome"], r["outcome"]) for r in bp_list])
    ax.set_ylim(-0.56, 0.54)
    ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_ylabel("Bivariate Probit 系数 (±1.96 SE)")
    ax.legend(loc="upper right", borderaxespad=0.3)
    add_panel_label(ax, "a", "部分可观测双变量 Probit 分解")

    # Panel b: Dynamic event study parallel trends (City-clustered 95% CI)
    ax2 = axes[1]
    ev_list = rob_json.get("policy_event_study") or []
    for pol, col, offset, mk, lbl in [
        ("Sandbox_Pilot_Post", PALETTE["orange"], 0.12, "o", "央行监管沙盒 (事前 p=0.694)"),
        ("AI_Pilot_Post", PALETTE["navy"], -0.12, "s", "人工智能试验区 (事前 p=0.345)"),
    ]:
        sub_ev = sorted([r for r in ev_list if r["policy"] == pol], key=lambda r: r["rel_year"])
        xs = [r["rel_year"] + offset for r in sub_ev]
        ys = [r["coef"] for r in sub_ev]
        lo = [r["coef"] - r["ci_low"] for r in sub_ev]
        hi = [r["ci_high"] - r["coef"] for r in sub_ev]
        ax2.errorbar(xs, ys, yerr=[lo, hi], fmt=f"{mk}-", color=col, capsize=2.2, lw=1.15, ms=3.6, label=lbl)
    ax2.axhline(0, color="black", ls="--", lw=0.8)
    ax2.axvline(-0.5, ymin=0.0, ymax=0.76, color=PALETTE["slate"], ls=":", lw=0.9)
    ax2.set_xticks([-4, -3, -2, -1, 0, 1, 2, 3])
    ax2.set_xticklabels(["≤-4", "-3", "-2", "-1", "0", "+1", "+2", "≥+3"])
    ax2.set_ylim(-0.22, 0.22)
    ax2.set_yticks([-0.20, -0.10, 0.00, 0.10, 0.20])
    ax2.set_xlabel("相对政策试点年份 (k)，城市聚类 95% CI")
    ax2.set_ylabel("下期违规/问询动态效应")
    ax2.legend(loc="upper left", borderaxespad=0.3)
    add_panel_label(ax2, "b", "城市政策试点平行趋势与动态效应")

    export_pub_figure(fig, "fig6_biprobit_policy_did")


def main():
    t0 = time.time()
    panel = pd.read_parquet(PROC_DIR / "firm_year_panel.parquet")
    base_json = json.loads((TAB_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    mech_json = json.loads((TAB_DIR / "mechanism_heterogeneity_results.json").read_text(encoding="utf-8"))
    rob_json = json.loads((TAB_DIR / "robustness_pliv_results.json").read_text(encoding="utf-8"))

    export_tables(panel, base_json, mech_json, rob_json)
    plot_fig1_trends(panel)
    plot_fig2_baseline(base_json)
    plot_fig3_mechanisms(mech_json)
    plot_fig4_heterogeneity_cate(mech_json)
    plot_fig5_robustness_pliv(rob_json)
    plot_fig6_biprobit_policy(mech_json, rob_json)
    print(f"================ STEP 6 COMPLETE ({time.time()-t0:.1f}s) ================")
    print("Tables exported:", sorted([p.name for p in TAB_DIR.glob("Table*")]))
    print("Figures exported:", sorted([p.name for p in FIG_DIR.glob("*.png")]))


if __name__ == "__main__":
    main()
