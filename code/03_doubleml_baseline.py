# -*- coding: utf-8 -*-
"""
03_doubleml_baseline.py
-----------------------
Step 3 of Empirical Pipeline:
  1. Compute full descriptive statistics table (Table 1) on the final real firm-year panel
  2. Estimate DoubleML Partially Linear Regression (PLR) using DoubleMLClusterData (5-fold, 3-rep
     firm-clustered cross-fitting) with 3 distinct first-stage ML learners:
       - LightGBM
       - RandomForest
       - Lasso (LassoCV)
     across outcomes: Y_any_t1 (primary), Y_count_log_t1, Y_sanction_t1, Y_inquiry_t1
  3. Estimate traditional econometric benchmarks:
       - Industry + Year FE Pooled OLS (firm-clustered SE)
       - Firm + Year Two-Way Fixed Effects (TWFE) OLS (PanelOLS, firm-clustered SE)
       - Industry + Year FE Logit Average Marginal Effects (firm-clustered SE)
  4. Also test DoubleML with vs without TF-IDF+SVD controls & nonlinear terms to demonstrate
     the bias-reduction value of high-dimensional nonlinear orthogonalization
  5. Save all results to outputs/tables/baseline_results.json & descriptive_stats.csv
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dml_utils import (
    run_dml_plr,
    run_twfe_ols,
    run_pooled_ols_fe,
    run_logit_fe,
)

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
TAB_DIR = BASE_DIR / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def compute_descriptive_stats(df):
    desc_vars = [
        ("Y_any_t1", "下期是否违规或被问询 (Y_any, t+1)"),
        ("Y_count_log_t1", "下期违规/问询次数对数 (Y_count_log, t+1)"),
        ("Y_sanction_t1", "下期是否受监管处罚/监管函 (Y_sanction, t+1)"),
        ("Y_inquiry_t1", "下期是否收交易所问询函 (Y_inquiry, t+1)"),
        ("Y_disclosure_t1", "下期信息披露类违规/问询 (Y_disclosure, t+1)"),
        ("Y_operation_t1", "下期经营资金类违规 (Y_operation, t+1)"),
        ("D_log_total", "金融科技应用强度-全文对数 (D_log_total)"),
        ("D_per10k", "金融科技应用强度-每万字词频 (D_per10k)"),
        ("D_mda_log", "金融科技应用强度-仅MD&A不含风险提示 (D_mda_log)"),
        ("D_risk_log", "风险提示章节金融科技词频对数 (D_risk_log)"),
        ("D_hype_gap", "全文与MD&A词频差值/概念迎合缺口 (D_hype_gap)"),
        ("Size", "公司规模 (ln总资产)"),
        ("Lev", "资产负债率 (Lev)"),
        ("ROA", "总资产收益率 (ROA)"),
        ("ROE", "净资产收益率 (ROE)"),
        ("Cash", "货币资金比率 (Cash)"),
        ("CFO", "经营性现金流比率 (CFO)"),
        ("Growth", "营业收入增长率 (Growth)"),
        ("ListAge", "上市年限对数 (ListAge)"),
        ("Top1", "第一大股东持股比例 (Top1)"),
        ("Balance", "股权制衡度 (Balance)"),
        ("SOE", "是否国有企业 (SOE)"),
        ("Dual", "两职合一 (Dual)"),
        ("Big4_TV", "是否四大审计-年报时变口径 (Big4_TV)"),
        ("IndDirCount", "独立董事人数 (IndDirCount)"),
        ("Mfee", "管理费用率 (Mfee)"),
        ("ATO", "总资产周转率 (ATO)"),
        ("AbsDA", "信息不对称-操纵性应计绝对值 (|DA|)"),
        ("InstHold", "外部机构投资者持股比例 (InstHold)"),
        ("InstCount", "前十大股东中机构投资者数量 (InstCount)"),
        ("IC_Clean", "无重大内控缺陷且标准审计意见 (IC_Clean)"),
        ("IC_Gov_Per10k", "年报内控与合规治理词频-每万字 (IC_Gov_Per10k)"),
        ("IC_Index", "内部控制与治理综合指数 (IC_Index)"),
        ("IndVioRate", "同行业-年度其他企业违规率 (IndVioRate)"),
        ("AI_Pilot_Post", "国家新一代AI创新发展试验区政策冲击 (AI_Pilot_Post)"),
        ("Sandbox_Pilot_Post", "央行金融科技创新监管试点政策冲击 (Sandbox_Pilot_Post)"),
    ]
    rows = []
    for col, label in desc_vars:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        rows.append({
            "variable": col,
            "label": label,
            "N": int(len(s)),
            "Mean": round(float(s.mean()), 4),
            "SD": round(float(s.std()), 4),
            "Min": round(float(s.min()), 4),
            "P25": round(float(s.quantile(0.25)), 4),
            "Median": round(float(s.median()), 4),
            "P75": round(float(s.quantile(0.75)), 4),
            "Max": round(float(s.max()), 4),
        })
    desc_df = pd.DataFrame(rows)
    desc_df.to_csv(TAB_DIR / "Table1_descriptive_stats.csv", index=False, encoding="utf-8-sig")
    return desc_df


def main():
    t0 = time.time()
    panel_path = PROC_DIR / "firm_year_panel.parquet"
    df = pd.read_parquet(panel_path)
    print(f"[Step 3] Loaded final panel: {len(df)} firm-years, {df['stock_code'].nunique()} firms, years {df['year'].min()}-{df['year'].max()}")

    # 1. Descriptive statistics
    desc_df = compute_descriptive_stats(df)
    print(f"  -> Computed Table 1 descriptive statistics ({len(desc_df)} variables).")

    # 2. Main DoubleML PLR models (3 ML learners x 4 outcomes)
    outcomes = ["Y_any_t1", "Y_count_log_t1", "Y_sanction_t1", "Y_inquiry_t1"]
    learners = ["LightGBM", "RandomForest", "Lasso"]
    dml_rows = []
    for y_col in outcomes:
        for lrn in learners:
            t1 = time.time()
            res = run_dml_plr(
                df,
                y_col=y_col,
                d_cols="D_log_total",
                learner_name=lrn,
                n_folds=5,
                n_rep=3,
                seed=42,
                include_nonlinear=True,
                include_svd=True,
                include_province_fe=True,
            )
            res["spec"] = f"DoubleML-PLR ({lrn})"
            res["elapsed_sec"] = round(time.time() - t1, 2)
            dml_rows.append(res)
            print(
                f"  [DML-PLR] Y={y_col:<15s} | {lrn:<12s} | coef={res['coef']:+.4f}{res['stars']:<3s} "
                f"(SE={res['se']:.4f}, t={res['t_stat']:+.2f}, p={res['p_val']:.4f}) | "
                f"R2_l={res['r2_ml_l']:.3f}, R2_m={res['r2_ml_m']:.3f} | {res['elapsed_sec']}s"
            )

    # 3. Ablation on primary outcome Y_any_t1: DoubleML without SVD / without nonlinear terms / excl. potential mediators
    ablation_rows = []
    for label, nl, svd, excl in [
        ("DoubleML-PLR (LightGBM, Linear X Only)", False, False, None),
        ("DoubleML-PLR (LightGBM, Nonlinear X, No SVD)", True, False, None),
        ("DoubleML-PLR (LightGBM, Full High-Dim X + SVD)", True, True, None),
        ("DoubleML-PLR (LightGBM, Excl. Contemporary Mediators: Big4_TV/Mfee/ATO)", True, True, ["Big4_TV", "Mfee", "ATO"]),
    ]:
        res = run_dml_plr(
            df, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM",
            n_folds=5, n_rep=3, seed=42, exclude_controls=excl,
            include_nonlinear=nl, include_svd=svd, include_province_fe=True
        )
        res["spec"] = label
        ablation_rows.append(res)
        print(f"  [Ablation] {label}: coef={res['coef']:+.4f}{res['stars']} (SE={res['se']:.4f}, p={res['p_val']:.4f})")

    # 4. Traditional econometric benchmarks (Ind+Year+Prov OLS, Firm+Year TWFE OLS, Ind+Year+Prov Logit AME)
    trad_rows = []
    for y_col in outcomes:
        ols_res = run_pooled_ols_fe(df, y_col=y_col, d_col="D_log_total", include_svd=False, include_province_fe=True)
        ols_svd = run_pooled_ols_fe(df, y_col=y_col, d_col="D_log_total", include_svd=True, include_province_fe=True)
        twfe_res = run_twfe_ols(df, y_col=y_col, d_col="D_log_total", include_svd=False)
        twfe_svd = run_twfe_ols(df, y_col=y_col, d_col="D_log_total", include_svd=True)
        trad_rows.extend([ols_res, ols_svd, twfe_res, twfe_svd])
        print(
            f"  [Traditional] Y={y_col:<15s} | IndYrProv-OLS={ols_res['coef']:+.4f}{ols_res['stars']} | "
            f"TWFE-OLS={twfe_res['coef']:+.4f}{twfe_res['stars']} (SE={twfe_res['se']:.4f}, p={twfe_res['p_val']:.4f}, R2w={twfe_res['r2_within']:.4f})"
        )
        if y_col in ("Y_any_t1", "Y_sanction_t1", "Y_inquiry_t1"):
            lgt = run_logit_fe(df, y_col=y_col, d_col="D_log_total", include_province_fe=True)
            trad_rows.append(lgt)
            print(
                f"  [Traditional] Y={y_col:<15s} | Logit-AME={lgt['coef']:+.4f}{lgt['stars']} "
                f"(SE={lgt['se']:.4f}, p={lgt['p_val']:.4f})"
            )

    # Save structured JSON & flat CSV
    out_obj = {
        "dml_baseline": dml_rows,
        "dml_ablation": ablation_rows,
        "traditional_benchmarks": trad_rows,
        "script03_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(TAB_DIR / "baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    pd.DataFrame(dml_rows).to_csv(TAB_DIR / "baseline_dml_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trad_rows).to_csv(TAB_DIR / "baseline_traditional_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n================ STEP 3 COMPLETE ({out_obj['script03_elapsed_sec']}s) ================")


if __name__ == "__main__":
    main()
