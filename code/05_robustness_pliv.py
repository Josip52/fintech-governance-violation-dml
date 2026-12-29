# -*- coding: utf-8 -*-
"""
05_robustness_pliv.py
---------------------
Step 5 of Empirical Pipeline:
  Part A: Endogeneity Mitigation via DoubleML Partially Linear IV (DoubleMLPLIV):
    - IV1: Leave-one-out CSRC sub-industry x year peer FinTech diffusion (IV_Peer_SubIndYr)
    - IV2: Spherical distance to Hangzhou x national FinTech diffusion trend (IV_DistHZ_Trend)
    - Estimated with LightGBM, RandomForest, Lasso (5-fold, 3-rep, firm-clustered)
    - Benchmarked against traditional 2SLS (linearmodels.iv.IV2SLS, firm-clustered SE)
  Part B: Multidimensional Robustness Checks:
    1. Alternative FinTech measures: MD&A-only excluding Risk Factors (D_mda_log),
       per-10k-chars intensity (D_per10k), and Wu Fei et al. (2021) 5 sub-dimensions
    2. Violation type disaggregation: Information Disclosure (Y_disclosure_t1) vs
       Operational/Fund Violations (Y_operation_t1), Sanctions vs Inquiry Letters
    3. Sample exclusions: Exclude ST/*ST, Exclude COVID-19 (2020-2021), Exclude Municipalities,
       Restrict to 2014-2024 post-inquiry-standardization window
    4. Model/Hyperparameter sensitivity: K=3, K=5, K=10 folds; 5%/95% Winsorization
    5. Placebo test: Future FinTech intensity D_{i,t+2} predicting earlier Y_{i,t+1}
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold

from dml_utils import (
    BASE_CONTROLS,
    build_design_frame,
    get_learners,
    run_dml_plr,
    run_dml_pliv,
    sig_stars,
)


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=float)
    out[order] = q
    return [round(float(x), 4) for x in out]


def run_city_clustered_twfe_did(df, y_col, treat_col):
    """Firm + Year TWFE-DID with City-level clustered SE (matching shock level)."""
    tv_controls = [c for c in ["Size", "Lev", "ROA", "ROE", "Cash", "CFO", "Growth", "RecRatio", "InvRatio", "FixedRatio", "Loss", "ListAge", "Top1", "Balance", "Big4_TV", "ATO", "Mfee"] if c in df.columns]
    sub = df.dropna(subset=[y_col, treat_col, "Size", "Lev", "ROA", "stock_code", "year"]).copy()
    sub["city_id"] = pd.Categorical(sub["CITY"].fillna(sub["PROVINCE"]).astype(str)).codes.astype(int)
    for c in tv_controls:
        sub[c] = sub[c].fillna(sub[c].median()).astype(float)
    clusters = sub.set_index(["stock_code", "year"])["city_id"]
    sub_idx = sub.set_index(["stock_code", "year"])
    exog = sm.add_constant(sub_idx[[treat_col] + tv_controls])
    mod = PanelOLS(sub_idx[y_col].astype(float), exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    res = mod.fit(cov_type="clustered", clusters=clusters)
    coef, se = float(res.params[treat_col]), float(res.std_errors[treat_col])
    tval, pval = float(res.tstats[treat_col]), float(res.pvalues[treat_col])
    return {
        "treatment": treat_col, "outcome": y_col, "learner": "TWFE_CityCluster",
        "coef": coef, "se": se, "t_stat": tval, "p_val": pval, "stars": sig_stars(pval),
        "ci_low": coef - 1.96 * se, "ci_high": coef + 1.96 * se,
        "n_obs": int(res.nobs), "n_firms": int(sub["stock_code"].nunique()),
        "n_clusters": int(sub["city_id"].nunique()), "cluster_col": "city_id",
        "r2_within": round(float(res.rsquared_within), 4),
    }


def run_stacked_did_city_cluster(df, y_col, start_yr_col, treat_label, pre_win=3, post_win=3):
    """
    Cengiz et al. (2019) / Baker et al. (2022) Stacked DID to eliminate staggered TWFE negative weights:
    For each adoption cohort g, stack treated cohort-g firms with clean never-treated or not-yet-treated
    (start_year > g + post_win) firms over [g - pre_win, g + post_win], absorbing cohort x firm and cohort x year FE,
    with City-level clustered standard errors.
    """
    tv_controls = [c for c in ["Size", "Lev", "ROA", "Cash", "CFO", "Growth", "Loss", "ListAge", "Top1", "Big4_TV"] if c in df.columns]
    sub = df.dropna(subset=[y_col, "Size", "Lev", "ROA", "stock_code", "year"]).copy()
    sub["city_id"] = pd.Categorical(sub["CITY"].fillna(sub["PROVINCE"]).astype(str)).codes.astype(int)
    for c in tv_controls:
        sub[c] = sub[c].fillna(sub[c].median()).astype(float)

    cohorts = sorted([int(g) for g in sub[start_yr_col].dropna().unique()])
    stacks = []
    for g in cohorts:
        win_df = sub[(sub["year"] >= g - pre_win) & (sub["year"] <= g + post_win)].copy()
        is_tr = win_df[start_yr_col] == g
        is_clean_ctrl = win_df[start_yr_col].isna() | (win_df[start_yr_col] > g + post_win)
        st = win_df[is_tr | is_clean_ctrl].copy()
        if st[is_tr.loc[st.index]].empty or st[is_clean_ctrl.loc[st.index]].empty:
            continue
        st["cohort"] = g
        st["cohort_firm"] = st["stock_code"].astype(str) + "__c" + str(g)
        st["cohort_year"] = st["year"].astype(int) * 10000 + g
        st["Treat_Post"] = ((st[start_yr_col] == g) & (st["year"] >= g)).astype(float)
        stacks.append(st)

    stacked = pd.concat(stacks, ignore_index=True)
    clusters = stacked.set_index(["cohort_firm", "cohort_year"])["city_id"]
    st_idx = stacked.set_index(["cohort_firm", "cohort_year"])
    exog = sm.add_constant(st_idx[["Treat_Post"] + tv_controls])
    mod = PanelOLS(st_idx[y_col].astype(float), exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    res = mod.fit(cov_type="clustered", clusters=clusters)
    coef, se = float(res.params["Treat_Post"]), float(res.std_errors["Treat_Post"])
    tval, pval = float(res.tstats["Treat_Post"]), float(res.pvalues["Treat_Post"])
    return {
        "treatment": treat_label, "outcome": y_col, "learner": "StackedDID_CityCluster",
        "coef": coef, "se": se, "t_stat": tval, "p_val": pval, "stars": sig_stars(pval),
        "ci_low": coef - 1.96 * se, "ci_high": coef + 1.96 * se,
        "n_obs": int(res.nobs), "n_firms": int(stacked["stock_code"].nunique()),
        "n_clusters": int(stacked["city_id"].nunique()), "cluster_col": "city_id",
        "r2_within": round(float(res.rsquared_within), 4),
    }


def run_event_study_city_cluster(df, y_col, start_yr_col, policy_name):
    """Dynamic event-study parallel trends test (k in [-4..+3], omit k=-1) with Firm+Year FE & City-level clustering."""
    tv_controls = [c for c in ["Size", "Lev", "ROA", "Cash", "CFO", "Growth", "Loss", "ListAge", "Top1", "Big4_TV"] if c in df.columns]
    sub = df.dropna(subset=[y_col, "Size", "Lev", "ROA", "stock_code", "year"]).copy()
    sub["city_id"] = pd.Categorical(sub["CITY"].fillna(sub["PROVINCE"]).astype(str)).codes.astype(int)
    for c in tv_controls:
        sub[c] = sub[c].fillna(sub[c].median()).astype(float)

    rel = sub["year"] - sub[start_yr_col]
    ev_cols = []
    for k in [-4, -3, -2, 0, 1, 2, 3]:
        cname = f"ev_m{abs(k)}" if k < 0 else f"ev_p{k}"
        if k == -4:
            sub[cname] = (rel.notna() & (rel <= -4)).astype(float)
        elif k == 3:
            sub[cname] = (rel.notna() & (rel >= 3)).astype(float)
        else:
            sub[cname] = (rel == k).astype(float)
        ev_cols.append((k, cname))

    clusters = sub.set_index(["stock_code", "year"])["city_id"]
    sub_idx = sub.set_index(["stock_code", "year"])
    exog = sm.add_constant(sub_idx[[c for _, c in ev_cols] + tv_controls])
    mod = PanelOLS(sub_idx[y_col].astype(float), exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    res = mod.fit(cov_type="clustered", clusters=clusters)

    # Joint pre-trend Wald test (k = -4, -3, -2 == 0)
    pre_names = ["ev_m4", "ev_m3", "ev_m2"]
    b_pre = res.params[pre_names].to_numpy(float)
    V_pre = res.cov.loc[pre_names, pre_names].to_numpy(float)
    wald_stat = float(b_pre @ np.linalg.pinv(V_pre) @ b_pre)
    pre_p = float(1.0 - chi2.cdf(wald_stat, df=len(pre_names)))

    rows = []
    for k, cname in ev_cols:
        coef, se = float(res.params[cname]), float(res.std_errors[cname])
        pval = float(res.pvalues[cname])
        rows.append({
            "policy": policy_name, "outcome": y_col, "rel_year": k,
            "coef": round(coef, 4), "se": round(se, 4), "p_val": round(pval, 4),
            "ci_low": round(coef - 1.96 * se, 4), "ci_high": round(coef + 1.96 * se, 4),
            "pretrend_wald_p": round(pre_p, 4), "n_clusters": int(sub["city_id"].nunique()),
        })
    rows.append({
        "policy": policy_name, "outcome": y_col, "rel_year": -1,
        "coef": 0.0, "se": 0.0, "p_val": 1.0, "ci_low": 0.0, "ci_high": 0.0,
        "pretrend_wald_p": round(pre_p, 4), "n_clusters": int(sub["city_id"].nunique()),
    })
    return sorted(rows, key=lambda r: r["rel_year"]), pre_p


def run_infold_svd_dml_check(df, y_col="Y_any_t1", d_col="D_log_total", n_folds=5, seed=42):
    """
    Strict zero-leakage sensitivity check: fit TfidfVectorizer + TruncatedSVD(20) and median imputation
    STRICTLY inside each training fold of the 5-fold firm-clustered cross-fitting.
    """
    snip_path = PROC_DIR / "tfidf_snippets.parquet"
    if not snip_path.exists():
        return None
    snips = pd.read_parquet(snip_path)
    sub = df.merge(snips, on=["stock_code", "year"], how="inner")
    design, x_cols = build_design_frame(
        sub, y_col=y_col, d_cols=[d_col], include_nonlinear=True, include_svd=False, include_province_fe=True
    )
    snip_map = dict(zip(zip(sub["stock_code"], sub["year"]), sub["tfidf_snippet"].fillna("")))
    docs = [snip_map[(c, y)] for c, y in zip(design["stock_code"], design["year"])]

    X_base = design[x_cols].to_numpy(dtype=float)
    y_arr = design[y_col].to_numpy(dtype=float)
    d_arr = design[d_col].to_numpy(dtype=float)
    firms = design["firm_id"].to_numpy()

    gkf = GroupKFold(n_splits=n_folds)
    l_hat = np.zeros(len(design), dtype=float)
    m_hat = np.zeros(len(design), dtype=float)
    ml_base = get_learners(seed=seed)["LightGBM"]

    for tr, te in gkf.split(X_base, y_arr, groups=firms):
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=3000, min_df=15, max_df=0.85, sublinear_tf=True)
        svd = TruncatedSVD(n_components=20, random_state=seed)
        tr_svd = svd.fit_transform(vec.fit_transform([docs[i] for i in tr]))
        te_svd = svd.transform(vec.transform([docs[i] for i in te]))
        X_tr = np.hstack([X_base[tr], tr_svd])
        X_te = np.hstack([X_base[te], te_svd])
        ml_l = clone(ml_base).fit(X_tr, y_arr[tr])
        ml_m = clone(ml_base).fit(X_tr, d_arr[tr])
        l_hat[te] = ml_l.predict(X_te)
        m_hat[te] = ml_m.predict(X_te)

    y_tilde = y_arr - l_hat
    d_tilde = d_arr - m_hat
    fit = sm.OLS(y_tilde, d_tilde).fit(cov_type="cluster", cov_kwds={"groups": firms})
    coef, se = float(fit.params[0]), float(fit.bse[0])
    tval, pval = float(fit.tvalues[0]), float(fit.pvalues[0])
    r2_l = float(1.0 - np.sum(y_tilde ** 2) / np.sum((y_arr - y_arr.mean()) ** 2))
    r2_m = float(1.0 - np.sum(d_tilde ** 2) / np.sum((d_arr - d_arr.mean()) ** 2))
    return {
        "treatment": d_col, "outcome": y_col, "learner": "LightGBM_InFoldSVD",
        "coef": coef, "se": se, "t_stat": tval, "p_val": pval, "stars": sig_stars(pval),
        "ci_low": coef - 1.96 * se, "ci_high": coef + 1.96 * se,
        "n_obs": int(len(design)), "n_firms": int(design["firm_id"].nunique()),
        "n_clusters": int(design["firm_id"].nunique()), "cluster_col": "firm_id",
        "r2_ml_l": round(r2_l, 4), "r2_ml_m": round(r2_m, 4),
        "check_group": "Sample_and_Spec",
        "check_label": "Spec: Strict In-Fold TF-IDF+SVD (Zero-Leakage)",
    }

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
TAB_DIR = BASE_DIR / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def run_traditional_2sls(df, y_col, d_col, z_col):
    """Traditional linear 2SLS with Industry + Year + Province FE and firm-clustered SE."""
    design, x_cols = build_design_frame(
        df, y_col=y_col, d_cols=[d_col], z_cols=[z_col],
        include_nonlinear=False, include_svd=False, include_province_fe=True
    )
    exog = sm.add_constant(design[x_cols])
    try:
        mod = IV2SLS(
            dependent=design[y_col].astype(float),
            exog=exog,
            endog=design[[d_col]].astype(float),
            instruments=design[[z_col]].astype(float),
        )
        res = mod.fit(cov_type="clustered", clusters=design["firm_id"])
        coef = float(res.params[d_col])
        se = float(res.std_errors[d_col])
        tval = float(res.tstats[d_col])
        pval = float(res.pvalues[d_col])
        fs_f = float(res.first_stage.diagnostics["f.stat"].iloc[0])
        return {
            "treatment": d_col,
            "instrument": z_col,
            "outcome": y_col,
            "learner": "Traditional_2SLS",
            "coef": coef,
            "se": se,
            "t_stat": tval,
            "p_val": pval,
            "stars": sig_stars(pval),
            "ci_low": coef - 1.96 * se,
            "ci_high": coef + 1.96 * se,
            "first_stage_F": round(fs_f, 2),
            "n_obs": int(res.nobs),
            "n_firms": int(design["firm_id"].nunique()),
        }
    except Exception as e:
        return {
            "treatment": d_col, "instrument": z_col, "outcome": y_col,
            "learner": "Traditional_2SLS", "error": str(e),
            "coef": np.nan, "se": np.nan, "t_stat": np.nan, "p_val": np.nan, "stars": "",
        }


def main():
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "firm_year_panel.parquet")
    print(f"[Step 5] Loaded panel: {len(df)} firm-years, {df['stock_code'].nunique()} firms.")

    # -----------------------------------------------------------------------
    # Part A: Endogeneity Mitigation (DoubleML PLIV + Traditional 2SLS)
    # -----------------------------------------------------------------------
    print("\n--- Part A: DoubleML-PLIV & 2SLS (Upgraded Leave-Own-Province-Out IV & No-SVD Check) ---")
    pliv_rows = []
    pliv_specs = [
        ("IV_Peer_ExProv_SubIndYr", "Leave-Own-Province-Out Peer SubInd x Yr IV (No SVD)", False, ["Y_any_t1", "Y_count_log_t1"], ["LightGBM", "RandomForest", "Lasso"]),
        ("IV_Peer_ExProv_SubIndYr", "Leave-Own-Province-Out Peer SubInd x Yr IV (With SVD)", True, ["Y_any_t1"], ["LightGBM", "RandomForest", "Lasso"]),
        ("IV_Peer_SubIndYr", "Peer Sub-Industry x Year Diffusion IV (No SVD)", False, ["Y_any_t1"], ["LightGBM", "RandomForest", "Lasso"]),
        ("IV_DistHZ_Trend", "Dist-to-Hangzhou x Digital Trend IV", False, ["Y_any_t1"], ["LightGBM", "Lasso"]),
    ]
    seen_2sls = set()
    for z_col, z_lbl, use_svd, y_list, lrn_list in pliv_specs:
        if z_col not in df.columns:
            continue
        for y_col in y_list:
            for lrn in lrn_list:
                r = run_dml_pliv(
                    df, y_col=y_col, d_col="D_log_total", z_col=z_col,
                    learner_name=lrn, n_folds=5, n_rep=3, seed=42, include_svd=use_svd
                )
                r["iv_label"] = z_lbl
                pliv_rows.append(r)
                print(
                    f"  [PLIV] {z_col:<23s} | svd={str(use_svd):<5s} | Y={y_col:<14s} | {lrn:<12s} | "
                    f"coef={r['coef']:+.4f}{r['stars']:<3s} (SE={r['se']:.4f}, p={r['p_val']:.4f}) | FS_F={r['first_stage_F']:.1f}"
                )
            if (z_col, y_col) not in seen_2sls:
                seen_2sls.add((z_col, y_col))
                r2 = run_traditional_2sls(df, y_col=y_col, d_col="D_log_total", z_col=z_col)
                r2["iv_label"] = z_lbl
                r2["include_svd"] = False
                pliv_rows.append(r2)
                if "error" not in r2:
                    print(
                        f"  [2SLS] {z_col:<23s} | svd=False | Y={y_col:<14s} | 2SLS         | "
                        f"coef={r2['coef']:+.4f}{r2['stars']:<3s} (SE={r2['se']:.4f}, p={r2['p_val']:.4f}) | FS_F={r2['first_stage_F']:.1f}"
                    )

    # -----------------------------------------------------------------------
    # Part B: Exogenous Staggered City Policy Shocks
    #   (Upgraded: City FE + City-Level Clustering + TWFE + Stacked DID + Event Study Parallel Trends)
    # -----------------------------------------------------------------------
    print("\n--- Part B: Exogenous Staggered City Policy Shocks (City FE & City-Clustered DML-DID / TWFE / Stacked DID) ---")
    policy_rows = []
    event_study_rows = []
    if "AI_Pilot_Post" in df.columns and "Sandbox_Pilot_Post" in df.columns:
        df["Any_Pilot_Post"] = np.maximum(df["AI_Pilot_Post"], df["Sandbox_Pilot_Post"]).astype(int)
        df["Any_Pilot_StartYear"] = df[["AI_Pilot_StartYear", "Sandbox_StartYear"]].min(axis=1)
        for p_col, start_col, p_lbl in [
            ("AI_Pilot_Post", "AI_Pilot_StartYear", "National AI Innovation Pilot Zone (2019-2022)"),
            ("Sandbox_Pilot_Post", "Sandbox_StartYear", "PBOC FinTech Regulatory Sandbox Pilot (2019-2023)"),
            ("Any_Pilot_Post", "Any_Pilot_StartYear", "Combined AI or FinTech Sandbox City Pilot"),
        ]:
            # 1. First-stage policy relevance on firm FinTech intensity (City FE + City-clustered!)
            for d_out in ["D_log_total", "D_mda_log"]:
                r_fs = run_dml_plr(
                    df, y_col=d_out, d_cols=p_col, learner_name="LightGBM",
                    n_folds=5, n_rep=3, seed=42, include_svd=False,
                    include_province_fe=False, include_city_fe=True, cluster_col="city_id"
                )
                r_fs["policy_label"] = p_lbl
                r_fs["stage"] = "FirstStage_Policy_to_D_CityFE"
                policy_rows.append(r_fs)
                print(
                    f"  [Policy->D CityFE] {p_col:<18s} -> {d_out:<11s} | LightGBM | "
                    f"coef={r_fs['coef']:+.4f}{r_fs['stars']:<3s} (SE={r_fs['se']:.4f}, p={r_fs['p_val']:.4f}, G_city={r_fs['n_clusters']})"
                )
            # 2. Reduced-form DoubleML-DID with City FE & City-level clustering
            for y_out in ["Y_any_t1", "Y_sanction_t1", "Y_inquiry_t1", "Y_count_log_t1"]:
                lrns = ["LightGBM", "RandomForest", "Lasso"] if y_out == "Y_any_t1" else ["LightGBM"]
                for lrn in lrns:
                    r_did = run_dml_plr(
                        df, y_col=y_out, d_cols=p_col, learner_name=lrn,
                        n_folds=5, n_rep=3, seed=42, include_svd=True,
                        include_province_fe=False, include_city_fe=True, cluster_col="city_id"
                    )
                    r_did["policy_label"] = p_lbl
                    r_did["stage"] = "ReducedForm_DML_DID_CityFE"
                    policy_rows.append(r_did)
                    print(
                        f"  [DML-DID CityFE]   {p_col:<18s} -> {y_out:<14s} | {lrn:<12s} | "
                        f"coef={r_did['coef']:+.4f}{r_did['stars']:<3s} (SE={r_did['se']:.4f}, p={r_did['p_val']:.4f}, G_city={r_did['n_clusters']})"
                    )
            # 3. Traditional Firm+Year TWFE-DID (City-clustered) & Stacked DID (City-clustered, Baker et al. 2022)
            r_tw = run_city_clustered_twfe_did(df, y_col="Y_any_t1", treat_col=p_col)
            r_tw["policy_label"] = p_lbl
            r_tw["stage"] = "ReducedForm_TWFE_CityCluster"
            policy_rows.append(r_tw)
            r_st = run_stacked_did_city_cluster(df, y_col="Y_any_t1", start_yr_col=start_col, treat_label=p_col)
            r_st["policy_label"] = p_lbl
            r_st["stage"] = "ReducedForm_StackedDID_CityCluster"
            policy_rows.append(r_st)
            print(
                f"  [TWFE/Stacked]     {p_col:<18s} -> Y_any_t1       | TWFE={r_tw['coef']:+.4f}{r_tw['stars']} (SE={r_tw['se']:.4f}, p={r_tw['p_val']:.4f}) | "
                f"Stacked={r_st['coef']:+.4f}{r_st['stars']} (SE={r_st['se']:.4f}, p={r_st['p_val']:.4f})"
            )
            # 4. Dynamic Event Study Parallel Trends (City-clustered)
            ev_rows, pre_p = run_event_study_city_cluster(df, y_col="Y_any_t1", start_yr_col=start_col, policy_name=p_col)
            event_study_rows.extend(ev_rows)
            print(f"  [Event Study]      {p_col:<18s} -> Y_any_t1       | Joint pre-trend Wald p = {pre_p:.4f}")
            # 5. Policy-Shock PLIV (City FE + City-clustered)
            r_piv = run_dml_pliv(
                df, y_col="Y_any_t1", d_col="D_log_total", z_col=p_col,
                learner_name="LightGBM", n_folds=5, n_rep=3, seed=42, include_svd=False,
                include_province_fe=False, include_city_fe=True, cluster_col="city_id"
            )
            r_piv["policy_label"] = p_lbl
            r_piv["stage"] = "Policy_PLIV_CityFE"
            policy_rows.append(r_piv)
            print(
                f"  [Policy-IV CityFE] {p_col:<18s} -> D -> Y_any_t1 | LightGBM | "
                f"coef={r_piv['coef']:+.4f}{r_piv['stars']:<3s} (SE={r_piv['se']:.4f}, p={r_piv['p_val']:.4f}) | FS_F={r_piv['first_stage_F']:.1f}"
            )

    # -----------------------------------------------------------------------
    # Part B: Multidimensional Robustness Checks
    # -----------------------------------------------------------------------
    print("\n--- Part B.1: Alternative FinTech Measures (MD&A, Per10k, 5 Sub-Dimensions) ---")
    rob_rows = []
    alt_d_specs = [
        ("Alt_D: MD&A Only Excl. Risk (LightGBM)", "D_mda_log", "LightGBM"),
        ("Alt_D: MD&A Only Excl. Risk (RandomForest)", "D_mda_log", "RandomForest"),
        ("Alt_D: MD&A Only Excl. Risk (Lasso)", "D_mda_log", "Lasso"),
        ("Alt_D: Standardized Per 10k Chars (D_per10k)", "D_per10k", "LightGBM"),
        ("SubDim 1: AI Technology (D_AI)", "D_AI", "LightGBM"),
        ("SubDim 2: Big Data Technology (D_BD)", "D_BD", "LightGBM"),
        ("SubDim 3: Cloud Computing (D_CC)", "D_CC", "LightGBM"),
        ("SubDim 4: Blockchain (D_BC)", "D_BC", "LightGBM"),
        ("SubDim 5: Digital/FinTech Applications (D_ADT)", "D_ADT", "LightGBM"),
    ]
    for lbl, d_col, lrn in alt_d_specs:
        r = run_dml_plr(df, y_col="Y_any_t1", d_cols=d_col, learner_name=lrn, n_folds=5, n_rep=3, seed=42)
        r["check_group"] = "Alternative_Treatment"
        r["check_label"] = lbl
        r["sd_d"] = round(float(df[d_col].dropna().std()), 4)
        r["effect_1sd"] = round(float(r["coef"] * r["sd_d"]), 4)
        rob_rows.append(r)
        print(f"  {lbl:<48s}: coef={r['coef']:+.4f}{r['stars']:<3s} (SE={r['se']:.4f}, p={r['p_val']:.4f}, 1SD={r['effect_1sd']:+.4f}, N={r['n_obs']})")
    # Add BH-FDR q-values across the 5 Wu Fei sub-dimensions
    subdim_rows = [r for r in rob_rows if r["check_label"].startswith("SubDim")]
    subdim_qs = bh_fdr([r["p_val"] for r in subdim_rows])
    for r, qv in zip(subdim_rows, subdim_qs):
        r["fdr_q"] = qv

    print("\n--- Part B.2: Violation Type Disaggregation (Disclosure vs Operational) ---")
    for lbl, y_col in [
        ("Outcome: Information Disclosure Violations (Y_disclosure)", "Y_disclosure_t1"),
        ("Outcome: Operational / Fund Violations (Y_operation)", "Y_operation_t1"),
        ("Outcome: Formal Regulatory Sanctions (Y_sanction)", "Y_sanction_t1"),
        ("Outcome: Exchange Inquiry Letters (Y_inquiry)", "Y_inquiry_t1"),
    ]:
        for d_col, d_tag in [("D_log_total", "Full"), ("D_mda_log", "MD&A")]:
            r = run_dml_plr(df, y_col=y_col, d_cols=d_col, learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
            r["check_group"] = "Violation_Type"
            r["check_label"] = f"{lbl} [{d_tag}]"
            rob_rows.append(r)
            print(f"  {r['check_label']:<64s}: coef={r['coef']:+.4f}{r['stars']:<3s} (SE={r['se']:.4f}, p={r['p_val']:.4f})")

    print("\n--- Part C.3: Sample Exclusions (incl. Right-Censoring 2025/2024), K-Folds, Winsorization & Placebo ---")
    yr_max = int(df["year"].max())
    sample_specs = [
        ("Sample: Exclude 2025 Right-Censored (2012-2024)", df[df["year"] <= 2024], "D_log_total", 5),
        ("Sample: Exclude 2024-2025 Recent (2012-2023)", df[df["year"] <= 2023], "D_log_total", 5),
        ("Sample: Exclude ST / *ST Firms", df[df["is_ST"] == 0], "D_log_total", 5),
        ("Sample: Exclude COVID-19 Years (2020-2021)", df[~df["year"].isin([2020, 2021])], "D_log_total", 5),
        ("Sample: Exclude 4 Municipalities (BJ/SH/TJ/CQ)", df[df["IsMunicipality"] == 0], "D_log_total", 5),
        (f"Sample: Post-2014 Standardized Window (2014-{yr_max})", df[df["year"] >= 2014], "D_log_total", 5),
        ("Spec: DoubleML K=3 Cross-Fitting", df, "D_log_total", 3),
        ("Spec: DoubleML K=10 Cross-Fitting", df, "D_log_total", 10),
    ]
    for lbl, sub_df, d_col, kf in sample_specs:
        r = run_dml_plr(sub_df, y_col="Y_any_t1", d_cols=d_col, learner_name="LightGBM", n_folds=kf, n_rep=3, seed=42)
        r["check_group"] = "Sample_and_Spec"
        r["check_label"] = lbl
        rob_rows.append(r)
        print(f"  {lbl:<52s}: coef={r['coef']:+.4f}{r['stars']:<3s} (SE={r['se']:.4f}, p={r['p_val']:.4f}, N={r['n_obs']})")

    # Unwinsorized (0%/100%) and 2%/98% and 5%/95% Winsorization sensitivity
    full_unw_path = PROC_DIR / "full_ashare_financials.parquet"
    if full_unw_path.exists():
        unw_cols = ["Size", "Lev", "ROA", "ROE", "Cash", "CFO", "Growth", "RecRatio", "InvRatio", "FixedRatio", "ATO", "Mfee", "Top1", "Balance"]
        raw_fin = pd.read_parquet(full_unw_path, columns=["stock_code", "year"] + unw_cols).drop_duplicates(["stock_code", "year"])
        df_w0 = df.drop(columns=unw_cols, errors="ignore").merge(raw_fin, on=["stock_code", "year"], how="left")
        rw0 = run_dml_plr(df_w0, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
        rw0["check_group"] = "Sample_and_Spec"
        rw0["check_label"] = "Spec: Unwinsorized Controls (0%/100%)"
        rob_rows.append(rw0)
        print(f"  {rw0['check_label']:<52s}: coef={rw0['coef']:+.4f}{rw0['stars']:<3s} (SE={rw0['se']:.4f}, p={rw0['p_val']:.4f})")

    for q_lo, q_hi, q_lbl in [(0.02, 0.98, "Spec: 2%/98% Winsorized Controls"), (0.05, 0.95, "Spec: 5%/95% Winsorized Controls")]:
        df_wq = df.copy()
        for v in ["Size", "Lev", "ROA", "ROE", "Cash", "CFO", "Growth", "Top1", "Mfee", "ATO"]:
            if v in df_wq.columns and df_wq[v].notna().sum() > 20:
                lo, hi = df_wq[v].quantile([q_lo, q_hi])
                df_wq[v] = df_wq[v].clip(lo, hi)
        rwq = run_dml_plr(df_wq, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
        rwq["check_group"] = "Sample_and_Spec"
        rwq["check_label"] = q_lbl
        rob_rows.append(rwq)
        print(f"  {rwq['check_label']:<52s}: coef={rwq['coef']:+.4f}{rwq['stars']:<3s} (SE={rwq['se']:.4f}, p={rwq['p_val']:.4f})")

    # Exclude contemporary potential mediator controls (Big4_TV, Mfee, ATO)
    r_nomed = run_dml_plr(
        df, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM",
        n_folds=5, n_rep=3, seed=42, exclude_controls=["Big4_TV", "Mfee", "ATO"]
    )
    r_nomed["check_group"] = "Sample_and_Spec"
    r_nomed["check_label"] = "Spec: Excl. Potential Mediator Controls (Big4/Mfee/ATO)"
    rob_rows.append(r_nomed)
    print(f"  {r_nomed['check_label']:<52s}: coef={r_nomed['coef']:+.4f}{r_nomed['stars']:<3s} (SE={r_nomed['se']:.4f}, p={r_nomed['p_val']:.4f})")

    # Strict In-Fold TF-IDF + SVD(20) zero-leakage sensitivity check
    r_infold = run_infold_svd_dml_check(df, y_col="Y_any_t1", d_col="D_log_total", n_folds=5, seed=42)
    if r_infold is not None:
        rob_rows.append(r_infold)
        print(f"  {r_infold['check_label']:<52s}: coef={r_infold['coef']:+.4f}{r_infold['stars']:<3s} (SE={r_infold['se']:.4f}, p={r_infold['p_val']:.4f})")

    # Placebo test: Future D_{i,t+2} predicting earlier Y_{i,t+1}
    r_pl = run_dml_plr(df, y_col="Y_any_t1", d_cols="D_lead2_placebo", learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
    r_pl["check_group"] = "Placebo"
    r_pl["check_label"] = "Placebo: Future Lead D_{i,t+2} -> Past Y_{i,t+1}"
    rob_rows.append(r_pl)
    print(f"  {r_pl['check_label']:<52s}: coef={r_pl['coef']:+.4f}{r_pl['stars']:<3s} (SE={r_pl['se']:.4f}, p={r_pl['p_val']:.4f}, N={r_pl['n_obs']})")

    out_obj = {
        "pliv_results": pliv_rows,
        "policy_shock_results": policy_rows,
        "policy_event_study": event_study_rows,
        "robustness_results": rob_rows,
        "script05_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(TAB_DIR / "robustness_pliv_results.json", "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    pd.DataFrame(pliv_rows).to_csv(TAB_DIR / "Table5a_pliv_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(policy_rows).to_csv(TAB_DIR / "Table5c_policy_shock_did.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(event_study_rows).to_csv(TAB_DIR / "Table5d_policy_event_study.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rob_rows).to_csv(TAB_DIR / "Table5b_robustness_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n================ STEP 5 COMPLETE ({out_obj['script05_elapsed_sec']}s) ================")


if __name__ == "__main__":
    main()
