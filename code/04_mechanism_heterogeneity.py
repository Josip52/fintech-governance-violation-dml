# -*- coding: utf-8 -*-
"""
04_mechanism_heterogeneity.py
-----------------------------
Step 4 of Empirical Pipeline:
  Part A: Three Competing Mechanisms Comparison (aligned with question.md):
    (1) Information Governance & Information Asymmetry Alleviation:
        - |DA| (Modified Jones discretionary accruals, full 2012-2024 sample)
        - Analyst (Eastmoney analyst research coverage, 2018-2024 API-covered sample)
    (2) Internal Control & Corporate Governance Reinforcement:
        - IC_Index (composite IC & governance index)
        - IC_Clean (clean audit opinion & no material IC defect)
        - Mfee (management expense ratio / agency cost)
        - Complementarity vs Substitution check (Strong vs Weak IC subgroups)
    (3) Competing Mechanism: Technological Complexity & Concept Hype / Regulatory Arbitrage:
        - Joint DoubleML-PLR decomposition: Substantive MD&A (D_mda_log) vs Hype Gap (D_hype_gap)
        - Joint DoubleML-PLR decomposition: Substantive MD&A (D_mda_log) vs Risk Warning (D_risk_log)
        - Subgroup comparison: Substantive vs High-Hype adopters across Y_any, Y_inquiry, Y_sanction
  Part B: Subgroup Heterogeneity & Individual-Level CATE Analysis:
    - Subsample DoubleML-PLR across Ownership (SOE/Non-SOE), Size (Large/Small),
      Regulatory Cycle (2012-2019 vs 2020-2024), Tech Attribute (HighTech vs Non-HighTech),
      Region (East vs Central/West), and Internal Control (Strong vs Weak)
    - Best Linear Projection (BLP) heterogeneity test (firm-clustered SE)
    - Cross-fitted R-Learner (Nie & Wager, 2021) CATE estimation & summary by subgroups/quantiles
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from dml_utils import run_dml_plr, sig_stars

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL_T = 0.5 * (_GL_X + 1.0)
_GL_WT = 0.5 * _GL_W


def _bvn_cdf_and_grads(a, b, rho):
    """Exact vectorized bivariate normal CDF Phi_2(a, b; rho) and Plackett partial derivatives."""
    s = math.sqrt(max(1.0 - rho * rho, 1e-12))
    # Integrate over the smaller bound for numerical stability in the upper tail
    a_min = np.minimum(a, b)
    b_max = np.maximum(a, b)
    pa_min = ndtr(a_min)
    u = np.clip(pa_min[:, None] * _GL_T[None, :], 1e-15, 1.0 - 1e-15)
    z = ndtri(u)
    inner = ndtr((b_max[:, None] - rho * z) / s)
    phi2 = pa_min * (inner @ _GL_WT)
    phi2 = np.clip(phi2, 1e-12, 1.0 - 1e-12)

    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    pdf_a = inv_sqrt2pi * np.exp(-0.5 * np.clip(a * a, 0.0, 700.0))
    pdf_b = inv_sqrt2pi * np.exp(-0.5 * np.clip(b * b, 0.0, 700.0))
    d_da = pdf_a * ndtr((b - rho * a) / s)
    d_db = pdf_b * ndtr((a - rho * b) / s)
    expo = np.clip((a * a - 2.0 * rho * a * b + b * b) / (2.0 * s * s), 0.0, 700.0)
    d_drho = (1.0 / (2.0 * math.pi * s)) * np.exp(-expo)
    return phi2, d_da, d_db, d_drho


def run_partial_obs_bivariate_probit(df, y_col="Y_any_t1", d_col="D_log_total"):
    """
    Poirier (1980) / Wang et al. (2010) / Xu Xixiong et al. (2021)
    Partial Observability Bivariate Probit MLE with exact analytical Plackett gradient
    and firm-clustered sandwich standard errors.
      Observed: Z = Fraud * Detect, P(Z=1) = Phi_2(X1 * beta_F, X2 * beta_D; rho).
    """
    common_cols = [d_col, "Size", "Lev", "ROA", "Loss", "Growth", "ListAge", "Post2020", "HighTech"]
    prop_excl = ["SOE", "Top1", "Balance", "Dual", "Big4_TV", "IC_Clean", "Mfee", "SA"]
    det_excl = ["InstHold", "InstCount", "East", "IndVioRate", "RecRatio"]

    sub = df.copy()
    sub["Post2020"] = (sub["year"] >= 2020).astype(float)
    if "Big4_TV" not in sub.columns and "Big4" in sub.columns:
        sub["Big4_TV"] = sub["Big4"]

    all_need = [y_col, "stock_code"] + common_cols + prop_excl + det_excl
    sub = sub.dropna(subset=[y_col, d_col, "Size", "Lev", "ROA"]).copy()
    for c in common_cols + prop_excl + det_excl:
        if c not in sub.columns:
            sub[c] = 0.0
        med = sub[c].median()
        sub[c] = sub[c].fillna(0.0 if pd.isna(med) else med).astype(float)

    # Standardize continuous control covariates (keep d_col and binary indicators in native units)
    binary_set = {d_col, "Loss", "Post2020", "HighTech", "SOE", "Dual", "Big4_TV", "IC_Clean", "East"}
    for c in set(common_cols + prop_excl + det_excl):
        if c not in binary_set:
            sd = sub[c].std()
            if sd > 1e-8:
                sub[c] = (sub[c] - sub[c].mean()) / sd

    x1_cols = common_cols + prop_excl
    x2_cols = common_cols + det_excl
    X1 = np.column_stack([np.ones(len(sub)), sub[x1_cols].to_numpy(float)])
    X2 = np.column_stack([np.ones(len(sub)), sub[x2_cols].to_numpy(float)])
    y = sub[y_col].to_numpy(float)
    firms = pd.Categorical(sub["stock_code"]).codes
    k1, k2 = X1.shape[1], X2.shape[1]

    # Single-equation Probit warm starts
    try:
        p1 = sm.Probit(y, X1).fit(disp=False, maxiter=100).params
    except Exception:
        p1 = np.zeros(k1)
    try:
        p2 = sm.Probit(y, X2).fit(disp=False, maxiter=100).params
    except Exception:
        p2 = np.zeros(k2)

    n_obs_f = float(len(y))

    def mean_nll_and_grad(theta):
        b1 = theta[:k1]
        b2 = theta[k1:k1 + k2]
        eta = float(np.clip(theta[-1], -4.0, 4.0))
        th = math.tanh(eta)
        rho = 0.90 * th
        drho_deta = 0.90 * (1.0 - th * th)

        a = np.clip(X1 @ b1, -8.0, 8.0)
        b = np.clip(X2 @ b2, -8.0, 8.0)
        P, d_da, d_db, d_drho = _bvn_cdf_and_grads(a, b, rho)
        nll = -float(np.sum(y * np.log(P) + (1.0 - y) * np.log(1.0 - P)))
        w = (y - P) / (P * (1.0 - P))
        g1 = -(X1.T @ (w * d_da))
        g2 = -(X2.T @ (w * d_db))
        g_eta = -float(np.sum(w * d_drho) * drho_deta)
        grad = np.concatenate([g1, g2, [g_eta]])
        return nll / n_obs_f, grad / n_obs_f

    best_opt = None
    # Multi-start over correlation & initial scaling to avoid local optima
    starts = [
        np.concatenate([p1 * 0.7, np.r_[0.5, p2[1:] * 0.5], [0.0]]),
        np.concatenate([np.r_[0.5, p1[1:] * 0.5], p2 * 0.7, [0.3]]),
        np.concatenate([p1 * 0.6, p2 * 0.6, [-0.3]]),
        np.concatenate([np.r_[0.2, np.zeros(k1 - 1)], np.r_[0.2, np.zeros(k2 - 1)], [0.0]]),
    ]
    bounds = [(-15.0, 15.0)] * (k1 + k2) + [(-3.0, 3.0)]
    for st in starts:
        opt = minimize(
            mean_nll_and_grad, st, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-6}
        )
        if np.isfinite(opt.fun) and (best_opt is None or opt.fun < best_opt.fun):
            best_opt = opt

    theta_hat = best_opt.x
    b1_hat = theta_hat[:k1]
    b2_hat = theta_hat[k1:k1 + k2]
    eta_hat = float(np.clip(theta_hat[-1], -4.0, 4.0))
    rho_hat = 0.90 * math.tanh(eta_hat)
    drho_deta = 0.90 * (1.0 - math.tanh(eta_hat) ** 2)

    # Exact observation-level scores & central-difference Hessian of total NLL (= n_obs * mean_NLL)
    a_hat = np.clip(X1 @ b1_hat, -8.0, 8.0)
    b_hat = np.clip(X2 @ b2_hat, -8.0, 8.0)
    P_hat, d_da, d_db, d_drho = _bvn_cdf_and_grads(a_hat, b_hat, rho_hat)
    w_hat = (y - P_hat) / (P_hat * (1.0 - P_hat))
    scores = np.column_stack([
        (w_hat * d_da)[:, None] * X1,
        (w_hat * d_db)[:, None] * X2,
        (w_hat * d_drho * drho_deta)[:, None],
    ])

    p_dim = len(theta_hat)
    H = np.zeros((p_dim, p_dim), dtype=float)
    eps = 1e-5
    for j in range(p_dim):
        e_j = np.zeros(p_dim)
        e_j[j] = eps
        _, gp = mean_nll_and_grad(theta_hat + e_j)
        _, gm = mean_nll_and_grad(theta_hat - e_j)
        H[:, j] = n_obs_f * (gp - gm) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    H_inv = np.linalg.pinv(H, rcond=1e-10)

    # Firm-clustered meat matrix
    uniq_f = np.unique(firms)
    G = len(uniq_f)
    meat = np.zeros((p_dim, p_dim), dtype=float)
    for fid in uniq_f:
        sg = scores[firms == fid].sum(axis=0)
        meat += np.outer(sg, sg)
    # Small-sample cluster adjustment G / (G - 1)
    vcov = (G / max(G - 1, 1)) * (H_inv @ meat @ H_inv)
    se_all = np.sqrt(np.maximum(np.diag(vcov), 1e-12))

    # Index 1 in both X1 and X2 is d_col (index 0 is intercept)
    bf_d, se_bf_d = float(b1_hat[1]), float(se_all[1])
    bd_d, se_bd_d = float(b2_hat[1]), float(se_all[k1 + 1])
    z_f = bf_d / se_bf_d
    z_d = bd_d / se_bd_d
    p_f = float(2 * (1 - norm.cdf(abs(z_f))))
    p_d = float(2 * (1 - norm.cdf(abs(z_d))))

    # Average Partial Effects
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    ape_fraud = float(np.mean(inv_sqrt2pi * np.exp(-0.5 * a_hat * a_hat) * bf_d))
    ape_detect = float(np.mean(inv_sqrt2pi * np.exp(-0.5 * b_hat * b_hat) * bd_d))
    ape_obs = float(np.mean(d_da * bf_d + d_db * bd_d))

    # Log-likelihood & McFadden pseudo-R2
    ll = -float(best_opt.fun) * n_obs_f
    pbar = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    ll0 = float(len(y) * (pbar * math.log(pbar) + (1.0 - pbar) * math.log(1.0 - pbar)))
    pseudo_r2 = 1.0 - ll / ll0

    return {
        "outcome": y_col,
        "treatment": d_col,
        "n_obs": int(len(sub)),
        "n_firms": int(G),
        "converged": bool(best_opt.success),
        "loglik": round(ll, 2),
        "pseudo_r2": round(pseudo_r2, 4),
        "rho": round(rho_hat, 4),
        "se_rho": round(float(se_all[-1] * drho_deta), 4),
        "beta_Fraud_D": round(bf_d, 4),
        "se_Fraud_D": round(se_bf_d, 4),
        "ci_low_Fraud_D": round(bf_d - 1.96 * se_bf_d, 4),
        "ci_high_Fraud_D": round(bf_d + 1.96 * se_bf_d, 4),
        "z_Fraud_D": round(z_f, 3),
        "p_Fraud_D": round(p_f, 4),
        "stars_Fraud_D": sig_stars(p_f),
        "APE_Fraud_D": round(ape_fraud, 4),
        "beta_Detect_D": round(bd_d, 4),
        "se_Detect_D": round(se_bd_d, 4),
        "ci_low_Detect_D": round(bd_d - 1.96 * se_bd_d, 4),
        "ci_high_Detect_D": round(bd_d + 1.96 * se_bd_d, 4),
        "z_Detect_D": round(z_d, 3),
        "p_Detect_D": round(p_d, 4),
        "stars_Detect_D": sig_stars(p_d),
        "APE_Detect_D": round(ape_detect, 4),
        "APE_Observed_D": round(ape_obs, 4),
        "mean_P_Fraud": round(float(ndtr(a_hat).mean()), 4),
        "mean_P_Detect": round(float(ndtr(b_hat).mean()), 4),
        "mean_P_Obs": round(float(P_hat.mean()), 4),
    }

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
TAB_DIR = BASE_DIR / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR adjusted q-values."""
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


def run_dml_mechanism_step1(df, d_col, m_col, learner_name="LightGBM", exclude_extra=None, seed=42):
    """
    Two-step causal mechanism test (Jiang Ting, 2022, China Industrial Economics) within DoubleML-PLR:
      Cleanly estimate D -> M ONLY (strictly avoiding bad-control Y ~ D + M regression).
      Removes any control variables that overlap with or construct M (e.g., Big4_TV, IndDirCount, Mfee for IC_Index).
    """
    sub = df.dropna(subset=[d_col, m_col, "Size", "Lev", "ROA"]).copy()
    overlap_map = {
        "IC_Index": ["IC_Index", "Big4_TV", "IndDirCount", "Mfee", "IC_Clean"],
        "IC_Clean": ["IC_Clean"],
        "Mfee": ["Mfee"],
        "ATO": ["ATO"],
        "AbsDA": ["AbsDA"],
        "InstHold": ["InstHold"],
        "InstCount": ["InstCount"],
        "SA": ["SA"],
    }
    excl = list(set((exclude_extra or []) + overlap_map.get(m_col, [m_col])))

    res_a = run_dml_plr(
        sub, y_col=m_col, d_cols=d_col, learner_name=learner_name,
        exclude_controls=excl, seed=seed, n_folds=5, n_rep=3
    )
    sd_m = float(sub[m_col].std())
    sd_d = float(sub[d_col].std())
    coef_per_sd_d = res_a["coef"] * sd_d
    coef_in_sd_m = coef_per_sd_d / sd_m if sd_m > 1e-12 else 0.0
    return {
        "mediator": m_col,
        "excluded_overlapping_controls": sorted(excl),
        "n_obs": res_a["n_obs"],
        "n_firms": res_a["n_firms"],
        "sd_m": round(sd_m, 4),
        "coef": round(res_a["coef"], 5),
        "se": round(res_a["se"], 5),
        "t_stat": round(res_a["t_stat"], 3),
        "p_val": round(res_a["p_val"], 4),
        "stars": res_a["stars"],
        "ci_low": round(res_a["ci_low"], 5),
        "ci_high": round(res_a["ci_high"], 5),
        "effect_1sd_D_in_sd_M": round(coef_in_sd_m, 4),
        "r2_ml_l": res_a["r2_ml_l"],
        "r2_ml_m": res_a["r2_ml_m"],
    }


def run_predetermined_ic_moderation(df, y_col="Y_any_t1", d_col="D_log_total", seed=42):
    """
    Exogenous pre-determined (t-1) internal control moderation test:
      Y_tilde ~ D_tilde + D_tilde * IC_Index_{t-1} (firm-clustered SE), avoiding contemporary bad-control bias.
    """
    sub = df.dropna(subset=[y_col, d_col, "IC_Index_lag1", "Size", "Lev", "ROA"]).copy()
    _, model, design, _ = run_dml_plr(
        sub, y_col=y_col, d_cols=d_col, learner_name="LightGBM",
        n_folds=5, n_rep=3, seed=seed, extra_x_cols=["IC_Index_lag1"], return_object=True
    )
    y_tilde = design[y_col].to_numpy(float) - model.predictions["ml_l"][:, :, 0].mean(axis=1)
    d_tilde = design[d_col].to_numpy(float) - model.predictions["ml_m"][:, :, 0].mean(axis=1)
    merged = design[["stock_code", "year", "firm_id"]].merge(
        sub[["stock_code", "year", "IC_Index_lag1"]], on=["stock_code", "year"], how="left"
    )
    w = merged["IC_Index_lag1"].to_numpy(float)
    w_c = w - np.mean(w)
    X = pd.DataFrame({"D": d_tilde, "D_x_IC_lag1": d_tilde * w_c})
    fit = sm.OLS(y_tilde, X).fit(cov_type="cluster", cov_kwds={"groups": design["firm_id"].to_numpy()})
    # Conditional marginal effects at P25, Mean, P75 of IC_Index_lag1
    p25, med_w, p75 = np.percentile(w_c, [25, 50, 75])
    cov = fit.cov_params().to_numpy()
    b0, b1 = float(fit.params["D"]), float(fit.params["D_x_IC_lag1"])
    cond = {}
    for tag, wv in [("P25", p25), ("Mean", 0.0), ("P75", p75)]:
        eff = b0 + b1 * wv
        se_eff = math.sqrt(max(cov[0, 0] + (wv ** 2) * cov[1, 1] + 2 * wv * cov[0, 1], 1e-12))
        cond[tag] = {"w_centered": round(float(wv), 4), "effect": round(eff, 4), "se": round(se_eff, 4)}
    return {
        "n_obs": int(len(design)),
        "n_firms": int(design["firm_id"].nunique()),
        "main_D_coef": round(b0, 4),
        "main_D_se": round(float(fit.bse["D"]), 4),
        "main_D_p": round(float(fit.pvalues["D"]), 4),
        "inter_coef": round(b1, 4),
        "inter_se": round(float(fit.bse["D_x_IC_lag1"]), 4),
        "inter_p": round(float(fit.pvalues["D_x_IC_lag1"]), 4),
        "inter_ci_low": round(b1 - 1.96 * float(fit.bse["D_x_IC_lag1"]), 4),
        "inter_ci_high": round(b1 + 1.96 * float(fit.bse["D_x_IC_lag1"]), 4),
        "conditional_effects": cond,
    }


def firm_clustered_group_diff_test(df, group_mask, y_col="Y_any_t1", d_col="D_log_total", seed=42, n_boot=1000):
    """
    Valid cross-group coefficient difference test accounting for firms appearing in BOTH groups
    (e.g., time-varying Size, RegCycle, ICStrength, HighHype):
      1. Full-sample orthogonalized residual interaction (Y_tilde ~ D_tilde * G1 + D_tilde * G2, firm-clustered SE)
      2. 1,000-rep firm-clustered bootstrap difference (resampling firms jointly across both groups)
    """
    sub = df.copy()
    sub["_grp1"] = group_mask.astype(int)
    _, model, design, _ = run_dml_plr(
        sub, y_col=y_col, d_cols=d_col, learner_name="LightGBM",
        n_folds=5, n_rep=3, seed=seed, return_object=True
    )
    y_tilde = design[y_col].to_numpy(float) - model.predictions["ml_l"][:, :, 0].mean(axis=1)
    d_tilde = design[d_col].to_numpy(float) - model.predictions["ml_m"][:, :, 0].mean(axis=1)
    merged = design[["stock_code", "year", "firm_id"]].merge(
        sub[["stock_code", "year", "_grp1"]], on=["stock_code", "year"], how="left"
    )
    g1 = merged["_grp1"].to_numpy(float)
    firms = design["firm_id"].to_numpy()

    X_int = pd.DataFrame({"D_base": d_tilde, "D_x_G1": d_tilde * g1})
    fit = sm.OLS(y_tilde, X_int).fit(cov_type="cluster", cov_kwds={"groups": firms})
    inter_diff = float(fit.params["D_x_G1"])
    inter_se = float(fit.bse["D_x_G1"])
    inter_p = float(fit.pvalues["D_x_G1"])

    # Firm-clustered bootstrap (1,000 reps) on orthogonalized residual subgroup slopes
    uniq_firms = np.unique(firms)
    firm_to_idx = {fid: np.where(firms == fid)[0] for fid in uniq_firms}
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot)
    for b in range(n_boot):
        sampled = rng.choice(uniq_firms, size=len(uniq_firms), replace=True)
        idx = np.concatenate([firm_to_idx[fid] for fid in sampled])
        yt, dt, gg = y_tilde[idx], d_tilde[idx], g1[idx]
        m1 = gg == 1
        m0 = gg == 0
        b1 = np.dot(dt[m1], yt[m1]) / (np.dot(dt[m1], dt[m1]) + 1e-12)
        b0 = np.dot(dt[m0], yt[m0]) / (np.dot(dt[m0], dt[m0]) + 1e-12)
        boot_diffs[b] = b1 - b0
    boot_p = float(2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))
    return {
        "inter_diff": round(inter_diff, 5),
        "inter_se": round(inter_se, 5),
        "inter_p": round(inter_p, 4),
        "inter_stars": sig_stars(inter_p),
        "boot1000_p": round(boot_p, 4),
        "boot1000_ci_low": round(float(np.percentile(boot_diffs, 2.5)), 5),
        "boot1000_ci_high": round(float(np.percentile(boot_diffs, 97.5)), 5),
    }


def estimate_cate_and_blp(df, y_col="Y_any_t1", d_col="D_log_total", seed=42):
    """
    1. Fit firm-clustered DoubleML-PLR (LightGBM, 5-fold, 3-rep) to obtain orthogonalized residuals
       Y_tilde = Y - l_hat(X), D_tilde = D - m_hat(X).
    2. Best Linear Projection (BLP) of CATE tau(Z) on key firm/institutional moderators Z
       (firm-clustered SE).
    3. Cross-fitted R-Learner (Nie & Wager, 2021) using sample-weighted RandomForest on
       pseudo-outcome Y_tilde / D_tilde with weights D_tilde^2 (clipping tiny |D_tilde| < 0.05).
    """
    base_res, model, design, _ = run_dml_plr(
        df, y_col=y_col, d_cols=d_col, learner_name="LightGBM",
        n_folds=5, n_rep=3, seed=seed, return_object=True
    )
    y_tilde = design[y_col].to_numpy(float) - model.predictions["ml_l"][:, :, 0].mean(axis=1)
    d_tilde = design[d_col].to_numpy(float) - model.predictions["ml_m"][:, :, 0].mean(axis=1)

    # Align moderator Z variables from df
    merged = design[["stock_code", "year", "firm_id"]].merge(
        df[["stock_code", "year", "Size", "SOE", "Lev", "ROA", "HighTech", "East", "IC_Index", "ListAge", "D_hype_gap"]],
        on=["stock_code", "year"], how="left"
    )
    merged["Post2020"] = (merged["year"] >= 2020).astype(float)
    z_cols = ["Size", "SOE", "Lev", "ROA", "HighTech", "East", "Post2020", "IC_Index"]
    Z_df = merged[z_cols].copy()
    for c in z_cols:
        Z_df[c] = Z_df[c].fillna(Z_df[c].median()).astype(float)
    Z_centered = Z_df - Z_df.mean()

    # BLP regression: Y_tilde ~ D_tilde + D_tilde * Z_centered (no intercept, firm-clustered SE)
    X_blp = pd.DataFrame({"ATE_D": d_tilde})
    for c in z_cols:
        X_blp[f"D_x_{c}"] = d_tilde * Z_centered[c].to_numpy(float)
    blp_fit = sm.OLS(y_tilde, X_blp).fit(
        cov_type="cluster", cov_kwds={"groups": design["firm_id"].to_numpy()}
    )
    blp_rows = []
    for col in X_blp.columns:
        blp_rows.append({
            "term": col,
            "coef": round(float(blp_fit.params[col]), 5),
            "se": round(float(blp_fit.bse[col]), 5),
            "t_stat": round(float(blp_fit.tvalues[col]), 3),
            "p_val": round(float(blp_fit.pvalues[col]), 4),
            "ci_low": round(float(blp_fit.params[col] - 1.96 * blp_fit.bse[col]), 5),
            "ci_high": round(float(blp_fit.params[col] + 1.96 * blp_fit.bse[col]), 5),
            "stars": sig_stars(float(blp_fit.pvalues[col])),
        })
    # BH-FDR q-values across the 8 interaction terms (excluding ATE_D)
    inter_q = bh_fdr([r["p_val"] for r in blp_rows[1:]])
    blp_rows[0]["fdr_q"] = None
    for r, qv in zip(blp_rows[1:], inter_q):
        r["fdr_q"] = qv

    # Cross-fitted R-Learner (firm-grouped 5-fold)
    gkf = GroupKFold(n_splits=5)
    Z_mat = Z_df.to_numpy(float)
    firms = design["firm_id"].to_numpy()
    cate_oof = np.zeros(len(design), dtype=float)
    valid_w = np.abs(d_tilde) >= 0.05  # stabilize pseudo-outcome ratio
    for tr, te in gkf.split(Z_mat, y_tilde, groups=firms):
        tr_v = tr[valid_w[tr]]
        pseudo_y = y_tilde[tr_v] / d_tilde[tr_v]
        # Winsorize extreme pseudo-outcomes for tree stability
        lo, hi = np.percentile(pseudo_y, [1, 99])
        pseudo_y = np.clip(pseudo_y, lo, hi)
        weights = d_tilde[tr_v] ** 2
        rf = RandomForestRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=40,
            max_features="sqrt", random_state=seed, n_jobs=4
        )
        rf.fit(Z_mat[tr_v], pseudo_y, sample_weight=weights)
        cate_oof[te] = rf.predict(Z_mat[te])

    cate_df = merged.copy()
    cate_df["Y_tilde"] = y_tilde
    cate_df["D_tilde"] = d_tilde
    cate_df["cate_hat"] = cate_oof
    cate_df.to_parquet(PROC_DIR / "cate_predictions.parquet", index=False)

    cate_summary = {
        "n_obs": int(len(cate_df)),
        "cate_mean": round(float(cate_oof.mean()), 5),
        "cate_sd": round(float(cate_oof.std()), 5),
        "cate_p10": round(float(np.percentile(cate_oof, 10)), 5),
        "cate_p25": round(float(np.percentile(cate_oof, 25)), 5),
        "cate_median": round(float(np.median(cate_oof)), 5),
        "cate_p75": round(float(np.percentile(cate_oof, 75)), 5),
        "cate_p90": round(float(np.percentile(cate_oof, 90)), 5),
        "share_negative_cate": round(float((cate_oof < 0).mean()), 4),
        "by_HighTech": {
            "HighTech_mean": round(float(cate_df.loc[cate_df["HighTech"] == 1, "cate_hat"].mean()), 5),
            "NonHighTech_mean": round(float(cate_df.loc[cate_df["HighTech"] == 0, "cate_hat"].mean()), 5),
        },
        "by_SOE": {
            "SOE_mean": round(float(cate_df.loc[cate_df["SOE"] == 1, "cate_hat"].mean()), 5),
            "NonSOE_mean": round(float(cate_df.loc[cate_df["SOE"] == 0, "cate_hat"].mean()), 5),
        },
        "by_Post2020": {
            "Pre2020_mean": round(float(cate_df.loc[cate_df["Post2020"] == 0, "cate_hat"].mean()), 5),
            "Post2020_mean": round(float(cate_df.loc[cate_df["Post2020"] == 1, "cate_hat"].mean()), 5),
        },
        "by_Size_quartile": {
            f"Q{q+1}": round(float(g["cate_hat"].mean()), 5)
            for q, (_, g) in enumerate(cate_df.groupby(pd.qcut(cate_df["Size"], 4, labels=False)))
        },
    }
    return blp_rows, cate_summary


def main():
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "firm_year_panel.parquet")
    print(f"[Step 4] Loaded panel: {len(df)} firm-years, {df['stock_code'].nunique()} firms.")

    # -----------------------------------------------------------------------
    # Part A: Three Competing Mechanisms (Strict Two-Step Jiang Ting 2022 + Joint Decomposition)
    # -----------------------------------------------------------------------
    print("\n--- Part A.1 & A.2: Two-Step Mechanism Tests (D -> M ONLY, No Bad-Control Y~D+M) ---")
    yr_span = f"{int(df['year'].min())}-{int(df['year'].max())}"
    mech1_rows = []
    for m_col, m_lbl in [
        ("AbsDA", f"Mechanism 1: Info Asymmetry (|DA|, {yr_span})"),
        ("InstHold", f"Mechanism 1: Institutional Ownership (InstHold, {yr_span})"),
        ("InstCount", f"Mechanism 1: Institutional Investor Count (InstCount, {yr_span})"),
    ]:
        rm = run_dml_mechanism_step1(df, "D_log_total", m_col)
        rm["mechanism"] = m_lbl
        mech1_rows.append(rm)
        print(f"  [Step1 D->M] {m_col:<10s}: coef={rm['coef']:+.4f}{rm['stars']:<3s} (SE={rm['se']:.4f}, p={rm['p_val']:.4f}, 95%CI=[{rm['ci_low']:+.4f}, {rm['ci_high']:+.4f}], 1SD_D->SD_M={rm['effect_1sd_D_in_sd_M']:+.3f})")

    mech2_rows = []
    for m_col, lbl in [
        ("IC_Index", "Mechanism 2: IC & Governance Composite (IC_Index, excl. overlapping controls)"),
        ("IC_Clean", "Mechanism 2: Clean Audit & No Material IC Defect (IC_Clean)"),
        ("Mfee", "Mechanism 2: Agency Cost / Management Expense Ratio (Mfee)"),
        ("ATO", "Mechanism 2: Asset Turnover / Governance Efficiency (ATO)"),
        ("SA", "Supplemental (Dong et al. 2024): Financing Constraints (SA)"),
    ]:
        rm = run_dml_mechanism_step1(df, "D_log_total", m_col)
        rm["mechanism"] = lbl
        mech2_rows.append(rm)
        print(f"  [Step1 D->M] {m_col:<10s}: coef={rm['coef']:+.4f}{rm['stars']:<3s} (SE={rm['se']:.4f}, p={rm['p_val']:.4f}, 95%CI=[{rm['ci_low']:+.4f}, {rm['ci_high']:+.4f}], 1SD_D->SD_M={rm['effect_1sd_D_in_sd_M']:+.3f})")

    # BH-FDR across all 8 two-step mechanism tests
    all_mech12 = mech1_rows + mech2_rows
    q_mech = bh_fdr([r["p_val"] for r in all_mech12])
    for r, qv in zip(all_mech12, q_mech):
        r["fdr_q"] = qv

    # Pre-determined (t-1) IC_Index moderation test
    ic_mod = run_predetermined_ic_moderation(df, y_col="Y_any_t1", d_col="D_log_total", seed=42)
    print(f"  [Pre-determined IC_lag1 Moderation] main_D={ic_mod['main_D_coef']:+.4f} (p={ic_mod['main_D_p']:.4f}) | D x IC_lag1={ic_mod['inter_coef']:+.4f} (SE={ic_mod['inter_se']:.4f}, p={ic_mod['inter_p']:.4f})")

    print("\n--- Part A.3: Mechanism 3 (Competing: Technological Complexity & Concept Hype / Risk Warning) ---")
    mech3_joint = []
    df_mda = df.dropna(subset=["D_mda_log", "D_hype_gap", "D_risk_log"]).copy()
    for yc in ["Y_any_t1", "Y_count_log_t1", "Y_sanction_t1", "Y_inquiry_t1", "Y_disclosure_t1", "Y_operation_t1"]:
        res_pair = run_dml_plr(df_mda, y_col=yc, d_cols=["D_mda_log", "D_hype_gap"], learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
        for item in res_pair:
            item["spec"] = "Joint_MDA_vs_HypeGap"
            mech3_joint.append(item)
        print(
            f"  [Joint MDA vs HypeGap] Y={yc:<15s} | MDA={res_pair[0]['coef']:+.4f}{res_pair[0]['stars']} (p={res_pair[0]['p_val']:.4f}) | "
            f"HypeGap={res_pair[1]['coef']:+.4f}{res_pair[1]['stars']} (p={res_pair[1]['p_val']:.4f})"
        )
        res_pair2 = run_dml_plr(df_mda, y_col=yc, d_cols=["D_mda_log", "D_risk_log"], learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
        for item in res_pair2:
            item["spec"] = "Joint_MDA_vs_RiskSection"
            mech3_joint.append(item)

    # Subgroup check among FinTech adopters WITH formal firm-clustered group-difference test!
    adopters = df_mda[df_mda["freq_total"] > 0].copy()
    med_hype = adopters["D_hype_gap"].median()
    mech3_subgroups = []
    for yc in ["Y_any_t1", "Y_inquiry_t1", "Y_sanction_t1"]:
        high_mask = adopters["D_hype_gap"] > med_hype
        diff_res = firm_clustered_group_diff_test(adopters, high_mask, y_col=yc, d_col="D_log_total", seed=42, n_boot=1000)
        for gname, gsub in [
            ("Substantive_Adopters (HypeGap <= Median)", adopters[~high_mask]),
            ("HighHype_Adopters (HypeGap > Median)", adopters[high_mask]),
        ]:
            r = run_dml_plr(gsub, y_col=yc, d_cols="D_log_total", learner_name="LightGBM", n_folds=5, n_rep=3, seed=42)
            r["group"] = gname
            r.update({f"pair_{k}": v for k, v in diff_res.items()})
            mech3_subgroups.append(r)
            print(f"  [{gname[:20]:<20s}] Y={yc:<14s} | coef={r['coef']:+.4f}{r['stars']} (SE={r['se']:.4f}, p={r['p_val']:.4f}, N={r['n_obs']}) | diff_p={diff_res['inter_p']:.4f} (boot_p={diff_res['boot1000_p']:.4f})")

    # -----------------------------------------------------------------------
    # Part A.4: Partial Observability Bivariate Probit (Poirier 1980 / Xu et al. 2021)
    # -----------------------------------------------------------------------
    print("\n--- Part A.4: Partial Observability Bivariate Probit (Ex-Ante Propensity vs Ex-Post Detection) ---")
    biprobit_rows = []
    for yc in ["Y_any_t1", "Y_sanction_t1", "Y_inquiry_t1"]:
        bp = run_partial_obs_bivariate_probit(df, y_col=yc, d_col="D_log_total")
        biprobit_rows.append(bp)
        print(
            f"  [BiProbit] Y={yc:<14s} | Fraud beta={bp['beta_Fraud_D']:+.4f}{bp['stars_Fraud_D']:<3s} (p={bp['p_Fraud_D']:.4f}, 95%CI=[{bp['ci_low_Fraud_D']:+.4f},{bp['ci_high_Fraud_D']:+.4f}]) | "
            f"Detect beta={bp['beta_Detect_D']:+.4f}{bp['stars_Detect_D']:<3s} (p={bp['p_Detect_D']:.4f}, 95%CI=[{bp['ci_low_Detect_D']:+.4f},{bp['ci_high_Detect_D']:+.4f}]) | "
            f"rho={bp['rho']:+.3f} (conv={bp['converged']})"
        )

    # -----------------------------------------------------------------------
    # Part B: Subgroup Heterogeneity (with Valid Firm-Clustered Diff Test & BH-FDR) & CATE
    # -----------------------------------------------------------------------
    print("\n--- Part B.1: Subgroup Heterogeneity (Valid Cross-Group Firm-Clustered Interaction + Bootstrap 1000) ---")
    size_med = df.groupby("year")["Size"].transform("median")
    ic_med = df.groupby("year")["IC_Index"].transform("median")
    yr_max = int(df["year"].max())

    splits = [
        ("Ownership", "SOE (国企)", df["SOE"] == 1, "Non-SOE (民企/非国企)", ["SOE"]),
        ("FirmSize", "Large Firms (Size >= Med)", df["Size"] >= size_med, "Small Firms (Size < Med)", []),
        ("RegCycle", "Pre-2020 (2012-2019)", df["year"] <= 2019, f"Post-2020 (2020-{yr_max})", []),
        ("TechAttr", "High-Tech Industry", df["HighTech"] == 1, "Non-High-Tech Industry", []),
        ("Region", "Eastern Region", df["East"] == 1, "Central/Western Region", []),
        ("ICStrength", "Strong IC (>= Med)", df["IC_Index"] >= ic_med, "Weak IC (< Med)", []),
    ]

    het_rows = []
    dim_pvals = []
    for dim, lbl1, mask1, lbl2, excl in splits:
        r1 = run_dml_plr(df[mask1], y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM", n_folds=5, n_rep=3, seed=42, exclude_controls=excl)
        r2 = run_dml_plr(df[~mask1], y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM", n_folds=5, n_rep=3, seed=42, exclude_controls=excl)
        gd = firm_clustered_group_diff_test(df, mask1, y_col="Y_any_t1", d_col="D_log_total", seed=42, n_boot=1000)
        r1["dimension"], r1["subgroup"] = dim, lbl1
        r2["dimension"], r2["subgroup"] = dim, lbl2
        for rr in (r1, r2):
            rr["pair_diff"] = round(r1["coef"] - r2["coef"], 5)
            rr["pair_inter_diff"] = gd["inter_diff"]
            rr["pair_inter_se"] = gd["inter_se"]
            rr["pair_p_diff"] = gd["inter_p"]
            rr["pair_stars_diff"] = gd["inter_stars"]
            rr["pair_boot1000_p"] = gd["boot1000_p"]
            rr["pair_boot1000_ci_low"] = gd["boot1000_ci_low"]
            rr["pair_boot1000_ci_high"] = gd["boot1000_ci_high"]
        dim_pvals.append(gd["inter_p"])
        het_rows.extend([r1, r2])
        print(
            f"  [{dim:<10s}] {lbl1:<26s}: {r1['coef']:+.4f}{r1['stars']:<3s} (N={r1['n_obs']}, G={r1['n_firms']}) | "
            f"{lbl2:<26s}: {r2['coef']:+.4f}{r2['stars']:<3s} (N={r2['n_obs']}, G={r2['n_firms']}) | "
            f"inter_p={gd['inter_p']:.4f} | boot1000_p={gd['boot1000_p']:.4f}"
        )
    dim_qvals = bh_fdr(dim_pvals)
    for idx_d, qv in enumerate(dim_qvals):
        het_rows[2 * idx_d]["pair_fdr_q"] = qv
        het_rows[2 * idx_d + 1]["pair_fdr_q"] = qv

    print("\n--- Part B.2: CATE (Cross-Fitted R-Learner) & BLP Heterogeneity Test ---")
    blp_rows, cate_summary = estimate_cate_and_blp(df, y_col="Y_any_t1", d_col="D_log_total", seed=42)
    print("  CATE summary:", json.dumps(cate_summary, ensure_ascii=False))
    for br in blp_rows:
        print(f"  [BLP] {br['term']:<18s}: coef={br['coef']:+.5f}{br['stars']:<3s} (SE={br['se']:.5f}, p={br['p_val']:.4f}, q={br['fdr_q']})")

    out_obj = {
        "mechanism1_info": mech1_rows,
        "mechanism2_ic": mech2_rows,
        "predetermined_ic_moderation": ic_mod,
        "mechanism3_joint_mda_hype": mech3_joint,
        "mechanism3_adopter_subgroups": mech3_subgroups,
        "bivariate_probit": biprobit_rows,
        "heterogeneity_subgroups": het_rows,
        "cate_blp": blp_rows,
        "cate_summary": cate_summary,
        "script04_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(TAB_DIR / "mechanism_heterogeneity_results.json", "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    pd.DataFrame(mech1_rows + mech2_rows).to_csv(TAB_DIR / "Table3_mechanisms_twostep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mech3_joint).to_csv(TAB_DIR / "Table3b_mechanism3_mda_vs_hype.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(biprobit_rows).to_csv(TAB_DIR / "Table4c_bivariate_probit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(het_rows).to_csv(TAB_DIR / "Table4_heterogeneity_subgroups.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(blp_rows).to_csv(TAB_DIR / "Table4b_cate_blp.csv", index=False, encoding="utf-8-sig")
    print(f"\n================ STEP 4 COMPLETE ({out_obj['script04_elapsed_sec']}s) ================")


if __name__ == "__main__":
    main()
