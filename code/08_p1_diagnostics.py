# -*- coding: utf-8 -*-
"""
08_p1_diagnostics.py
--------------------
Supplemental P1 econometric diagnostics requested in peer-review synthesis:
  1. Exclude static governance controls (Dual, IndDirCount, SOE)
  2. Mundlak CRE panel DML (adding firm-level means of 15 time-varying controls)
  3. Lagged (t-1) annual-report text SVD-20 controls (strict consecutive year)
  4. Pure time-varying IC_Index_TV (excluding static IndDirCount)
  5. Time placebo D_{i,t+2} -> Y_{i,t+1} controlling for current D_{i,t}
  6. Exact auxiliary checks:
     - Unmatched 42 listed firm-years vs matched 4,301 violation rate (if Y_any_t1 present)
     - Joint MD&A vs HypeGap 1-SD effects & firm-clustered Wald test H0: beta_mda == beta_hype
     - D -> SA controlling for FirmAge (checking deterministic age/size construction)
All 95% CIs are computed uniformly as coef +/- 1.959963984540054 * se.
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = BASE_DIR / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from dml_utils import SVD_COLS, run_dml_plr, sig_stars

PROC_DIR = BASE_DIR / "data" / "processed"
TAB_DIR = BASE_DIR / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = TAB_DIR / "p1_supplemental_diagnostics.json"
Z_CRIT = 1.959963984540054


def fmt_res(res, extra=None):
    c = float(res["coef"])
    s = float(res["se"])
    p = float(res["p_val"])
    out = {
        "coef": round(c, 5),
        "se": round(s, 5),
        "t_stat": round(float(res["t_stat"]), 3),
        "p_val": round(p, 4),
        "stars": sig_stars(p),
        "ci_low": round(c - Z_CRIT * s, 5),
        "ci_high": round(c + Z_CRIT * s, 5),
        "n_obs": int(res["n_obs"]),
        "n_firms": int(res["n_firms"]),
        "n_controls": int(res["n_controls"]),
        "r2_ml_l": res.get("r2_ml_l"),
        "r2_ml_m": res.get("r2_ml_m"),
    }
    if extra:
        out.update(extra)
    return out


def zscore(s):
    return (s - s.mean()) / (s.std() + 1e-12)


def main():
    t0 = time.time()
    print("[P1] Loading firm_year_panel.parquet ...", flush=True)
    df = pd.read_parquet(PROC_DIR / "firm_year_panel.parquet").sort_values(["stock_code", "year"]).reset_index(drop=True)
    print(f"[P1] Panel shape={df.shape}, firms={df['stock_code'].nunique()}", flush=True)

    out = {"script": "08_p1_diagnostics.py", "seed": 42}

    # 1. Exclude static governance controls (Dual, IndDirCount, SOE)
    print("[P1-1/6] Running DML excluding static governance controls (Dual, IndDirCount, SOE) ...", flush=True)
    r_nostat = run_dml_plr(
        df, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM",
        exclude_controls=["Dual", "IndDirCount", "SOE"], n_folds=5, n_rep=3, seed=42
    )
    out["exclude_static_gov"] = fmt_res(r_nostat)
    print("  ->", out["exclude_static_gov"], flush=True)

    # 2. Mundlak CRE Panel DML
    print("[P1-2/6] Running Mundlak CRE Panel DML (15 time-varying control firm means) ...", flush=True)
    tv_cols = [
        "Size", "Lev", "ROA", "ROE", "Cash", "CFO", "Growth",
        "RecRatio", "InvRatio", "FixedRatio", "Top1", "Balance", "Big4_TV", "ATO", "Mfee"
    ]
    df_m = df.copy()
    m_cols = []
    for c in tv_cols:
        if c in df_m.columns:
            mc = f"{c}_fmean"
            df_m[mc] = df_m.groupby("stock_code")[c].transform("mean")
            m_cols.append(mc)
    r_cre = run_dml_plr(
        df_m, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM",
        extra_x_cols=m_cols, n_folds=5, n_rep=3, seed=42
    )
    out["mundlak_cre_dml"] = fmt_res(r_cre, {"n_firm_means": len(m_cols), "firm_mean_cols": m_cols})
    print("  ->", out["mundlak_cre_dml"], flush=True)

    # 3. Lagged (t-1) annual-report text SVD-20 controls (strict consecutive year)
    print("[P1-3/6] Running DML with lagged (t-1) text SVD-20 controls ...", flush=True)
    df_lag = df.sort_values(["stock_code", "year"]).copy()
    df_lag["yr_diff"] = df_lag.groupby("stock_code")["year"].diff()
    svd_lag_cols = []
    for c in SVD_COLS:
        lc = f"{c}_lag1"
        shifted = df_lag.groupby("stock_code")[c].shift(1)
        df_lag[lc] = np.where(df_lag["yr_diff"] == 1, shifted, np.nan)
        svd_lag_cols.append(lc)
    df_lag_valid = df_lag.dropna(subset=svd_lag_cols).copy()
    r_svd_lag = run_dml_plr(
        df_lag_valid, y_col="Y_any_t1", d_cols="D_log_total", learner_name="LightGBM",
        include_svd=False, extra_x_cols=svd_lag_cols, n_folds=5, n_rep=3, seed=42
    )
    out["lagged_svd_t_minus_1"] = fmt_res(r_svd_lag)
    print("  ->", out["lagged_svd_t_minus_1"], flush=True)

    # 4. Pure time-varying IC_Index_TV (excluding static IndDirCount)
    print("[P1-4/6] Running two-step D -> IC_Index_TV (excluding static IndDirCount) ...", flush=True)
    ic_parts = ["IC_Clean", "Big4_TV", "IC_Gov_Per10k", "Mfee"]
    missing_ic = [c for c in ic_parts if c not in df_m.columns]
    if missing_ic:
        out["ic_index_tv"] = {"error": f"missing columns: {missing_ic}"}
    else:
        df_m["IC_Index_TV"] = (
            zscore(df_m["IC_Clean"]) + zscore(df_m["Big4_TV"]) + zscore(df_m["IC_Gov_Per10k"]) - zscore(df_m["Mfee"])
        ) / 4.0
        r_ictv = run_dml_plr(
            df_m, y_col="IC_Index_TV", d_cols="D_log_total", learner_name="LightGBM",
            exclude_controls=["Big4_TV", "Mfee", "IC_Clean", "IndDirCount"], n_folds=5, n_rep=3, seed=42
        )
        sd_d = float(df_m["D_log_total"].std())
        sd_m = float(df_m["IC_Index_TV"].std())
        eff_1sd = float(r_ictv["coef"] * sd_d / sd_m) if sd_m > 1e-12 else 0.0
        out["ic_index_tv"] = fmt_res(r_ictv, {"sd_m": round(sd_m, 4), "effect_1sd_D_in_sd_M": round(eff_1sd, 4)})
    print("  ->", out["ic_index_tv"], flush=True)

    # 5. Time placebo controlling for current D_log_total
    print("[P1-5/6] Running placebo D_{i,t+2} -> Y_{i,t+1} controlling for D_{i,t} ...", flush=True)
    r_pl_ctrl = run_dml_plr(
        df, y_col="Y_any_t1", d_cols="D_lead2_placebo", learner_name="LightGBM",
        extra_x_cols=["D_log_total"], n_folds=5, n_rep=3, seed=42
    )
    out["placebo_ctrl_D_t"] = fmt_res(r_pl_ctrl)
    print("  ->", out["placebo_ctrl_D_t"], flush=True)

    # 6a. D -> SA controlling for FirmAge
    print("[P1-6a/6] Running D -> SA controlling for FirmAge ...", flush=True)
    if "FirmAge" in df.columns:
        r_sa_age = run_dml_plr(
            df, y_col="SA", d_cols="D_log_total", learner_name="LightGBM",
            exclude_controls=["SA"], extra_x_cols=["FirmAge"], n_folds=5, n_rep=3, seed=42
        )
        sd_d = float(df["D_log_total"].std())
        sd_sa = float(df["SA"].std())
        out["sa_ctrl_firmage"] = fmt_res(r_sa_age, {"sd_m": round(sd_sa, 4), "effect_1sd_D_in_sd_M": round(float(r_sa_age["coef"] * sd_d / sd_sa), 4)})
    else:
        out["sa_ctrl_firmage"] = {"error": "FirmAge column not found in firm_year_panel.parquet"}
    print("  ->", out["sa_ctrl_firmage"], flush=True)

    # 6b. Joint MD&A vs HypeGap: 1-SD effects and firm-clustered Wald test H0: beta_mda == beta_hype
    print("[P1-6b/6] Running Joint MD&A vs HypeGap Wald equality test ...", flush=True)
    df_mda = df.dropna(subset=["D_mda_log", "D_hype_gap"]).copy()
    sd_mda = float(df_mda["D_mda_log"].std())
    sd_hype = float(df_mda["D_hype_gap"].std())
    wald_out = {"sd_mda": round(sd_mda, 4), "sd_hype": round(sd_hype, 4), "outcomes": {}}
    for yc in ["Y_any_t1", "Y_sanction_t1", "Y_disclosure_t1", "Y_operation_t1"]:
        res_pair, mdl, design, _ = run_dml_plr(
            df_mda, y_col=yc, d_cols=["D_mda_log", "D_hype_gap"], learner_name="LightGBM",
            n_folds=5, n_rep=3, seed=42, return_object=True
        )
        y_tilde = design[yc].to_numpy(float) - mdl.predictions["ml_l"][:, :, 0].mean(axis=1)
        d_mda_t = design["D_mda_log"].to_numpy(float) - mdl.predictions["ml_m"][:, :, 0].mean(axis=1)
        d_hyp_t = design["D_hype_gap"].to_numpy(float) - mdl.predictions["ml_m"][:, :, 1].mean(axis=1)
        X = pd.DataFrame({"D_mda": d_mda_t, "D_hype": d_hyp_t})
        fit = sm.OLS(y_tilde, X).fit(cov_type="cluster", cov_kwds={"groups": design["firm_id"].to_numpy()})
        b0, b1 = float(fit.params["D_mda"]), float(fit.params["D_hype"])
        cov = fit.cov_params().to_numpy()
        diff = b0 - b1
        se_diff = float(np.sqrt(max(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1], 1e-12)))
        z_diff = diff / se_diff
        p_diff = float(2.0 * (1.0 - norm.cdf(abs(z_diff))))
        wald_out["outcomes"][yc] = {
            "dml_beta_mda": round(float(res_pair[0]["coef"]), 5),
            "dml_se_mda": round(float(res_pair[0]["se"]), 5),
            "dml_beta_hype": round(float(res_pair[1]["coef"]), 5),
            "dml_se_hype": round(float(res_pair[1]["se"]), 5),
            "eff_1sd_mda_pp": round(float(res_pair[0]["coef"]) * sd_mda * 100, 2),
            "eff_1sd_hype_pp": round(float(res_pair[1]["coef"]) * sd_hype * 100, 2),
            "orth_ols_beta_mda": round(b0, 5),
            "orth_ols_beta_hype": round(b1, 5),
            "diff_mda_minus_hype": round(diff, 5),
            "se_diff": round(se_diff, 5),
            "z_diff": round(z_diff, 3),
            "p_diff": round(p_diff, 4),
            "ci_low_diff": round(diff - Z_CRIT * se_diff, 5),
            "ci_high_diff": round(diff + Z_CRIT * se_diff, 5),
            "n_obs": int(len(design)),
        }
        print(f"  [{yc}] mda_1sd={wald_out['outcomes'][yc]['eff_1sd_mda_pp']:+.2f}pp | hype_1sd={wald_out['outcomes'][yc]['eff_1sd_hype_pp']:+.2f}pp | diff={diff:+.4f} (SE={se_diff:.4f}, p={p_diff:.4f})", flush=True)
    out["mda_vs_hype_wald"] = wald_out

    # 6c. Unmatched 42 listed firm-years vs matched 4,301 check
    print("[P1-6c/6] Checking panel_clean.parquet for 42 unmatched listed obs ...", flush=True)
    pc_path = PROC_DIR / "panel_clean.parquet"
    if pc_path.exists():
        pc = pd.read_parquet(pc_path)
        out["unmatched_check"] = {
            "panel_clean_shape": [int(pc.shape[0]), int(pc.shape[1])],
            "has_Y_any_t1": bool("Y_any_t1" in pc.columns),
            "has_list_year": bool("list_year" in pc.columns),
            "columns_sample": list(pc.columns[:30]),
        }
        if "Y_any_t1" in pc.columns and "list_year" in pc.columns:
            elig = pc[pc["year"] >= pc["list_year"]].copy()
            mkeys = set(zip(df["stock_code"].astype(str), df["year"].astype(int)))
            elig["matched"] = [(str(a).zfill(6), int(b)) in mkeys for a, b in zip(elig["stock_code"], elig["year"])]
            grp = elig.groupby("matched")["Y_any_t1"].agg(["count", "mean"])
            out["unmatched_check"]["eligible_total"] = int(len(elig))
            out["unmatched_check"]["by_matched"] = {
                str(k): {"count": int(r["count"]), "Y_any_t1_mean": round(float(r["mean"]), 4)}
                for k, r in grp.iterrows()
            }
            print("  ->", out["unmatched_check"]["by_matched"], flush=True)
        else:
            print("  -> panel_clean lacks Y_any_t1 or list_year:", out["unmatched_check"], flush=True)
    else:
        out["unmatched_check"] = {"error": "panel_clean.parquet not found"}

    # 6d. Exact policy MDE & PLIV-vs-baseline Wald check
    rj = json.loads((TAB_DIR / "robustness_pliv_results.json").read_text(encoding="utf-8"))
    pol_mde = []
    for x in rj["policy_shock_results"]:
        if x.get("outcome") == "Y_any_t1" and x.get("stage") in (
            "ReducedForm_DML_DID_CityFE", "ReducedForm_TWFE_CityCluster",
            "ReducedForm_StackedDID_CityCluster", "Policy_PLIV_CityFE"
        ):
            if x.get("learner", "LightGBM") == "LightGBM" or "DML" not in str(x.get("stage")):
                se = float(x["se"])
                pol_mde.append({
                    "policy": x.get("policy_label"),
                    "stage": x.get("stage"),
                    "coef": round(float(x["coef"]), 4),
                    "se": round(se, 4),
                    "mde_80_pp": round(2.8016 * se * 100, 2),
                })
    z_base = (-0.032444 - 0.029508) / np.sqrt(0.064211 ** 2 + 0.008284 ** 2)
    z_zl = (-0.032444 - 0.0207) / np.sqrt(0.064211 ** 2 + 0.0077 ** 2)
    out["policy_mde_and_wald"] = {
        "rows": pol_mde,
        "any_pilot_pliv_vs_baseline": {"z": round(float(z_base), 3), "p": round(float(2 * (1 - norm.cdf(abs(z_base)))), 4)},
        "any_pilot_pliv_vs_zeroleak": {"z": round(float(z_zl), 3), "p": round(float(2 * (1 - norm.cdf(abs(z_zl)))), 4)},
        "implied_rf_at_00295_pp": {
            "AI_Pilot": round(0.2280 * 0.029508 * 100, 2),
            "Sandbox": round(0.2673 * 0.029508 * 100, 2),
            "Any_Pilot": round(0.3006 * 0.029508 * 100, 2),
        },
        "implied_rf_at_00207_pp": {
            "AI_Pilot": round(0.2280 * 0.0207 * 100, 2),
            "Sandbox": round(0.2673 * 0.0207 * 100, 2),
            "Any_Pilot": round(0.3006 * 0.0207 * 100, 2),
        },
    }

    # 6e. Disjoint TechAttr Wald difference test check
    t4 = pd.read_csv(TAB_DIR / "Table4_heterogeneity_subgroups.csv")
    ht = t4[(t4["dimension"] == "TechAttr") & (t4["subgroup"].str.contains("High-Tech"))].iloc[0]
    nht = t4[(t4["dimension"] == "TechAttr") & (t4["subgroup"].str.contains("Non-High-Tech"))].iloc[0]
    diff_ht = float(ht["coef"]) - float(nht["coef"])
    se_ht = float(np.sqrt(float(ht["se"]) ** 2 + float(nht["se"]) ** 2))
    z_ht = diff_ht / se_ht
    p_ht = float(2.0 * (1.0 - norm.cdf(abs(z_ht))))
    out["tech_disjoint_wald"] = {
        "coef_hightech": round(float(ht["coef"]), 5),
        "se_hightech": round(float(ht["se"]), 5),
        "coef_non_hightech": round(float(nht["coef"]), 5),
        "se_non_hightech": round(float(nht["se"]), 5),
        "diff_ht_minus_nht": round(diff_ht, 5),
        "se_diff": round(se_ht, 5),
        "z_diff": round(z_ht, 3),
        "p_diff": round(p_ht, 4),
    }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[P1] DONE in {out['elapsed_sec']}s -> saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
