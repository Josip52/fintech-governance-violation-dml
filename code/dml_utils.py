# -*- coding: utf-8 -*-
"""
dml_utils.py
------------
Shared feature construction, ML learner factories, and DoubleML / TWFE estimation helpers
used across scripts 03, 04, and 05 for strict consistency and zero-leakage panel cross-fitting.
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
import doubleml as dml
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BASE_CONTROLS = [
    "Size", "Lev", "ROA", "ROE", "Cash", "CFO", "Growth",
    "RecRatio", "InvRatio", "FixedRatio", "Loss", "ListAge",
    "Top1", "Balance", "Dual", "Big4_TV", "SOE", "IndDirCount", "ATO", "Mfee",
]
SVD_COLS = [f"text_svd_{i:02d}" for i in range(20)]


def get_learners(seed=42):
    """Return dictionary of regularized pure-CPU learners for DoubleML first stages."""
    return {
        "LightGBM": LGBMRegressor(
            n_estimators=200,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=seed,
            verbosity=-1,
            n_jobs=4,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=20,
            max_features="sqrt",
            random_state=seed,
            n_jobs=4,
        ),
        "Lasso": make_pipeline(
            StandardScaler(),
            LassoCV(cv=5, max_iter=5000, random_state=seed, n_jobs=4),
        ),
    }


def sig_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def build_design_frame(
    df,
    y_col,
    d_cols,
    z_cols=None,
    exclude_controls=None,
    include_nonlinear=True,
    include_svd=True,
    include_province_fe=True,
    include_city_fe=False,
    include_firm_fe=False,
    extra_x_cols=None,
):
    """
    Prepare a clean modeling DataFrame with:
      - Outcome y_col, treatment d_cols (str or list), optional instrument z_cols
      - Linear controls + quadratic/interaction terms + TF-IDF SVD-20 + Industry/Year/Province/City/Firm FE
      - Numeric firm_id and city_id cluster columns
    Rows with missing y, d, z, or core financials (Size, Lev, ROA) are strictly dropped.
    Minor governance/ratio missingness is handled with median fill + missingness indicator flag.
    """
    if isinstance(d_cols, str):
        d_list = [d_cols]
    else:
        d_list = list(d_cols)
    z_list = [] if z_cols is None else ([z_cols] if isinstance(z_cols, str) else list(z_cols))
    excl = set(exclude_controls or []) | set(d_list) | set(z_list) | {y_col}

    req = [y_col] + d_list + z_list + ["Size", "Lev", "ROA", "stock_code", "year"]
    sub = df.dropna(subset=[c for c in req if c in df.columns]).copy()

    # Firm & City numeric cluster ids
    sub["firm_id"] = pd.Categorical(sub["stock_code"]).codes.astype(int)
    if "CITY" in sub.columns:
        sub["city_id"] = pd.Categorical(sub["CITY"].fillna(sub.get("PROVINCE", "未知")).astype(str)).codes.astype(int)
    else:
        sub["city_id"] = sub["firm_id"]

    x_cols = []
    # 1. Base controls
    base_use = [c for c in BASE_CONTROLS if c in sub.columns and c not in excl]
    for c in base_use:
        if sub[c].isna().any():
            miss_col = f"{c}_miss"
            sub[miss_col] = sub[c].isna().astype(float)
            med = sub[c].median()
            sub[c] = sub[c].fillna(0.0 if pd.isna(med) else med)
            if sub[miss_col].std() > 0:
                x_cols.append(miss_col)
        sub[c] = sub[c].astype(float)
        x_cols.append(c)

    # Extra controls if specified
    if extra_x_cols:
        for c in extra_x_cols:
            if c in sub.columns and c not in excl and c not in x_cols:
                med = sub[c].median()
                sub[c] = sub[c].fillna(0.0 if pd.isna(med) else med).astype(float)
                x_cols.append(c)

    # 2. Nonlinear quadratic & interaction terms (following Zhang & Li 2023; Wang et al. 2022)
    if include_nonlinear:
        quad_vars = [v for v in ["Size", "Lev", "ROA", "Cash", "Growth", "Top1", "ListAge"] if v in base_use]
        for v in quad_vars:
            qname = f"{v}_sq"
            sub[qname] = (sub[v] - sub[v].mean()) ** 2
            x_cols.append(qname)
        inter_pairs = [("Size", "Lev"), ("Size", "ROA"), ("Lev", "ROA"), ("Size", "SOE")]
        for v1, v2 in inter_pairs:
            if v1 in base_use and v2 in base_use:
                iname = f"{v1}_x_{v2}"
                sub[iname] = (sub[v1] - sub[v1].mean()) * (sub[v2] - sub[v2].mean())
                x_cols.append(iname)

    # 3. High-dimensional TF-IDF + SVD latent narrative controls
    if include_svd:
        for c in SVD_COLS:
            if c in sub.columns and c not in excl:
                sub[c] = sub[c].fillna(0.0).astype(float)
                x_cols.append(c)

    # 4. Fixed-effect dummies (Industry, Year, optional Province / City / Firm)
    fe_frames = []
    ind_dum = pd.get_dummies(sub["csrc_ind1"].fillna("未知"), prefix="ind", drop_first=True, dtype=float)
    yr_dum = pd.get_dummies(sub["year"].astype(int), prefix="yr", drop_first=True, dtype=float)
    fe_frames.extend([ind_dum, yr_dum])
    if include_firm_fe:
        firm_dum = pd.get_dummies(sub["firm_id"].astype(int), prefix="firm", drop_first=True, dtype=float)
        fe_frames.append(firm_dum)
    elif include_city_fe and "CITY" in sub.columns:
        city_dum = pd.get_dummies(sub["CITY"].fillna("未知").astype(str), prefix="city", drop_first=True, dtype=float)
        fe_frames.append(city_dum)
    elif include_province_fe and "PROVINCE" in sub.columns:
        prov_dum = pd.get_dummies(sub["PROVINCE"].fillna("未知"), prefix="prov", drop_first=True, dtype=float)
        fe_frames.append(prov_dum)

    fe_df = pd.concat(fe_frames, axis=1)
    # Drop zero-variance dummy columns
    fe_cols = [c for c in fe_df.columns if fe_df[c].std() > 1e-8]
    fe_df = fe_df[fe_cols]

    keep_meta = [c for c in ["stock_code", "year", "firm_id", "city_id", "csrc_ind1", "PROVINCE", "CITY"] if c in sub.columns]
    out = pd.concat([sub[keep_meta + [y_col] + d_list + z_list + x_cols], fe_df], axis=1)
    # Remove any duplicate columns safely
    out = out.loc[:, ~out.columns.duplicated()].reset_index(drop=True)
    all_x = [c for c in x_cols + fe_cols if c in out.columns and out[c].std() > 1e-10]
    return out, all_x


def run_dml_plr(
    df,
    y_col,
    d_cols,
    learner_name="LightGBM",
    n_folds=5,
    n_rep=3,
    seed=42,
    exclude_controls=None,
    include_nonlinear=True,
    include_svd=True,
    include_province_fe=True,
    include_city_fe=False,
    include_firm_fe=False,
    cluster_col="firm_id",
    extra_x_cols=None,
    return_object=False,
):
    """Estimate clustered DoubleMLPLR using DoubleMLClusterData (Chiang et al., 2022)."""
    learners = get_learners(seed=seed)
    ml_base = learners[learner_name]
    d_list = [d_cols] if isinstance(d_cols, str) else list(d_cols)

    design, x_cols = build_design_frame(
        df,
        y_col=y_col,
        d_cols=d_list,
        exclude_controls=exclude_controls,
        include_nonlinear=include_nonlinear,
        include_svd=include_svd,
        include_province_fe=include_province_fe,
        include_city_fe=include_city_fe,
        include_firm_fe=include_firm_fe,
        extra_x_cols=extra_x_cols,
    )

    obj_data = dml.DoubleMLClusterData(
        design,
        y_col=y_col,
        d_cols=d_list,
        x_cols=x_cols,
        cluster_cols=[cluster_col],
    )
    np.random.seed(seed)
    model = dml.DoubleMLPLR(
        obj_data,
        ml_l=clone(ml_base),
        ml_m=clone(ml_base),
        n_folds=n_folds,
        n_rep=n_rep,
        score="partialling out",
    )
    model.fit(store_predictions=True)

    # First-stage out-of-sample R^2 (averaged across repetitions)
    y_true = design[y_col].to_numpy(dtype=float)
    l_pred = model.predictions["ml_l"][:, :, 0].mean(axis=1)
    r2_l = float(1.0 - np.sum((y_true - l_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    d0_true = design[d_list[0]].to_numpy(dtype=float)
    m_pred = model.predictions["ml_m"][:, :, 0].mean(axis=1)
    r2_m = float(1.0 - np.sum((d0_true - m_pred) ** 2) / np.sum((d0_true - d0_true.mean()) ** 2))

    ci = model.confint(level=0.95)
    results = []
    for idx, dname in enumerate(d_list):
        coef = float(model.coef[idx])
        se = float(model.se[idx])
        tval = float(model.t_stat[idx])
        pval = float(model.pval[idx])
        results.append({
            "treatment": dname,
            "outcome": y_col,
            "learner": learner_name,
            "coef": coef,
            "se": se,
            "t_stat": tval,
            "p_val": pval,
            "stars": sig_stars(pval),
            "ci_low": float(ci.iloc[idx, 0]),
            "ci_high": float(ci.iloc[idx, 1]),
            "n_obs": int(len(design)),
            "n_firms": int(design["firm_id"].nunique()),
            "n_clusters": int(design[cluster_col].nunique()),
            "cluster_col": cluster_col,
            "n_controls": int(len(x_cols)),
            "n_folds": int(n_folds),
            "n_rep": int(n_rep),
            "r2_ml_l": round(r2_l, 4),
            "r2_ml_m": round(r2_m, 4),
        })
    res = results[0] if len(d_list) == 1 else results
    if return_object:
        return res, model, design, x_cols
    return res


def run_dml_pliv(
    df,
    y_col,
    d_col,
    z_col,
    learner_name="LightGBM",
    n_folds=5,
    n_rep=3,
    seed=42,
    exclude_controls=None,
    include_nonlinear=True,
    include_svd=True,
    include_province_fe=True,
    include_city_fe=False,
    cluster_col="firm_id",
):
    """Estimate clustered DoubleMLPLIV with First-Stage F and Anderson-Rubin weak-IV robust 95% CI."""
    learners = get_learners(seed=seed)
    ml_base = learners[learner_name]
    design, x_cols = build_design_frame(
        df,
        y_col=y_col,
        d_cols=[d_col],
        z_cols=[z_col],
        exclude_controls=exclude_controls,
        include_nonlinear=include_nonlinear,
        include_svd=include_svd,
        include_province_fe=include_province_fe,
        include_city_fe=include_city_fe,
    )
    obj_data = dml.DoubleMLClusterData(
        design,
        y_col=y_col,
        d_cols=[d_col],
        x_cols=x_cols,
        z_cols=[z_col],
        cluster_cols=[cluster_col],
    )
    np.random.seed(seed)
    model = dml.DoubleMLPLIV(
        obj_data,
        ml_l=clone(ml_base),
        ml_m=clone(ml_base),
        ml_r=clone(ml_base),
        n_folds=n_folds,
        n_rep=n_rep,
        score="partialling out",
    )
    model.fit(store_predictions=True)

    # First-stage partial F-statistic on orthogonalized residuals (D_tilde ~ Z_tilde)
    y_tilde = design[y_col].to_numpy(dtype=float) - model.predictions["ml_l"][:, :, 0].mean(axis=1)
    d_tilde = design[d_col].to_numpy(dtype=float) - model.predictions["ml_r"][:, :, 0].mean(axis=1)
    z_tilde = design[z_col].to_numpy(dtype=float) - model.predictions["ml_m"][:, :, 0].mean(axis=1)
    groups = design[cluster_col].to_numpy()
    fs_ols = sm.OLS(d_tilde, sm.add_constant(z_tilde)).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    first_stage_f = float(fs_ols.tvalues[1] ** 2)
    first_stage_coef = float(fs_ols.params[1])
    first_stage_se = float(fs_ols.bse[1])
    first_stage_p = float(fs_ols.pvalues[1])

    # Cluster-robust Anderson-Rubin (AR) test at H0: theta=0 and AR 95% confidence interval by grid inversion
    rf_ols = sm.OLS(y_tilde, sm.add_constant(z_tilde)).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    ar_p0 = float(rf_ols.pvalues[1])
    # Exact analytical cluster-robust AR 95% CI: solve (sum_g z_g*(y_g - b*d_g))^2 / Var_cluster(z*(y - b*d)) <= 1.96^2
    uniq_g = np.unique(groups)
    G = len(uniq_g)
    zy_g = np.array([np.sum(z_tilde[groups == g] * y_tilde[groups == g]) for g in uniq_g])
    zd_g = np.array([np.sum(z_tilde[groups == g] * d_tilde[groups == g]) for g in uniq_g])
    S_zy = float(np.sum(zy_g))
    S_zd = float(np.sum(zd_g))
    c_val = (1.959964 ** 2) * (G / max(G - 1, 1))
    # Quadratic A*b^2 + B*b + C <= 0
    V_dd = float(np.sum(zd_g ** 2))
    V_yy = float(np.sum(zy_g ** 2))
    V_yd = float(np.sum(zy_g * zd_g))
    A = S_zd ** 2 - c_val * V_dd
    B = -2.0 * (S_zy * S_zd - c_val * V_yd)
    C = S_zy ** 2 - c_val * V_yy
    disc = B * B - 4.0 * A * C
    if A > 0 and disc >= 0:
        r1 = (-B - np.sqrt(disc)) / (2.0 * A)
        r2 = (-B + np.sqrt(disc)) / (2.0 * A)
        ar_ci_low, ar_ci_high = float(min(r1, r2)), float(max(r1, r2))
    else:
        ar_ci_low, ar_ci_high = np.nan, np.nan

    ci = model.confint(level=0.95)
    coef = float(model.coef[0])
    se = float(model.se[0])
    tval = float(model.t_stat[0])
    pval = float(model.pval[0])
    return {
        "treatment": d_col,
        "instrument": z_col,
        "outcome": y_col,
        "learner": learner_name,
        "include_svd": bool(include_svd),
        "coef": coef,
        "se": se,
        "t_stat": tval,
        "p_val": pval,
        "stars": sig_stars(pval),
        "ci_low": float(ci.iloc[0, 0]),
        "ci_high": float(ci.iloc[0, 1]),
        "first_stage_coef": round(first_stage_coef, 4),
        "first_stage_se": round(first_stage_se, 4),
        "first_stage_F": round(first_stage_f, 2),
        "first_stage_p": round(first_stage_p, 6),
        "ar_p0": round(ar_p0, 4),
        "ar_ci_low": round(ar_ci_low, 4) if np.isfinite(ar_ci_low) else None,
        "ar_ci_high": round(ar_ci_high, 4) if np.isfinite(ar_ci_high) else None,
        "n_obs": int(len(design)),
        "n_firms": int(design["firm_id"].nunique()),
        "n_clusters": int(G),
        "cluster_col": cluster_col,
        "n_controls": int(len(x_cols)),
    }


def run_twfe_ols(df, y_col, d_col, exclude_controls=None, include_svd=False):
    """Estimate traditional Firm + Year Two-Way Fixed Effects OLS (PanelOLS, firm-clustered SE)."""
    excl = set(exclude_controls or []) | {y_col, d_col, "SOE", "Dual", "Big4", "IndDirCount"}  # drop time-invariant vars for Firm FE
    req = [y_col, d_col, "Size", "Lev", "ROA", "stock_code", "year"]
    sub = df.dropna(subset=[c for c in req if c in df.columns]).copy()

    # Keep time-varying controls
    tv_controls = [c for c in BASE_CONTROLS if c in sub.columns and c not in excl]
    if include_svd:
        tv_controls += [c for c in SVD_COLS if c in sub.columns]
    for c in tv_controls:
        med = sub[c].median()
        sub[c] = sub[c].fillna(0.0 if pd.isna(med) else med).astype(float)

    firm_counts = sub.groupby("stock_code").size()
    singletons = int((firm_counts == 1).sum())
    sub = sub.set_index(["stock_code", "year"])
    exog = sm.add_constant(sub[[d_col] + tv_controls])
    mod = PanelOLS(sub[y_col].astype(float), exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    coef = float(res.params[d_col])
    se = float(res.std_errors[d_col])
    tval = float(res.tstats[d_col])
    pval = float(res.pvalues[d_col])
    return {
        "model": "TWFE_OLS" + ("_SVD" if include_svd else ""),
        "treatment": d_col,
        "outcome": y_col,
        "coef": coef,
        "se": se,
        "t_stat": tval,
        "p_val": pval,
        "stars": sig_stars(pval),
        "ci_low": coef - 1.96 * se,
        "ci_high": coef + 1.96 * se,
        "n_obs": int(res.nobs),
        "n_firms": int(sub.index.get_level_values(0).nunique()),
        "singletons": singletons,
        "r2_within": round(float(res.rsquared_within), 4),
    }


def run_pooled_ols_fe(df, y_col, d_col, exclude_controls=None, include_svd=False, include_province_fe=True):
    """Estimate Industry + Year + Province FE Pooled OLS with firm-clustered SE (aligned with DML FE)."""
    design, x_cols = build_design_frame(
        df, y_col=y_col, d_cols=[d_col], exclude_controls=exclude_controls,
        include_nonlinear=False, include_svd=include_svd, include_province_fe=include_province_fe
    )
    X = sm.add_constant(design[[d_col] + x_cols])
    res = sm.OLS(design[y_col].astype(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": design["firm_id"].to_numpy()}
    )
    coef = float(res.params[d_col])
    se = float(res.bse[d_col])
    tval = float(res.tvalues[d_col])
    pval = float(res.pvalues[d_col])
    return {
        "model": "IndYrProv_OLS" + ("_SVD" if include_svd else ""),
        "treatment": d_col,
        "outcome": y_col,
        "coef": coef,
        "se": se,
        "t_stat": tval,
        "p_val": pval,
        "stars": sig_stars(pval),
        "ci_low": coef - 1.96 * se,
        "ci_high": coef + 1.96 * se,
        "n_obs": int(res.nobs),
        "n_firms": int(design["firm_id"].nunique()),
        "r2_adj": round(float(res.rsquared_adj), 4),
    }


def run_logit_fe(df, y_col, d_col, exclude_controls=None, include_province_fe=True):
    """Estimate Industry + Year + Province FE Logit with firm-clustered SE, returning both log-odds & AME."""
    design, x_cols = build_design_frame(
        df, y_col=y_col, d_cols=[d_col], exclude_controls=exclude_controls,
        include_nonlinear=False, include_svd=False, include_province_fe=include_province_fe
    )
    # Drop industry/year/province dummies that cause quasi-complete separation (all 0 or all 1 outcome)
    keep_x = []
    y_arr = design[y_col].astype(float)
    for c in x_cols:
        if c.startswith(("ind_", "yr_", "prov_")):
            ones = y_arr[design[c] == 1]
            if len(ones) < 5 or ones.mean() in (0.0, 1.0):
                continue
        keep_x.append(c)

    X = sm.add_constant(design[[d_col] + keep_x])
    try:
        mod = sm.Logit(y_arr, X)
        res = mod.fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": design["firm_id"].to_numpy()})
        mfx = res.get_margeff(at="overall")
        idx = list(X.columns).index(d_col) - 1  # margeff excludes const
        ame = float(mfx.margeff[idx])
        ame_se = float(mfx.margeff_se[idx])
        ame_z = float(mfx.tvalues[idx])
        ame_p = float(mfx.pvalues[idx])
        return {
            "model": "IndYrProv_Logit_AME",
            "treatment": d_col,
            "outcome": y_col,
            "coef": ame,
            "se": ame_se,
            "t_stat": ame_z,
            "p_val": ame_p,
            "stars": sig_stars(ame_p),
            "ci_low": ame - 1.96 * ame_se,
            "ci_high": ame + 1.96 * ame_se,
            "logit_beta": round(float(res.params[d_col]), 4),
            "pseudo_r2": round(float(res.prsquared), 4),
            "n_obs": int(res.nobs),
            "n_firms": int(design["firm_id"].nunique()),
        }
    except Exception as e:
        return {
            "model": "IndYear_Logit_AME",
            "treatment": d_col,
            "outcome": y_col,
            "coef": np.nan, "se": np.nan, "t_stat": np.nan, "p_val": np.nan,
            "stars": "", "ci_low": np.nan, "ci_high": np.nan,
            "error": str(e), "n_obs": int(len(design)), "n_firms": int(design["firm_id"].nunique()),
        }
