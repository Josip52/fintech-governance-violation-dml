# -*- coding: utf-8 -*-
"""
02_build_fintech_text_index.py
------------------------------
Step 2 of Empirical Pipeline:
  1. Load extracted real CNINFO annual report texts (data/raw/ar_chunks/*.parquet)
  2. Construct Wu Fei et al. (2021, Management World, Fig. 1) 5-dimension FinTech/AI intensity:
       - D_log_total = ln(total_freq + 1)
       - D_per10k    = total_freq / (total_chars / 10000)
       - 5 sub-dimensions: D_AI, D_BD, D_CC, D_BC, D_ADT
       - Negation filter (excluding terms preceded within 4 chars by 未/无/没/不/非)
  3. Section-split comparison (MD&A only excluding Risk Factors vs Risk/Non-MD&A):
       - D_mda_log, D_mda_per10k (substantive operational deployment)
       - D_risk_log, D_non_mda_log, D_hype_gap (= D_log_total - D_mda_log)
  4. Extract text-based Internal Control & Audit Quality indicators (IC_Clean, IC_Defect_Text,
     Audit_NonStd_Text, IC_Gov_Per10k, IC_Index)
  5. Compute high-dimensional TF-IDF + TruncatedSVD (20 components) narrative control features
     (with treatment lexicon masked out to prevent treatment leakage into X)
  6. Construct instrumental variables (Leave-one-out Industry-Year Peer FinTech IV &
     DistHangzhou x Year Digital Trend IV) and save final panel -> data/processed/firm_year_panel.parquet
"""

import gc
import re
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
CHUNK_DIR = RAW_DIR / "ar_chunks"

# ---------------------------------------------------------------------------
# Exact 76-Term 5-Dimension Lexicon from Wu Fei et al. (2021, Management World, p. 134, Fig. 1)
# ---------------------------------------------------------------------------
WU_FEI_LEXICON = {
    "AI": [
        "人工智能", "商业智能", "图像理解", "投资决策辅助系统", "智能数据分析",
        "智能机器人", "机器学习", "深度学习", "语义搜索", "生物识别技术",
        "人脸识别", "语音识别", "身份验证", "自动驾驶", "自然语言处理",
    ],
    "BD": [
        "大数据", "数据挖掘", "文本挖掘", "数据可视化", "异构数据",
        "征信", "增强现实", "混合现实", "虚拟现实",
    ],
    "CC": [
        "云计算", "流计算", "图计算", "内存计算", "多方安全计算",
        "类脑计算", "绿色计算", "认知计算", "融合架构", "亿级并发",
        "EB级存储", "物联网", "信息物理系统",
    ],
    "BC": [
        "区块链", "数字货币", "分布式计算", "差分隐私技术", "智能金融合约",
    ],
    "ADT": [
        "移动互联网", "工业互联网", "移动互联", "互联网医疗", "电子商务",
        "移动支付", "第三方支付", "NFC支付", "智能能源", "B2B", "B2C", "C2B",
        "C2C", "O2O", "网联", "智能穿戴", "智慧农业", "智能交通", "智能医疗",
        "智能客服", "智能家居", "智能投顾", "智能文旅", "智能环保", "智能电网",
        "智能营销", "数字营销", "无人零售", "互联网金融", "数字金融", "Fintech",
        "金融科技", "量化金融", "开放银行",
    ],
}

ALL_TERMS = [t for terms in WU_FEI_LEXICON.values() for t in terms]
NEGATION_RE = re.compile(r"(未|无|没|不|非|暂无|尚未|并非|并未|没有|不再)")

# Internal control & compliance governance terms
IC_GOV_TERMS = [
    "内部控制", "内控体系", "风险管理", "合规管理", "内部审计", "审计委员会",
    "内控评价", "内控审计", "合规经营", "风险控制", "全面风险管理", "风控体系",
]
IC_GOV_RE = re.compile("|".join(re.escape(t) for t in IC_GOV_TERMS))

# Compile per-dimension regex (with ASCII boundary check for short Latin acronyms)
def build_dim_regex(terms):
    parts = []
    # Sort longer terms first to avoid partial shadowing (e.g. 移动互联网 before 移动互联)
    for t in sorted(terms, key=len, reverse=True):
        if re.fullmatch(r"[A-Za-z0-9]+", t):
            parts.append(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])")
        else:
            parts.append(re.escape(t))
    return re.compile("|".join(parts), flags=re.IGNORECASE)


DIM_REGEXES = {k: build_dim_regex(v) for k, v in WU_FEI_LEXICON.items()}
ALL_LEXICON_RE = build_dim_regex(ALL_TERMS)


def count_non_negated(text, pattern):
    if not text:
        return 0
    cnt = 0
    for m in pattern.finditer(text):
        start = max(0, m.start() - 4)
        prefix = text[start:m.start()]
        if NEGATION_RE.search(prefix):
            continue
        cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Annual Report Section Splitter (MD&A excluding Risk Factors vs Risk Factors)
# ---------------------------------------------------------------------------
MDA_START_RE = re.compile(
    r"(?:第[三四]节|第[三四]章)\s*(?:管理层讨论与分析|经营情况讨论与分析|董事会报告)"
)
MDA_END_RE = re.compile(
    r"(?:第[四五六]节|第[四五六]章)\s*(?:公司治理|重要事项|环境和社会责任|股份变动)"
)
RISK_START_RE = re.compile(
    r"(?:可能面对的风险|可能面临的风险|风险因素|重要风险提示|公司面临的风险|面临的风险及应对)"
)
RISK_END_RE = re.compile(
    r"(?:第[四五六]节|第[四五六]章|十[一二三四五]?、|（[四五六七八九十]）|\([四五六七八九十]\)\s*(?:接待调研|其他))"
)


def split_mda_and_risk(full_text):
    """
    Extract:
      - mda_clean: MD&A chapter with Risk Factors subsection removed
      - risk_text: Risk Factors subsection (and front-matter risk warning if present)
      - mda_found: 1 if MD&A chapter boundaries cleanly located, else 0
    """
    n = len(full_text)
    if n < 3000:
        return "", "", 0

    # Skip Table of Contents (usually within first 8% or 6,000 chars)
    toc_skip = min(int(n * 0.08), 8000)
    matches = list(MDA_START_RE.finditer(full_text))
    mda_start = -1
    for m in matches:
        if m.start() >= toc_skip:
            mda_start = m.start()
            break
    if mda_start == -1 and len(matches) >= 2:
        mda_start = matches[1].start()
    elif mda_start == -1 and len(matches) == 1:
        mda_start = matches[0].start()

    if mda_start == -1:
        # Fallback: try plain heading without section number after TOC
        m_fb = re.search(r"(?:管理层讨论与分析|经营情况讨论与分析|董事会报告)", full_text[toc_skip:])
        if m_fb:
            mda_start = toc_skip + m_fb.start()

    if mda_start == -1:
        return "", "", 0

    # Find end of MD&A chapter (must be at least 1,500 chars after start)
    search_end_from = mda_start + 1500
    m_end = MDA_END_RE.search(full_text, pos=search_end_from)
    if m_end and (m_end.start() - mda_start) <= 180000:
        mda_end = m_end.start()
    else:
        mda_end = min(n, mda_start + 55000)

    mda_raw = full_text[mda_start:mda_end]

    # Locate Risk Factors subsection inside MD&A
    risk_segments = []
    # Also check front-matter 重要提示 risk warning (first 8,000 chars)
    front_text = full_text[:min(n, 8000)]
    rm_front = RISK_START_RE.search(front_text)
    if rm_front:
        risk_segments.append(front_text[rm_front.start():min(len(front_text), rm_front.start() + 3000)])

    mda_clean = mda_raw
    rm = RISK_START_RE.search(mda_raw)
    if rm:
        r_start = rm.start()
        # Risk section usually spans 1,000 to 12,000 chars near the end of MD&A
        r_end_m = RISK_END_RE.search(mda_raw, pos=r_start + 400)
        if r_end_m and (r_end_m.start() - r_start) <= 15000:
            r_end = r_end_m.start()
        else:
            r_end = min(len(mda_raw), r_start + 8000)
        risk_segments.append(mda_raw[r_start:r_end])
        mda_clean = mda_raw[:r_start] + "\n" + mda_raw[r_end:]

    risk_text = "\n".join(risk_segments)
    return mda_clean, risk_text, 1


# ---------------------------------------------------------------------------
# Audit Opinion & Internal Control Defect Extraction from Annual Report Text
# ---------------------------------------------------------------------------
NON_STD_AUDIT_RE = re.compile(
    r"(?:出具了?|被出具|为)\s*(?:保留意见|否定意见|无法表示意见|带强调事项段的无保留意见|带持续经营重大不确定性段落的无保留意见|非标准无保留意见|非标准审计意见)"
)
IC_DEFECT_POS_RE = re.compile(
    r"(?:存在|发现)\s*(?:[1-9一二三四五六七八九十两]+\s*个)?\s*(?:财务报告|非财务报告)?\s*内部控制(?:重大|重要)缺陷|"
    r"内部控制(?:存在|发现)(?:重大|重要)缺陷|"
    r"出具了?(?:否定意见|带强调事项段|无法表示意见|保留意见)的内部控制审计报告"
)
IC_DEFECT_NEG_RE = re.compile(
    r"(?:不存在|未发现|无|没有)\s*(?:财务报告|非财务报告)?\s*内部控制(?:重大|重要)缺陷"
)
BIG4_TEXT_RE = re.compile(
    r"(?:普华永道中天|普华永道|德勤华永|德勤|安永华明|安永|毕马威华振|毕马威|PricewaterhouseCoopers|Deloitte|Ernst\s*&\s*Young|KPMG)",
    flags=re.IGNORECASE,
)
BIG4_ANCHOR_RE = re.compile(
    r"(?:公司聘请的会计师事务所|聘请的会计师事务所|聘任会计师事务所|境内会计师事务所|"
    r"财务报告审计机构|财务报表审计|现聘任|审计机构名称|会计师事务所名称|年审会计师事务所|"
    r"审计报告\s*[\n ]{0,40}(?:[^\n]{0,40})?审|会计师事务所(?:（特殊普通合伙）|\(特殊普通合伙\))?\s*名称)",
    flags=re.IGNORECASE,
)
BIG4_BIO_NEG_RE = re.compile(
    r"(?:曾任|历任|就职于|任职于|任审计|高级经理|项目经理|审计员|注册会计师执业|"
    r"协助.*?内控建设|内控咨询|咨询服务|税务咨询|管理咨询|独立董事|监事)"
)


def extract_ic_audit_signals(full_text):
    # Focus on first 60,000 chars for audit opinion summary
    head = full_text[:min(len(full_text), 60000)]
    non_std = 1 if NON_STD_AUDIT_RE.search(head) else 0

    # Context-restricted Big4 statutory auditor extractor across full text (excludes executive bios & consulting)
    big4_tv = 0
    for m in BIG4_ANCHOR_RE.finditer(full_text):
        win = full_text[m.start():min(len(full_text), m.start() + 300)]
        bm = BIG4_TEXT_RE.search(win)
        if bm:
            ctx = win[max(0, bm.start() - 30):min(len(win), bm.end() + 30)]
            if not BIG4_BIO_NEG_RE.search(ctx):
                big4_tv = 1
                break
    if big4_tv == 0:
        for m in BIG4_TEXT_RE.finditer(full_text):
            ctx = full_text[max(0, m.start() - 80):min(len(full_text), m.end() + 120)]
            if (
                ("中国注册会计师" in ctx or "审计报告" in ctx or "签字注册会计师" in ctx or "主审会计师" in ctx)
                and not BIG4_BIO_NEG_RE.search(ctx)
            ):
                big4_tv = 1
                break

    ic_def = 0
    for m in IC_DEFECT_POS_RE.finditer(full_text):
        ctx = full_text[max(0, m.start() - 25):min(len(full_text), m.end() + 25)]
        if (
            IC_DEFECT_NEG_RE.search(ctx)
            or any(neg in ctx for neg in ["不存在", "未发现", "没有发现", "未见", "未存在", "无重大", "无重要", "不适用", "是否发现", "√否", "√ 否", "非财务报告内部控制重大缺陷：无", "缺陷数量 0", "数量为 0", "数量为0"])
        ):
            continue
        ic_def = 1
        break

    ic_gov_cnt = len(IC_GOV_RE.findall(full_text))
    return non_std, ic_def, ic_gov_cnt, big4_tv


def prepare_tfidf_snippet(mda_clean, full_text):
    """Prepare narrative text for TF-IDF + SVD with Wu Fei treatment lexicon masked out."""
    src = mda_clean if len(mda_clean) >= 1500 else full_text[3000:33000]
    src = src[:25000]
    # Mask out treatment terms so TF-IDF+SVD does not leak D into X
    src = ALL_LEXICON_RE.sub(" ", src)
    # Keep only Chinese characters for clean character n-gram representation
    src = re.sub(r"[^\u4e00-\u9fff]+", " ", src)
    return src.strip()


def main():
    t0 = time.time()
    panel_path = PROC_DIR / "panel_clean.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(f"Missing {panel_path}. Run 01_fetch_and_clean_data.py first.")
    panel = pd.read_parquet(panel_path)
    valid_keys = set(zip(panel["stock_code"].astype(str).str.zfill(6), panel["year"].astype(int)))
    print(f"[Step 2.1] Loaded base clean panel: {len(panel)} firm-years, {panel['stock_code'].nunique()} firms.")

    chunks = sorted(CHUNK_DIR.glob("chunk_*.parquet"))
    print(f"[Step 2.2] Scanning {len(chunks)} annual report text chunks...")

    records = []
    tfidf_keys = []
    tfidf_docs = []

    for ci, cp in enumerate(chunks):
        cdf = pd.read_parquet(cp, columns=["stock_code", "year", "status", "total_chars", "text"])
        for row in cdf.itertuples(index=False):
            code = str(row.stock_code).zfill(6)
            yr = int(row.year)
            if (code, yr) not in valid_keys:
                continue
            if row.status != "ok" or not isinstance(row.text, str) or len(row.text) < 5000:
                continue
            txt = row.text
            total_chars = len(txt)

            # Full-text 5-dimension counts (negation-filtered)
            dim_counts = {k: count_non_negated(txt, rx) for k, rx in DIM_REGEXES.items()}
            total_freq = sum(dim_counts.values())

            # MD&A vs Risk Factors split
            mda_clean, risk_text, mda_found = split_mda_and_risk(txt)
            mda_chars = len(mda_clean)
            risk_chars = len(risk_text)
            if mda_found and mda_chars >= 500:
                mda_freq = sum(count_non_negated(mda_clean, rx) for rx in DIM_REGEXES.values())
                risk_freq = sum(count_non_negated(risk_text, rx) for rx in DIM_REGEXES.values())
            else:
                mda_freq = np.nan
                risk_freq = np.nan

            non_std_audit, ic_defect, ic_gov_cnt, big4_tv = extract_ic_audit_signals(txt)

            records.append({
                "stock_code": code,
                "year": yr,
                "ar_chars": total_chars,
                "freq_AI": dim_counts["AI"],
                "freq_BD": dim_counts["BD"],
                "freq_CC": dim_counts["CC"],
                "freq_BC": dim_counts["BC"],
                "freq_ADT": dim_counts["ADT"],
                "freq_total": total_freq,
                "D_log_total": math.log1p(total_freq),
                "D_per10k": total_freq / (total_chars / 10000.0),
                "D_AI": math.log1p(dim_counts["AI"]),
                "D_BD": math.log1p(dim_counts["BD"]),
                "D_CC": math.log1p(dim_counts["CC"]),
                "D_BC": math.log1p(dim_counts["BC"]),
                "D_ADT": math.log1p(dim_counts["ADT"]),
                "mda_found": mda_found,
                "mda_chars": mda_chars,
                "risk_chars": risk_chars,
                "freq_mda": mda_freq,
                "freq_risk": risk_freq,
                "D_mda_log": math.log1p(mda_freq) if pd.notna(mda_freq) else np.nan,
                "D_mda_per10k": (mda_freq / (mda_chars / 10000.0)) if (pd.notna(mda_freq) and mda_chars > 0) else np.nan,
                "D_risk_log": math.log1p(risk_freq) if pd.notna(risk_freq) else np.nan,
                "D_non_mda_log": math.log1p(max(total_freq - mda_freq, 0)) if pd.notna(mda_freq) else np.nan,
                "D_hype_gap": (math.log1p(total_freq) - math.log1p(mda_freq)) if pd.notna(mda_freq) else np.nan,
                "Audit_NonStd_Text": non_std_audit,
                "IC_Defect_Text": ic_defect,
                "IC_Clean": 1 - max(non_std_audit, ic_defect),
                "Big4_TV": big4_tv,
                "IC_Gov_Cnt": ic_gov_cnt,
                "IC_Gov_Log": math.log1p(ic_gov_cnt),
                "IC_Gov_Per10k": ic_gov_cnt / (total_chars / 10000.0),
            })
            tfidf_keys.append((code, yr))
            tfidf_docs.append(prepare_tfidf_snippet(mda_clean, txt))

        del cdf
        gc.collect()
        if (ci + 1) % 4 == 0 or (ci + 1) == len(chunks):
            print(f"  -> Processed chunk {ci+1}/{len(chunks)} ({len(records)} reports, {time.time()-t0:.1f}s)")

    text_df = pd.DataFrame(records).drop_duplicates(subset=["stock_code", "year"], keep="last").reset_index(drop=True)
    # Align tfidf_docs to deduplicated keys
    seen = {}
    for k, doc in zip(tfidf_keys, tfidf_docs):
        seen[k] = doc
    aligned_docs = [seen[(r.stock_code, r.year)] for r in text_df.itertuples(index=False)]

    # Save masked narrative snippets for strict in-fold TF-IDF+SVD zero-leakage check in Step 5
    pd.DataFrame({
        "stock_code": text_df["stock_code"],
        "year": text_df["year"],
        "tfidf_snippet": aligned_docs,
    }).to_parquet(PROC_DIR / "tfidf_snippets.parquet", index=False)

    print(f"[Step 2.3] Fitting TF-IDF (char 2-3 grams, max_features=3000) + TruncatedSVD(20) on {len(aligned_docs)} reports...")
    t_svd = time.time()
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        max_features=3000,
        min_df=20,
        max_df=0.85,
        sublinear_tf=True,
    )
    X_tfidf = vec.fit_transform(aligned_docs)
    svd = TruncatedSVD(n_components=20, random_state=42)
    X_svd = svd.fit_transform(X_tfidf)
    svd_cols = [f"text_svd_{i:02d}" for i in range(X_svd.shape[1])]
    for i, c in enumerate(svd_cols):
        text_df[c] = X_svd[:, i].astype(np.float32)
    explained_var = float(svd.explained_variance_ratio_.sum())
    print(f"  -> TF-IDF shape={X_tfidf.shape}, SVD-20 explained variance={explained_var:.4f} ({time.time()-t_svd:.1f}s)")

    # Merge text features into base panel
    df = panel.merge(text_df, on=["stock_code", "year"], how="inner")

    # Winsorize continuous text ratios at 1%-99%
    for v in ["D_per10k", "D_mda_per10k", "IC_Gov_Per10k"]:
        if v in df.columns and df[v].notna().sum() > 20:
            lo, hi = df[v].quantile([0.01, 0.99])
            df[v] = df[v].clip(lo, hi)

    # Construct Internal Control & Governance Composite Index (IC_Index)
    # Standardized z-score average of: IC_Clean (+), Big4_TV (+), IndDirCount (+), IC_Gov_Per10k (+), -Mfee (+)
    def zscore(s):
        return (s - s.mean()) / (s.std() + 1e-8)

    df["IC_Index"] = (
        zscore(df["IC_Clean"].fillna(1))
        + zscore(df["Big4_TV"].fillna(df["Big4"].fillna(0)))
        + zscore(df["IndDirCount"].fillna(df["IndDirCount"].median()))
        + zscore(df["IC_Gov_Per10k"].fillna(df["IC_Gov_Per10k"].median()))
        - zscore(df["Mfee"].fillna(df["Mfee"].median()))
    ) / 5.0

    # Construct Instrumental Variables for Step 5 (DoubleML PLIV):
    # IV1: Leave-one-out same CSRC-industry x year peer mean FinTech intensity
    grp_sum = df.groupby(["csrc_ind1", "year"])["D_log_total"].transform("sum")
    grp_cnt = df.groupby(["csrc_ind1", "year"])["D_log_total"].transform("count")
    df["IV_Peer_IndYr"] = np.where(grp_cnt > 1, (grp_sum - df["D_log_total"]) / (grp_cnt - 1), np.nan)

    # IV2: Leave-one-out same CSRC-subindustry (or industry if small) x year peer mean
    grp2_sum = df.groupby(["csrc_ind2", "year"])["D_log_total"].transform("sum")
    grp2_cnt = df.groupby(["csrc_ind2", "year"])["D_log_total"].transform("count")
    df["IV_Peer_SubIndYr"] = np.where(grp2_cnt >= 3, (grp2_sum - df["D_log_total"]) / (grp2_cnt - 1), df["IV_Peer_IndYr"])

    # IV2b (Upgraded Strong-Exogeneity IV): Leave-Own-Province-Out same sub-industry x year peer mean
    prov_col = df["PROVINCE"].fillna("未知")
    df["_prov_tmp"] = prov_col
    p2_sum = df.groupby(["csrc_ind2", "year", "_prov_tmp"])["D_log_total"].transform("sum")
    p2_cnt = df.groupby(["csrc_ind2", "year", "_prov_tmp"])["D_log_total"].transform("count")
    ex2_cnt = grp2_cnt - p2_cnt
    ex2_mean = np.where(ex2_cnt >= 2, (grp2_sum - p2_sum) / np.maximum(ex2_cnt, 1), np.nan)

    p1_sum = df.groupby(["csrc_ind1", "year", "_prov_tmp"])["D_log_total"].transform("sum")
    p1_cnt = df.groupby(["csrc_ind1", "year", "_prov_tmp"])["D_log_total"].transform("count")
    ex1_cnt = grp_cnt - p1_cnt
    ex1_mean = np.where(ex1_cnt >= 2, (grp_sum - p1_sum) / np.maximum(ex1_cnt, 1), np.nan)

    df["IV_Peer_ExProv_SubIndYr"] = np.where(
        pd.notna(ex2_mean), ex2_mean,
        np.where(pd.notna(ex1_mean), ex1_mean, df["IV_Peer_SubIndYr"])
    )
    df = df.drop(columns=["_prov_tmp"])

    # IV3: Spherical distance to Hangzhou x National yearly FinTech diffusion trend (following Dong et al. 2024 / Zhang et al. 2020)
    yr_trend = df.groupby("year")["D_log_total"].transform("mean")
    df["DistHZ_log"] = np.log1p(df["DistHangzhou_km"].fillna(df["DistHangzhou_km"].median()))
    df["IV_DistHZ_Trend"] = df["DistHZ_log"] * yr_trend

    # Construct lead D_{i,t+2} for Placebo test in Step 5 and lag IC_Index_{i,t-1} for pre-determined moderation
    df = df.sort_values(["stock_code", "year"]).reset_index(drop=True)
    df["D_lead2_placebo"] = df.groupby("stock_code")["D_log_total"].shift(-2)
    df["year_lead2"] = df.groupby("stock_code")["year"].shift(-2)
    df.loc[(df["year_lead2"] - df["year"]) != 2, "D_lead2_placebo"] = np.nan
    df = df.drop(columns=["year_lead2"])

    df["IC_Index_lag1"] = df.groupby("stock_code")["IC_Index"].shift(1)
    df["year_lag1"] = df.groupby("stock_code")["year"].shift(1)
    df.loc[(df["year"] - df["year_lag1"]) != 1, "IC_Index_lag1"] = np.nan
    df = df.drop(columns=["year_lag1"])

    # External criterion-validity audit of Big4_TV against Eastmoney latest-year Big4 (2024-2025)
    recent = df[df["year"] >= 2024]
    tp = int(((recent["Big4_TV"] == 1) & (recent["Big4"] == 1)).sum())
    fp = int(((recent["Big4_TV"] == 1) & (recent["Big4"] == 0)).sum())
    fn = int(((recent["Big4_TV"] == 0) & (recent["Big4"] == 1)).sum())
    tn = int(((recent["Big4_TV"] == 0) & (recent["Big4"] == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    val_audit = {
        "big4_tv_criterion_audit_2024_2025": {
            "n_obs": int(len(recent)),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 4),
        },
        "full_panel_big4_tv_rate": round(float(df["Big4_TV"].mean()), 4),
        "full_panel_big4_static_rate": round(float(df["Big4"].mean()), 4),
        "mda_detection_rate": round(float(df["mda_found"].mean()), 4),
    }
    with open(PROC_DIR / "text_validation_audit.json", "w", encoding="utf-8") as f:
        json.dump(val_audit, f, ensure_ascii=False, indent=2)
    print("  -> Big4_TV criterion audit (2024-2025):", json.dumps(val_audit["big4_tv_criterion_audit_2024_2025"]))

    out_path = PROC_DIR / "firm_year_panel.parquet"
    df.to_parquet(out_path, index=False)

    summary = {
        "final_firm_years": int(len(df)),
        "unique_firms": int(df["stock_code"].nunique()),
        "year_range": [int(df["year"].min()), int(df["year"].max())],
        "mda_detection_rate": round(float(df["mda_found"].mean()), 4),
        "mda_valid_obs": int(df["D_mda_log"].notna().sum()),
        "D_log_total_mean": round(float(df["D_log_total"].mean()), 4),
        "D_log_total_std": round(float(df["D_log_total"].std()), 4),
        "D_per10k_mean": round(float(df["D_per10k"].mean()), 4),
        "D_mda_log_mean": round(float(df["D_mda_log"].mean()), 4),
        "D_risk_log_mean": round(float(df["D_risk_log"].mean()), 4),
        "D_hype_gap_mean": round(float(df["D_hype_gap"].mean()), 4),
        "nonzero_fintech_share": round(float((df["freq_total"] > 0).mean()), 4),
        "IC_Clean_rate": round(float(df["IC_Clean"].mean()), 4),
        "Big4_TV_rate": round(float(df["Big4_TV"].mean()), 4),
        "Audit_NonStd_rate": round(float(df["Audit_NonStd_Text"].mean()), 4),
        "IC_Defect_rate": round(float(df["IC_Defect_Text"].mean()), 4),
        "svd20_explained_variance": round(explained_var, 4),
        "script02_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(PROC_DIR / "text_index_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n================ STEP 2 COMPLETE ================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
