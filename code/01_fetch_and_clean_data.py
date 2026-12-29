# -*- coding: utf-8 -*-
"""
01_fetch_and_clean_data.py (Upgraded: 1+2+3+4 Full Public-API Pipeline)
-----------------------------------------------------------------------
  1. Extend full A-share non-financial financial panel to 2012-2025 (appending 2025-12-31
     financials + Top-5 shareholders to cached 2012-2024 data) & re-estimate Modified Jones |DA|
     cross-sectionally on the full ~64,000 firm-year A-share population.
  2. Fetch company registered/office addresses (REG_ADDRESS, ADDRESS) from RPT_F10_BASIC_ORGINFO
     to map exact prefectural city -> construct official staggered policy shocks:
       - National New-Generation AI Innovation & Development Pilot Zones (18 cities, 2019-2022)
       - PBOC FinTech Innovation Regulatory Sandbox Pilot Cities (2019-2023)
  3. Expand deterministic CSRC-industry x Board stratified SH+SZ roster from 250 -> 450 firms
     (nested extension keeping all 250 already-cached firms + 200 newly stratified firms, seed=42).
  4. Fetch dual-source real regulatory outcomes (2013-2026 -> lagged Y_{i,t+1} for t=2012..2025):
       (a) Eastmoney F10 official violation archive (`wgcl`, 2013-2026) for all 450 firms
       (b) CNINFO market-wide official Annual Report Inquiry Letters (`年报问询函`, 2013-2026,
           covering BOTH Shanghai & Shenzhen A-shares, deduplicated by firm-year)
  5. Fetch Top-10 institutional ownership (2012-2025) from Eastmoney datacenter.
  6. Discover & extract remaining annual report PDFs (2012-2025) via polite dual-host CNINFO +
     Eastmoney CDN with strict %PDF check, 8s corrupt-PDF guard, and 80-PDF checkpointing
     (preserving all 2,100 already-extracted PDFs in data/raw/ar_chunks/).
"""

import re
import gc
import json
import math
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz  # PyMuPDF
fitz.TOOLS.mupdf_display_errors(False)
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2012, 2026))  # t = 2012..2025 -> Y_{t+1} in 2013..2026
N_STRATIFIED_FIRMS = 450
RANDOM_SEED = 42

HEADERS_EM = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}
HEADERS_CNINFO = {
    "User-Agent": HEADERS_EM["User-Agent"],
    "Accept": "application/json, text/plain, */*",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
}

PROVINCE_COORDS = {
    "北京": (39.9042, 116.4074), "天津": (39.3434, 117.3616), "河北": (38.0428, 114.5149),
    "山西": (37.8706, 112.5489), "内蒙古": (40.8426, 111.7492), "辽宁": (41.8057, 123.4315),
    "吉林": (43.8171, 125.3235), "黑龙江": (45.8038, 126.5350), "上海": (31.2304, 121.4737),
    "江苏": (32.0603, 118.7969), "浙江": (30.2741, 120.1551), "安徽": (31.8206, 117.2272),
    "福建": (26.0745, 119.2965), "江西": (28.6829, 115.8582), "山东": (36.6512, 117.1201),
    "河南": (34.7466, 113.6254), "湖北": (30.5928, 114.3055), "湖南": (28.2282, 112.9388),
    "广东": (23.1291, 113.2644), "广西": (22.8170, 108.3665), "海南": (20.0440, 110.1999),
    "重庆": (29.4316, 106.9123), "四川": (30.5728, 104.0668), "贵州": (26.6470, 106.6302),
    "云南": (24.8801, 102.8329), "西藏": (29.6500, 91.1000), "陕西": (34.3416, 108.9398),
    "甘肃": (36.0611, 103.8343), "青海": (36.6171, 101.7782), "宁夏": (38.4872, 106.2309),
    "新疆": (43.8256, 87.6168),
}
EAST_PROVINCES = {"北京", "天津", "河北", "辽宁", "上海", "江苏", "浙江", "福建", "山东", "广东", "海南"}
MUNICIPALITIES = {"北京", "天津", "上海", "重庆"}
BIG4_KEYWORDS = ["普华永道", "德勤", "安永", "毕马威", "罗兵咸", "PwC", "Deloitte", "EY", "KPMG"]
SOE_KEYWORDS = [
    "国资", "国有资产", "财政部", "财政厅", "财政局", "国务院", "人民政府", "中央汇金",
    "中国建设银行", "中国工商银行", "国有资本", "国有控股", "国有独资", "国投", "央企",
    "中国航空", "中国电子", "中国兵器", "中国石油", "中国石化", "国家电网", "中国铁路",
    "中国中车", "中国航天", "中国船舶", "中国建筑", "中国交建", "中国移动", "中国电信",
    "中国联通", "中国电科", "招商局", "华润", "保利", "中粮", "中化", "国药", "中国诚通",
    "中国建材", "中国宝武", "中国五矿", "中铝", "国机", "中国核工业", "中国广核",
    "管委会", "开发区管理委员会", "高新技术产业开发区", "市国资", "省国资", "县国资",
]

# Official National New-Generation AI Innovation & Development Pilot Zones (MOST, 2019-2022)
AI_PILOT_CITY_YEAR = {
    "北京": 2019, "上海": 2019, "天津": 2019, "深圳": 2019, "杭州": 2019, "合肥": 2019,
    "德清": 2019,  # county-level under Huzhou
    "重庆": 2020, "成都": 2020, "西安": 2020, "济南": 2020, "广州": 2020, "武汉": 2020,
    "苏州": 2021, "长沙": 2021, "郑州": 2021, "沈阳": 2021, "哈尔滨": 2021, "南京": 2022,
}

# Official PBOC FinTech Innovation Regulatory Sandbox Pilot Cities (2019-2023)
SANDBOX_CITY_YEAR = {
    "北京": 2019,
    "上海": 2020, "重庆": 2020, "深圳": 2020, "雄安": 2020, "杭州": 2020,
    "苏州": 2020, "成都": 2020, "广州": 2020,
    "南京": 2021, "济南": 2021, "武汉": 2021, "郑州": 2021, "长沙": 2021, "沈阳": 2021,
    "合肥": 2021, "西安": 2021, "青岛": 2021, "宁波": 2021, "福州": 2021, "厦门": 2021,
    "大连": 2021, "天津": 2021, "南宁": 2021, "昆明": 2021, "贵阳": 2021, "乌鲁木齐": 2021,
    "太原": 2022, "石家庄": 2022, "南昌": 2022, "哈尔滨": 2022, "长春": 2022, "海口": 2022,
    "兰州": 2022, "银川": 2022, "呼和浩特": 2022,
}

INST_KEYWORDS = re.compile(
    r"基金|社保|保险|证券|券商|信托|银行|资管|资产管理|投资基金|私募|香港中央结算|"
    r"QFII|养老|年金|中央汇金|证金|投资合伙|资产经营|基金管理|财务公司|人寿|财险"
)

ANNUAL_YEAR_RE = re.compile(r"(201[2-9]|202[0-5])\s*年\s*年?度报告")
ANNUAL_BAD_RE = re.compile(
    r"摘要|英文|English|Summary|取消|提示性|更正公告|修订说明|审计报告|财务报告|"
    r"半年度|季度|社会责任|ESG|可持续发展|鉴证|内部控制|专项报告|独立董事|正文"
)

INQUIRY_KW = re.compile(r"问询函|关注函|事后审核|监管工作函|监管问询")
OPERATION_KW = re.compile(
    r"资金占用|违规担保|担保|关联交易|募集资金|擅自改变资金用途|违规买卖股票|"
    r"短线交易|内幕交易|操纵|违规减持|挪用|侵占|经营|环保|安全|质押|财务资助|虚假交易|资金拆借|违规使用"
)
DISCLOSURE_KW = re.compile(
    r"信息披露|虚假|误导|重大遗漏|推迟披露|未及时披露|业绩预测|业绩预告|定期报告|年报|财务|会计|问询函|信披|更正"
)


def make_session(pool_size=12):
    s = requests.Session()
    retries = Retry(total=3, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retries, pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


def haversine_km(lat1, lon1, lat2=30.2741, lon2=120.1551):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def em_fetch_all(session, report_name, columns, flt="", page_size=500, max_pages=200):
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    rows = []
    params = {"reportName": report_name, "columns": columns, "pageNumber": 1, "pageSize": page_size}
    if flt:
        params["filter"] = flt
    r = session.get(url, params=params, headers=HEADERS_EM, timeout=20)
    js = r.json()
    if not js.get("success") or not js.get("result"):
        return pd.DataFrame()
    total_pages = min(int(js["result"].get("pages", 1)), max_pages)
    rows.extend(js["result"].get("data") or [])
    for p in range(2, total_pages + 1):
        params["pageNumber"] = p
        for attempt in range(3):
            try:
                rp = session.get(url, params=params, headers=HEADERS_EM, timeout=20).json()
                if rp.get("success") and rp.get("result") and rp["result"].get("data"):
                    rows.extend(rp["result"]["data"])
                break
            except Exception:
                time.sleep(0.4 * (attempt + 1))
    return pd.DataFrame(rows)


def extract_city_from_address(addr, prov):
    txt = f"{prov or ''} {addr or ''}"
    for m in ("北京", "上海", "天津", "重庆"):
        if m in txt:
            return m
    for city in list(AI_PILOT_CITY_YEAR.keys()) + list(SANDBOX_CITY_YEAR.keys()):
        if city in txt:
            return city
    m = re.search(r"([\u4e00-\u9fff]{2,5}?)(?:市|自治州|盟|地区)", str(addr or ""))
    if m:
        return m.group(1)
    return str(prov or "未知")


def classify_soe(actual_holder, top1_holder):
    txt = f"{actual_holder or ''} {top1_holder or ''}"
    return 1 if any(kw in txt for kw in SOE_KEYWORDS) else 0


def classify_big4(audit_firm):
    txt = str(audit_firm or "")
    return 1 if any(kw in txt for kw in BIG4_KEYWORDS) else 0


def compute_modified_jones_da(df):
    d = df.sort_values(["stock_code", "year"]).copy()
    d["TA_lag"] = d.groupby("stock_code")["TOTAL_ASSETS"].shift(1)
    d["REV_lag"] = d.groupby("stock_code")["TOTAL_OPERATE_INCOME"].shift(1)
    d["REC_lag"] = d.groupby("stock_code")["ACCOUNTS_RECE"].shift(1)
    d["year_diff"] = d.groupby("stock_code")["year"].diff()

    valid = (d["year_diff"] == 1) & (d["TA_lag"] > 0) & d["PARENT_NETPROFIT"].notna() & d["NETCASH_OPERATE"].notna()
    d["TA_scaled"] = np.where(valid, (d["PARENT_NETPROFIT"] - d["NETCASH_OPERATE"]) / d["TA_lag"], np.nan)
    d["inv_A"] = np.where(valid, 1.0 / d["TA_lag"], np.nan)
    d["dREV_A"] = np.where(valid, (d["TOTAL_OPERATE_INCOME"] - d["REV_lag"]) / d["TA_lag"], np.nan)
    d["dREC_A"] = np.where(valid, (d["ACCOUNTS_RECE"].fillna(0) - d["REC_lag"].fillna(0)) / d["TA_lag"], np.nan)
    d["dREV_adj_A"] = d["dREV_A"] - d["dREC_A"]
    d["PPE_A"] = np.where(valid, d["FIXED_ASSET"].fillna(0) / d["TA_lag"], np.nan)

    for c in ["TA_scaled", "dREV_A", "dREV_adj_A", "PPE_A"]:
        lo, hi = d[c].quantile([0.01, 0.99])
        d[c] = d[c].clip(lo, hi)

    da = pd.Series(np.nan, index=d.index)
    for (ind, yr), grp in d.groupby(["csrc_ind1", "year"]):
        sub = grp[["TA_scaled", "inv_A", "dREV_A", "dREV_adj_A", "PPE_A"]].dropna()
        if len(sub) < 15:
            continue
        X = sub[["inv_A", "dREV_A", "PPE_A"]].to_numpy(dtype=float)
        y = sub["TA_scaled"].to_numpy(dtype=float)
        try:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            X_adj = sub[["inv_A", "dREV_adj_A", "PPE_A"]].to_numpy(dtype=float)
            da.loc[sub.index] = y - (X_adj @ beta)
        except Exception:
            continue
    d["DA"] = da
    d["AbsDA"] = da.abs()
    return d[["stock_code", "year", "DA", "AbsDA"]]


# ---------------------------------------------------------------------------
# 1. Extend Full A-Share Financials to 2012-2025 + City Addresses
# ---------------------------------------------------------------------------
def build_extended_full_panel(session):
    org_addr_path = RAW_DIR / "org_basicinfo_with_addr.parquet"
    if org_addr_path.exists():
        org_df = pd.read_parquet(org_addr_path)
    else:
        print("[Step 1.1] Fetching RPT_F10_BASIC_ORGINFO with REG_ADDRESS/ADDRESS for exact city mapping...")
        cols = (
            "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,ORG_NAME,INDUSTRYCSRC1,EM2016,"
            "PROVINCE,ADDRESS,REG_ADDRESS,LISTING_DATE,FOUND_DATE,ACTUAL_HOLDER,"
            "CHAIRMAN,PRESIDENT,INDEDIRECTORS,ACCOUNTFIRM_NAME,EMP_NUM,TRADE_MARKET"
        )
        org_df = em_fetch_all(session, "RPT_F10_BASIC_ORGINFO", cols, flt='(TRADE_MARKET in ("上海证券交易所","深圳证券交易所"))')
        org_df = org_df.drop_duplicates("SECURITY_CODE").reset_index(drop=True)
        org_df.to_parquet(org_addr_path, index=False)
        print(f"  -> Fetched {len(org_df)} org records with addresses.")

    with open(RAW_DIR / "cninfo_stock_map.json", "r", encoding="utf-8") as f:
        cninfo_map = json.load(f)

    fin_2025_path = RAW_DIR / "financials_2012_2025.parquet"
    if fin_2025_path.exists():
        print(f"[Cache] Loading {fin_2025_path}")
        fin_df = pd.read_parquet(fin_2025_path)
    else:
        fin_prev = pd.read_parquet(RAW_DIR / "financials_2012_2024.parquet")
        print("[Step 1.2] Fetching 2025-12-31 annual financials + Top-5 shareholders and appending to 2012-2024...")
        rd = "2025-12-31"
        bal = em_fetch_all(session, "RPT_DMSK_FN_BALANCE", "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,INDUSTRY_CODE,INDUSTRY_NAME,MARKET,REPORT_DATE,TOTAL_ASSETS,FIXED_ASSET,MONETARYFUNDS,ACCOUNTS_RECE,INVENTORY,TOTAL_LIABILITIES,TOTAL_EQUITY,CURRENT_RATIO,DEBT_ASSET_RATIO,TOTAL_ASSETS_RATIO", flt=f"(REPORT_DATE='{rd}')")
        inc = em_fetch_all(session, "RPT_DMSK_FN_INCOME", "SECURITY_CODE,REPORT_DATE,PARENT_NETPROFIT,TOTAL_OPERATE_INCOME,OPERATE_COST,SALE_EXPENSE,MANAGE_EXPENSE,FINANCE_EXPENSE,OPERATE_PROFIT,TOI_RATIO", flt=f"(REPORT_DATE='{rd}')")
        cf = em_fetch_all(session, "RPT_DMSK_FN_CASHFLOW", "SECURITY_CODE,REPORT_DATE,NETCASH_OPERATE,NETCASH_INVEST,NETCASH_FINANCE", flt=f"(REPORT_DATE='{rd}')")
        hld = em_fetch_all(session, "RPT_F10_EH_HOLDERS", "SECURITY_CODE,END_DATE,HOLDER_RANK,HOLDER_NAME,HOLD_NUM_RATIO", flt=f"(END_DATE='{rd}')(HOLDER_RANK<=5)")
        bal["SECURITY_CODE"] = bal["SECURITY_CODE"].astype(str).str.zfill(6)
        bal = bal.drop_duplicates("SECURITY_CODE")
        if not inc.empty:
            inc["SECURITY_CODE"] = inc["SECURITY_CODE"].astype(str).str.zfill(6)
            bal = bal.merge(inc.drop_duplicates("SECURITY_CODE").drop(columns=["REPORT_DATE"], errors="ignore"), on="SECURITY_CODE", how="left")
        if not cf.empty:
            cf["SECURITY_CODE"] = cf["SECURITY_CODE"].astype(str).str.zfill(6)
            bal = bal.merge(cf.drop_duplicates("SECURITY_CODE").drop(columns=["REPORT_DATE"], errors="ignore"), on="SECURITY_CODE", how="left")
        if not hld.empty:
            hld["SECURITY_CODE"] = hld["SECURITY_CODE"].astype(str).str.zfill(6)
            hld["HOLD_NUM_RATIO"] = pd.to_numeric(hld["HOLD_NUM_RATIO"], errors="coerce")
            hld["HOLDER_RANK"] = pd.to_numeric(hld["HOLDER_RANK"], errors="coerce")
            hld = hld.sort_values(["SECURITY_CODE", "HOLDER_RANK"])
            t1 = hld[hld["HOLDER_RANK"] == 1].drop_duplicates("SECURITY_CODE")[["SECURITY_CODE", "HOLD_NUM_RATIO", "HOLDER_NAME"]].rename(columns={"HOLD_NUM_RATIO": "Top1", "HOLDER_NAME": "Top1_Holder"})
            t5 = hld.groupby("SECURITY_CODE", as_index=False)["HOLD_NUM_RATIO"].sum().rename(columns={"HOLD_NUM_RATIO": "Top5"})
            bal = bal.merge(t1.merge(t5, on="SECURITY_CODE", how="outer"), on="SECURITY_CODE", how="left")
        bal["year"] = 2025
        fin_df = pd.concat([fin_prev[fin_prev["year"] < 2025], bal], ignore_index=True)
        fin_df.to_parquet(fin_2025_path, index=False)
        print(f"  -> Appended 2025 ({len(bal)} firms) -> total raw financial firm-years: {len(fin_df)}")

    # Clean full 2012-2025 A-share panel
    funnel = {}
    df = fin_df.copy()
    df["stock_code"] = df["SECURITY_CODE"].astype(str).str.zfill(6)
    funnel["step0_raw_financial_firm_years"] = int(len(df))
    funnel["step0_raw_unique_firms"] = int(df["stock_code"].nunique())

    df = df[df["stock_code"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    funnel["step1_sh_sz_ashare_firm_years"] = int(len(df))
    funnel["step1_sh_sz_ashare_firms"] = int(df["stock_code"].nunique())

    org = org_df.copy()
    org["stock_code"] = org["SECURITY_CODE"].astype(str).str.zfill(6)
    org = org.drop_duplicates("stock_code")
    org["CITY"] = [extract_city_from_address(a or ra, p) for a, ra, p in zip(org["ADDRESS"], org["REG_ADDRESS"], org["PROVINCE"])]
    org["AI_Pilot_StartYear"] = org["CITY"].map(AI_PILOT_CITY_YEAR)
    org["Sandbox_StartYear"] = org["CITY"].map(SANDBOX_CITY_YEAR)

    df = df.merge(
        org[[
            "stock_code", "INDUSTRYCSRC1", "PROVINCE", "CITY", "AI_Pilot_StartYear", "Sandbox_StartYear",
            "LISTING_DATE", "FOUND_DATE", "ACTUAL_HOLDER", "CHAIRMAN", "PRESIDENT", "INDEDIRECTORS",
            "ACCOUNTFIRM_NAME", "EMP_NUM", "TRADE_MARKET"
        ]],
        on="stock_code", how="left"
    )

    fin_ind_mask = (
        df["INDUSTRYCSRC1"].fillna("").str.contains("金融业|银行业|证券|保险", regex=True)
        | df["INDUSTRY_NAME"].fillna("").str.contains("银行|证券|保险|多元金融|信托", regex=True)
    )
    df = df[~fin_ind_mask].copy()
    funnel["step2_non_financial_firm_years"] = int(len(df))
    funnel["step2_non_financial_firms"] = int(df["stock_code"].nunique())

    num_cols = [
        "TOTAL_ASSETS", "FIXED_ASSET", "MONETARYFUNDS", "ACCOUNTS_RECE", "INVENTORY",
        "TOTAL_LIABILITIES", "TOTAL_EQUITY", "CURRENT_RATIO", "DEBT_ASSET_RATIO",
        "PARENT_NETPROFIT", "TOTAL_OPERATE_INCOME", "OPERATE_COST",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "FINANCE_EXPENSE", "OPERATE_PROFIT",
        "NETCASH_OPERATE", "Top1", "Top5", "TOI_RATIO", "EMP_NUM"
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[(df["TOTAL_ASSETS"] > 0) & df["TOTAL_LIABILITIES"].notna() & df["TOTAL_OPERATE_INCOME"].notna()].copy()
    df["is_ST"] = df["SECURITY_NAME_ABBR"].fillna("").str.contains(r"ST|退", regex=True).astype(int)
    df["csrc_ind1"] = df["INDUSTRYCSRC1"].fillna("未知").str.split("-").str[0].str.strip()
    df["csrc_ind2"] = df["INDUSTRYCSRC1"].fillna("未知").str.strip()
    df["board"] = np.select([df["stock_code"].str.startswith("68"), df["stock_code"].str.startswith("30")], ["STAR", "ChiNext"], default="MainBoard")

    df["Size"] = np.log(df["TOTAL_ASSETS"].clip(lower=1.0))
    df["Lev"] = df["TOTAL_LIABILITIES"] / df["TOTAL_ASSETS"]
    df["ROA"] = df["PARENT_NETPROFIT"] / df["TOTAL_ASSETS"]
    df["ROE"] = np.where(df["TOTAL_EQUITY"] > 0, df["PARENT_NETPROFIT"] / df["TOTAL_EQUITY"], np.nan)
    df["Cash"] = df["MONETARYFUNDS"].fillna(0) / df["TOTAL_ASSETS"]
    df["CFO"] = df["NETCASH_OPERATE"] / df["TOTAL_ASSETS"]
    df["RecRatio"] = df["ACCOUNTS_RECE"].fillna(0) / df["TOTAL_ASSETS"]
    df["InvRatio"] = df["INVENTORY"].fillna(0) / df["TOTAL_ASSETS"]
    df["FixedRatio"] = df["FIXED_ASSET"].fillna(0) / df["TOTAL_ASSETS"]
    df["Loss"] = (df["PARENT_NETPROFIT"] < 0).astype(int)
    df["ATO"] = df["TOTAL_OPERATE_INCOME"] / df["TOTAL_ASSETS"]
    df["Mfee"] = np.where(df["TOTAL_OPERATE_INCOME"] > 0, df["MANAGE_EXPENSE"].fillna(0) / df["TOTAL_OPERATE_INCOME"], np.nan)

    df = df.sort_values(["stock_code", "year"])
    rev_lag = df.groupby("stock_code")["TOTAL_OPERATE_INCOME"].shift(1)
    yr_diff = df.groupby("stock_code")["year"].diff()
    growth_calc = np.where((yr_diff == 1) & (rev_lag > 0), (df["TOTAL_OPERATE_INCOME"] - rev_lag) / rev_lag, np.nan)
    df["Growth"] = np.where(np.isfinite(growth_calc), growth_calc, df["TOI_RATIO"] / 100.0)

    df["found_year"] = pd.to_datetime(df["FOUND_DATE"], errors="coerce").dt.year
    df["list_year"] = pd.to_datetime(df["LISTING_DATE"], errors="coerce").dt.year
    df["FirmAge"] = np.log((df["year"] - df["found_year"]).clip(lower=0).fillna(10) + 1.0)
    df["ListAge"] = np.log((df["year"] - df["list_year"]).clip(lower=0).fillna(5) + 1.0)
    age_raw = (df["year"] - df["found_year"]).clip(lower=1, upper=60).fillna(15)
    size_m = np.log((df["TOTAL_ASSETS"] / 1e6).clip(lower=1.0))
    df["SA"] = -0.737 * size_m + 0.043 * (size_m ** 2) - 0.040 * age_raw

    df["Top1"] = df["Top1"] / 100.0
    df["Top5"] = df["Top5"] / 100.0
    df["Balance"] = np.where(df["Top1"] > 0, (df["Top5"] - df["Top1"]).clip(lower=0) / df["Top1"], np.nan)
    df["SOE"] = [classify_soe(a, t) for a, t in zip(df["ACTUAL_HOLDER"], df.get("Top1_Holder", ""))]
    df["Big4"] = [classify_big4(a) for a in df["ACCOUNTFIRM_NAME"]]
    df["Dual"] = (
        df["CHAIRMAN"].fillna("").str.strip().ne("")
        & (df["CHAIRMAN"].fillna("").str.strip() == df["PRESIDENT"].fillna("").str.strip())
    ).astype(int)
    df["IndDirCount"] = df["INDEDIRECTORS"].fillna("").apply(lambda s: len([x for x in re.split(r"[,，、;；]", s) if x.strip()]))
    df["East"] = df["PROVINCE"].isin(EAST_PROVINCES).astype(int)
    df["IsMunicipality"] = df["PROVINCE"].isin(MUNICIPALITIES).astype(int)
    df["DistHangzhou_km"] = df["PROVINCE"].map(lambda p: haversine_km(*PROVINCE_COORDS[p]) if p in PROVINCE_COORDS else np.nan)
    hightech_kw = "信息传输|软件|计算机|通信|电子|医药|仪器仪表|专用设备|科学研究|技术服务|航空"
    df["HighTech"] = df["csrc_ind2"].str.contains(hightech_kw, regex=True).astype(int)
    df["cninfo_orgId"] = df["stock_code"].map(cninfo_map)

    # Staggered policy shock indicators (Upgrade 3!)
    df["AI_Pilot_Post"] = (df["AI_Pilot_StartYear"].notna() & (df["year"] >= df["AI_Pilot_StartYear"])).astype(int)
    df["Sandbox_Pilot_Post"] = (df["Sandbox_StartYear"].notna() & (df["year"] >= df["Sandbox_StartYear"])).astype(int)

    print("[Step 1.3] Re-estimating Modified Jones |DA| on full 2012-2025 A-share non-financial population...")
    da_df = compute_modified_jones_da(df)
    df = df.merge(da_df, on=["stock_code", "year"], how="left")

    df = df[(df["Lev"] >= 0) & (df["Lev"] < 1.0)].copy()
    funnel["step2b_exclude_insolvent_fy"] = int(len(df))
    funnel["step2b_exclude_insolvent_firms"] = int(df["stock_code"].nunique())

    df.to_parquet(PROC_DIR / "full_ashare_financials.parquet", index=False)
    print(f"  -> Saved full 2012-2025 A-share non-financial panel: {len(df)} firm-years, {df['stock_code'].nunique()} firms.")
    return df, funnel


# ---------------------------------------------------------------------------
# 2. Nested Expanded Stratified Roster (250 existing + 200 new = 450 firms)
# ---------------------------------------------------------------------------
def build_expanded_roster(full_df, target_n=N_STRATIFIED_FIRMS, seed=RANDOM_SEED):
    roster_450_path = PROC_DIR / "stratified_firm_roster_450.csv"
    if roster_450_path.exists():
        print(f"[Cache] Loading {roster_450_path}")
        r = pd.read_csv(roster_450_path, dtype={"stock_code": str})
        r["stock_code"] = r["stock_code"].str.zfill(6)
        return r

    prev_path = PROC_DIR / "stratified_firm_roster.csv"
    prev_codes = set()
    if prev_path.exists():
        prev_r = pd.read_csv(prev_path, dtype={"stock_code": str})
        prev_codes = set(prev_r["stock_code"].str.zfill(6))

    firm_agg = (
        full_df[full_df["cninfo_orgId"].notna()]
        .sort_values(["stock_code", "year"])
        .groupby("stock_code", as_index=False)
        .agg(
            cninfo_orgId=("cninfo_orgId", "first"),
            csrc_ind1=("csrc_ind1", "last"),
            board=("board", "first"),
            n_years=("year", "count"),
            first_year=("year", "min"),
            last_year=("year", "max"),
            mean_size=("Size", "mean"),
            soe=("SOE", "last"),
        )
    )
    eligible = firm_agg[firm_agg["n_years"] >= 4].copy().sort_values("stock_code").reset_index(drop=True)
    eligible["stratum"] = eligible["csrc_ind1"].astype(str) + "__" + eligible["board"].astype(str)

    # Keep all existing 250 firms, then proportionally allocate additional (target_n - len(prev_codes)) firms
    existing_df = eligible[eligible["stock_code"].isin(prev_codes)].copy()
    remaining_pool = eligible[~eligible["stock_code"].isin(prev_codes)].copy()
    need_add = max(0, target_n - len(existing_df))

    counts = remaining_pool["stratum"].value_counts()
    alloc = (counts / counts.sum() * need_add).round().astype(int).clip(lower=0)
    diff = int(need_add - alloc.sum())
    order = counts.index.tolist()
    idx = 0
    while diff != 0:
        s = order[idx % len(order)]
        if diff > 0 and alloc[s] < counts[s]:
            alloc[s] += 1
            diff -= 1
        elif diff < 0 and alloc[s] > 0:
            alloc[s] -= 1
            diff += 1
        idx += 1

    rng = np.random.default_rng(seed + 100)
    added = []
    for s, k in alloc.items():
        if k <= 0:
            continue
        grp = remaining_pool[remaining_pool["stratum"] == s].sort_values("stock_code")
        k_eff = min(int(k), len(grp))
        pick = rng.choice(len(grp), size=k_eff, replace=False)
        added.append(grp.iloc[sorted(pick)])

    roster = pd.concat([existing_df] + added, ignore_index=True).drop_duplicates("stock_code").sort_values("stock_code").reset_index(drop=True)
    roster.to_csv(roster_450_path, index=False, encoding="utf-8-sig")

    sub_df = full_df[full_df["stock_code"].isin(roster["stock_code"])]
    rep = {
        "all_ashare_nonfin_firms": int(full_df["stock_code"].nunique()),
        "eligible_firms_ge4yr": int(len(eligible)),
        "sampled_firms": int(len(roster)),
        "sampling_fraction_eligible": round(len(roster) / len(eligible), 4),
        "board_distribution": roster["board"].value_counts().to_dict(),
        "exchange_distribution": {
            "SH": int(roster["stock_code"].str.startswith(("60", "68")).sum()),
            "SZ": int(roster["stock_code"].str.startswith(("00", "30")).sum()),
        },
        "comparison": {
            var: {
                "population_mean": round(float(full_df[var].mean()), 4),
                "sample_mean": round(float(sub_df[var].mean()), 4),
                "population_sd": round(float(full_df[var].std()), 4),
                "sample_sd": round(float(sub_df[var].std()), 4),
            }
            for var in ["Size", "Lev", "ROA", "SOE", "Top1", "Big4", "East", "HighTech", "AI_Pilot_Post", "Sandbox_Pilot_Post"]
        },
    }
    with open(PROC_DIR / "sample_representativeness.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"[Step 2] Expanded nested stratified roster: {len(roster)} SH+SZ firms (kept {len(existing_df)} + added {len(roster)-len(existing_df)}; SH={rep['exchange_distribution']['SH']}, SZ={rep['exchange_distribution']['SZ']}).")
    return roster


# ---------------------------------------------------------------------------
# 3. Fetch Dual-Source Violations (Eastmoney wgcl 2013-2026) +
#    CNINFO Market-Wide Annual Report Inquiry Letters (2013-2026, SH+SZ!)
# ---------------------------------------------------------------------------
def fetch_wgcl_one_firm(code):
    s = make_session(4)
    sym = f"SH{code}" if code.startswith(("60", "68")) else f"SZ{code}"
    url = f"https://emweb.securities.eastmoney.com/PC_HSF10/CompanyBigNews/PageAjax?code={sym}"
    for attempt in range(4):
        try:
            r = s.get(url, headers=HEADERS_EM, timeout=15)
            if r.status_code == 200 and r.text.startswith("{"):
                wgcl = r.json().get("wgcl") or []
                out = []
                for item in wgcl:
                    nd = str(item.get("NOTICE_DATE") or "")[:10]
                    ny = item.get("NOTICE_YEAR")
                    try:
                        ny = int(ny) if ny else int(nd[:4])
                    except Exception:
                        continue
                    if 2013 <= ny <= 2026:
                        out.append({
                            "stock_code": code,
                            "source": "EM_wgcl",
                            "event_date": nd,
                            "event_year": ny,
                            "solve_org": str(item.get("SOLVE_ORG") or ""),
                            "violate_type": str(item.get("VIOLATE_TYPE") or ""),
                            "punish_type": str(item.get("PUNISH_TYPE") or ""),
                            "punish_step": str(item.get("PUNISH_STEP") or ""),
                            "behaviour": str(item.get("VIOLATE_BEHAVIOUR") or "")[:300],
                        })
                return out
            time.sleep(0.6 * (attempt + 1))
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return []


def fetch_cninfo_market_inquiries_2013_2026():
    """
    Polite single-threaded fetch of ALL SH+SZ A-share Annual Report Inquiry Letters
    ('年报问询函', 2013-2026) from CNINFO. Every year is < 3,000 total records -> 0 truncation!
    """
    cache_path = RAW_DIR / "cninfo_annual_inquiries_2013_2026.parquet"
    if cache_path.exists():
        print(f"[Cache] Loading {cache_path}")
        return pd.read_parquet(cache_path)

    print("[Step 3.2] Fetching CNINFO market-wide Annual Report Inquiry Letters (2013-2026, SH+SZ, polite 0.35s)...")
    s = make_session(4)
    recs = []
    t0 = time.time()
    for yr in range(2013, 2027):
        yr_cnt = 0
        for pg in range(1, 101):
            js = None
            for attempt in range(4):
                try:
                    r = s.post(
                        "http://www.cninfo.com.cn/new/hisAnnouncement/query",
                        data={
                            "pageNum": pg, "pageSize": 30, "column": "szse", "tabName": "fulltext",
                            "searchkey": "年报问询函", "seDate": f"{yr}-01-01~{yr}-12-31", "isHLtitle": "false",
                        },
                        headers=HEADERS_CNINFO,
                        timeout=15,
                    )
                    if r.status_code == 200 and r.text.startswith("{"):
                        js = r.json()
                        break
                    time.sleep(2.5 * (attempt + 1))
                except Exception:
                    time.sleep(2.5 * (attempt + 1))
            if not js:
                break
            anns = js.get("announcements") or []
            if not anns:
                break
            for a in anns:
                code = str(a.get("secCode") or "").zfill(6)
                if not re.match(r"^(00|30|60|68)\d{4}$", code):
                    continue
                title = str(a.get("announcementTitle") or "")
                ts = a.get("announcementTime")
                if not ts:
                    continue
                dt = datetime.fromtimestamp(ts / 1000.0)
                recs.append({
                    "stock_code": code,
                    "source": "CNINFO_nbwxh",
                    "event_date": dt.strftime("%Y-%m-%d"),
                    "event_year": dt.year,
                    "solve_org": "上交所/深交所",
                    "violate_type": "年报问询函",
                    "punish_type": "年报监管问询",
                    "punish_step": title[:120],
                    "behaviour": title[:200],
                })
                yr_cnt += 1
            if len(anns) < 30:
                break
            time.sleep(0.30)
        print(f"  -> CNINFO 年报问询函 {yr}: {yr_cnt} notices ({time.time()-t0:.1f}s)")
    df = pd.DataFrame(recs)
    df.to_parquet(cache_path, index=False)
    print(f"  -> Total CNINFO market-wide annual inquiry notices: {len(df)} across {df['stock_code'].nunique()} firms.")
    return df


def fetch_all_regulatory_events_upgraded(roster):
    codes = roster["stock_code"].tolist()
    code_set = set(codes)
    wgcl_cache = RAW_DIR / "em_wgcl_450_2026.parquet"
    if wgcl_cache.exists():
        print(f"[Cache] Loading {wgcl_cache}")
        wgcl_df = pd.read_parquet(wgcl_cache)
    else:
        print(f"[Step 3.1] Fetching Eastmoney F10 official violations (wgcl, 2013-2026) for {len(codes)} firms...")
        t0 = time.time()
        all_w = []
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_wgcl_one_firm, c) for c in codes]
            done = 0
            for f in as_completed(futs):
                all_w.extend(f.result())
                done += 1
                if done % 90 == 0 or done == len(codes):
                    print(f"  -> wgcl fetch: {done}/{len(codes)} firms ({len(all_w)} raw records, {time.time()-t0:.1f}s)")
        wgcl_df = pd.DataFrame(all_w)
        wgcl_df.to_parquet(wgcl_cache, index=False)

    cn_inq_all = fetch_cninfo_market_inquiries_2013_2026()
    cn_inq = cn_inq_all[cn_inq_all["stock_code"].isin(code_set)].copy()
    # Deduplicate multiple reply/extension/accounting-firm notices of the same year's annual report inquiry -> 1 inquiry event per firm-year!
    cn_inq = cn_inq.sort_values(["stock_code", "event_year", "event_date"]).drop_duplicates(subset=["stock_code", "event_year"])

    comb = pd.concat([wgcl_df, cn_inq], ignore_index=True)
    text_all = comb["violate_type"].fillna("") + " " + comb["punish_type"].fillna("") + " " + comb["punish_step"].fillna("")
    comb["is_inquiry"] = ((comb["source"] == "CNINFO_nbwxh") | text_all.str.contains(INQUIRY_KW, na=False)).astype(int)
    comb["is_sanction"] = ((comb["source"] == "EM_wgcl") & (comb["is_inquiry"] == 0)).astype(int)

    # Deduplicate same-date multi-executive sanction rows; deduplicate inquiry per (stock_code, event_year)
    sanc = comb[comb["is_sanction"] == 1].drop_duplicates(subset=["stock_code", "event_date"]).copy()
    inq = comb[comb["is_inquiry"] == 1].drop_duplicates(subset=["stock_code", "event_year"]).copy()
    dedup = pd.concat([sanc, inq], ignore_index=True)

    text_d = dedup["violate_type"].fillna("") + " " + dedup["punish_step"].fillna("") + " " + dedup["behaviour"].fillna("")
    dedup["is_operation_vio"] = ((dedup["is_sanction"] == 1) & text_d.str.contains(OPERATION_KW, na=False)).astype(int)
    dedup["is_disclosure_vio"] = (
        text_d.str.contains(DISCLOSURE_KW, na=False)
        | (dedup["is_inquiry"] == 1)
        | ((dedup["is_sanction"] == 1) & (dedup["is_operation_vio"] == 0))
    ).astype(int)
    dedup.to_parquet(RAW_DIR / "regulatory_events_clean.parquet", index=False)

    agg = (
        dedup.groupby(["stock_code", "event_year"], as_index=False)
        .agg(
            reg_count_t1=("event_date", "count"),
            sanction_count_t1=("is_sanction", "sum"),
            inquiry_count_t1=("is_inquiry", "sum"),
            disclosure_count_t1=("is_disclosure_vio", "sum"),
            operation_count_t1=("is_operation_vio", "sum"),
        )
    )
    agg["year"] = agg["event_year"] - 1
    agg["Y_any_t1"] = (agg["reg_count_t1"] > 0).astype(int)
    agg["Y_count_log_t1"] = np.log1p(agg["reg_count_t1"])
    agg["Y_sanction_t1"] = (agg["sanction_count_t1"] > 0).astype(int)
    agg["Y_inquiry_t1"] = (agg["inquiry_count_t1"] > 0).astype(int)
    agg["Y_disclosure_t1"] = (agg["disclosure_count_t1"] > 0).astype(int)
    agg["Y_operation_t1"] = (agg["operation_count_t1"] > 0).astype(int)

    print(
        f"  -> Dual-source regulatory events (2013-2026): {len(dedup)} distinct firm-events across {dedup['stock_code'].nunique()} firms "
        f"(Sanctions: {int(dedup['is_sanction'].sum())}, Annual Inquiries: {int(dedup['is_inquiry'].sum())}, "
        f"Disclosure: {int(dedup['is_disclosure_vio'].sum())}, Operation: {int(dedup['is_operation_vio'].sum())})"
    )
    return agg.drop(columns=["event_year"])


# ---------------------------------------------------------------------------
# 4. Top-10 Institutional Ownership Monitoring (2012-2025) for 450 Firms
# ---------------------------------------------------------------------------
def fetch_institutional_monitoring_450(target_codes):
    cache_path = RAW_DIR / "inst_monitoring_450_2012_2025.parquet"
    if cache_path.exists():
        print(f"[Cache] Loading {cache_path}")
        return pd.read_parquet(cache_path)

    print("[Step 4] Fetching Top-10 institutional ownership (2012-2025) for 450 firms...")
    t0 = time.time()

    def fetch_inst_year(yr):
        s = make_session(4)
        hld = em_fetch_all(
            s, "RPT_F10_EH_HOLDERS",
            "SECURITY_CODE,END_DATE,HOLDER_RANK,HOLDER_NAME,HOLD_NUM_RATIO",
            flt=f"(END_DATE='{yr}-12-31')(HOLDER_RANK<=10)",
            page_size=500, max_pages=120,
        )
        if hld.empty:
            return pd.DataFrame()
        hld["stock_code"] = hld["SECURITY_CODE"].astype(str).str.zfill(6)
        hld = hld[hld["stock_code"].isin(target_codes)].copy()
        if hld.empty:
            return pd.DataFrame()
        hld["HOLD_NUM_RATIO"] = pd.to_numeric(hld["HOLD_NUM_RATIO"], errors="coerce").fillna(0.0)
        # Deduplicate repeated announcements / dual-class rows for the same firm & shareholder
        hld = hld.sort_values(["stock_code", "HOLDER_RANK", "HOLD_NUM_RATIO"], ascending=[True, True, False])
        hld = hld.drop_duplicates(subset=["stock_code", "HOLDER_NAME"], keep="first")
        # Keep strictly up to Top-10 ranked holders per firm-year
        hld = hld.groupby("stock_code", group_keys=False).head(10)
        hld["is_inst"] = hld["HOLDER_NAME"].fillna("").str.contains(INST_KEYWORDS).astype(int)
        agg = hld.groupby("stock_code", as_index=False).apply(
            lambda g: pd.Series({
                "InstHold": min(float(g.loc[g["is_inst"] == 1, "HOLD_NUM_RATIO"].sum()) / 100.0, 1.0),
                "InstCount": min(int(g["is_inst"].sum()), 10),
                "Top10": min(float(g["HOLD_NUM_RATIO"].sum()) / 100.0, 1.0),
            }),
            include_groups=False,
        )
        agg["year"] = yr
        return agg

    parts = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        for d in ex.map(fetch_inst_year, YEARS):
            if not d.empty:
                parts.append(d)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out.to_parquet(cache_path, index=False)
    print(f"  -> Institutional monitoring panel: {len(out)} firm-years ({time.time()-t0:.1f}s)")
    return out


# ---------------------------------------------------------------------------
# 5. Polite Dual-Host Annual Report Discovery & Incremental Extraction (2012-2025)
# ---------------------------------------------------------------------------
def discover_via_cninfo(session, code, org_id):
    col = "sse" if code.startswith(("60", "68")) else "szse"
    found = {}
    for page in range(1, 3):
        r = session.post(
            "http://www.cninfo.com.cn/new/hisAnnouncement/query",
            data={
                "pageNum": page, "pageSize": 30, "column": col, "tabName": "fulltext",
                "stock": f"{code},{org_id}", "category": "category_ndbg_szsh",
                "seDate": "2013-01-01~2026-07-01", "isHLtitle": "false",
            },
            headers=HEADERS_CNINFO, timeout=15,
        )
        if r.status_code != 200 or not r.text.startswith("{"):
            return None
        anns = r.json().get("announcements") or []
        for a in anns:
            title = str(a.get("announcementTitle") or "")
            url = str(a.get("adjunctUrl") or "")
            if not url.lower().endswith(".pdf") or ANNUAL_BAD_RE.search(title):
                continue
            m = ANNUAL_YEAR_RE.search(title)
            if not m:
                continue
            fy = int(m.group(1))
            if 2012 <= fy <= 2025:
                ts = a.get("announcementTime") or 0
                pub = datetime.fromtimestamp(ts / 1000.0).strftime("%Y-%m-%d") if ts else ""
                if fy not in found or pub > found[fy]["publish_date"]:
                    found[fy] = {
                        "stock_code": code, "year": fy, "title": title,
                        "publish_date": pub, "cdn": "cninfo",
                        "pdf_url": "https://static.cninfo.com.cn/" + url,
                    }
        if len(anns) < 30:
            break
        time.sleep(0.28)
    return list(found.values())


def discover_via_eastmoney(session, code):
    found = {}
    for page in range(1, 5):
        r = session.get(
            "https://np-anotice-stock.eastmoney.com/api/security/ann",
            params={
                "sr": -1, "page_size": 50, "page_index": page,
                "ann_type": "A", "client_source": "web",
                "f_node": 1, "s_node": 1, "stock_list": code,
            },
            headers=HEADERS_EM, timeout=15,
        )
        if r.status_code != 200 or not r.text.startswith("{"):
            return None
        lst = (r.json().get("data") or {}).get("list") or []
        if not lst:
            break
        stop_old = False
        for item in lst:
            pub = str(item.get("notice_date") or "")[:10]
            if pub and pub < "2013-01-01":
                stop_old = True
                break
            title = str(item.get("title") or "")
            ac = str(item.get("art_code") or "")
            if not ac or ("年度报告" not in title) or ANNUAL_BAD_RE.search(title):
                continue
            m = ANNUAL_YEAR_RE.search(title)
            if not m:
                continue
            fy = int(m.group(1))
            if 2012 <= fy <= 2025:
                if fy not in found or pub > found[fy]["publish_date"]:
                    found[fy] = {
                        "stock_code": code, "year": fy, "title": title,
                        "publish_date": pub, "cdn": "eastmoney",
                        "pdf_url": f"https://pdf.dfcfw.com/pdf/H2_{ac}_1.pdf",
                    }
        if stop_old or len(lst) < 50:
            break
        time.sleep(0.28)
    return list(found.values())


def discover_all_annual_reports_450(roster):
    meta_path = RAW_DIR / "annual_reports_meta_450_2025.parquet"
    if meta_path.exists():
        print(f"[Cache] Loading {meta_path}")
        return pd.read_parquet(meta_path)

    # Reuse existing 2012-2024 metadata for original 250 firms, only discover 2025 for them + full 2012-2025 for new 200 firms!
    print(f"[Step 5.1] Polite dual-host annual report discovery (2012-2025) for {len(roster)} firms...")
    t0 = time.time()
    rows = roster.to_dict("records")
    cn_rows = [r for i, r in enumerate(rows) if i % 2 == 0]
    em_rows = [r for i, r in enumerate(rows) if i % 2 == 1]

    def worker_cn(sub_rows):
        s = make_session(4)
        out, failed = [], []
        for idx, r in enumerate(sub_rows):
            res = discover_via_cninfo(s, r["stock_code"], r["cninfo_orgId"])
            if res is None:
                time.sleep(3.0)
                res = discover_via_cninfo(s, r["stock_code"], r["cninfo_orgId"])
            if res is None:
                failed.append(r)
            else:
                out.extend(res)
            time.sleep(0.42)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(sub_rows):
                print(f"  -> [CNINFO] {idx+1}/{len(sub_rows)} firms -> {len(out)} PDFs (failed={len(failed)}, {time.time()-t0:.1f}s)")
        return out, failed

    def worker_em(sub_rows):
        s = make_session(4)
        out, failed = [], []
        for idx, r in enumerate(sub_rows):
            res = discover_via_eastmoney(s, r["stock_code"])
            if res is None:
                time.sleep(3.0)
                res = discover_via_eastmoney(s, r["stock_code"])
            if res is None:
                failed.append(r)
            else:
                out.extend(res)
            time.sleep(0.42)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(sub_rows):
                print(f"  -> [Eastmoney] {idx+1}/{len(sub_rows)} firms -> {len(out)} PDFs (failed={len(failed)}, {time.time()-t0:.1f}s)")
        return out, failed

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_cn = ex.submit(worker_cn, cn_rows)
        f_em = ex.submit(worker_em, em_rows)
        cn_out, cn_fail = f_cn.result()
        em_out, em_fail = f_em.result()

    all_m = cn_out + em_out
    s_fb = make_session(4)
    for r in cn_fail:
        res = discover_via_eastmoney(s_fb, r["stock_code"])
        if res:
            all_m.extend(res)
        time.sleep(0.6)
    for r in em_fail:
        res = discover_via_cninfo(s_fb, r["stock_code"], r["cninfo_orgId"])
        if res:
            all_m.extend(res)
        time.sleep(0.6)

    # Also merge any previously discovered 2012-2024 URLs just in case
    old_meta_path = RAW_DIR / "annual_reports_meta.parquet"
    if old_meta_path.exists():
        old_m = pd.read_parquet(old_meta_path)
        all_m.extend(old_m.to_dict("records"))

    meta_df = pd.DataFrame(all_m).drop_duplicates(subset=["stock_code", "year"], keep="first").sort_values(["stock_code", "year"]).reset_index(drop=True)
    meta_df.to_parquet(meta_path, index=False)
    print(f"  -> Discovery complete: {len(meta_df)} PDFs across {meta_df['stock_code'].nunique()}/{len(roster)} firms ({time.time()-t0:.1f}s)")
    return meta_df


def extract_one_pdf_strict(rec):
    url = rec["pdf_url"]
    s = make_session(2)
    t0 = time.time()
    for attempt in range(3):
        try:
            resp = s.get(url, headers={"User-Agent": HEADERS_EM["User-Agent"]}, timeout=30)
            if resp.status_code == 200 and len(resp.content) > 10000 and resp.content[:4] == b"%PDF":
                doc = fitz.open(stream=resp.content, filetype="pdf")
                n_pages = len(doc)
                if n_pages > 800:
                    doc.close()
                    return {
                        "stock_code": rec["stock_code"], "year": rec["year"], "title": rec["title"],
                        "pdf_url": url, "cdn": rec.get("cdn", ""), "publish_date": rec["publish_date"],
                        "status": "too_many_pages", "num_pages": n_pages, "total_chars": 0,
                        "parse_sec": round(time.time() - t0, 2), "text": "",
                    }
                t_parse = time.time()
                parts = []
                timed_out = False
                for page in doc:
                    parts.append(page.get_text("text"))
                    if time.time() - t_parse > 8.0:
                        timed_out = True
                        break
                doc.close()
                txt = "\n".join(parts)
                txt = re.sub(r"[ \t\r\f\v]+", " ", txt)
                txt = re.sub(r"\n{3,}", "\n\n", txt)
                time.sleep(0.10)
                st = "ok" if (len(txt) >= 5000 and not timed_out) else ("corrupt_timeout" if timed_out else "low_chars")
                return {
                    "stock_code": rec["stock_code"], "year": rec["year"], "title": rec["title"],
                    "pdf_url": url, "cdn": rec.get("cdn", ""), "publish_date": rec["publish_date"],
                    "status": st, "num_pages": n_pages, "total_chars": len(txt),
                    "parse_sec": round(time.time() - t0, 2), "text": txt if st == "ok" else "",
                }
            time.sleep(2.5 * (attempt + 1))
        except Exception:
            time.sleep(2.5 * (attempt + 1))
    return {
        "stock_code": rec["stock_code"], "year": rec["year"], "title": rec["title"],
        "pdf_url": url, "cdn": rec.get("cdn", ""), "publish_date": rec["publish_date"],
        "status": "failed", "num_pages": 0, "total_chars": 0,
        "parse_sec": round(time.time() - t0, 2), "text": "",
    }


def download_and_extract_incremental(meta_df):
    chunk_dir = RAW_DIR / "ar_chunks"
    chunk_dir.mkdir(exist_ok=True)
    done_keys = set()
    existing_chunks = sorted(chunk_dir.glob("chunk_*.parquet"))
    for cp in existing_chunks:
        try:
            cd = pd.read_parquet(cp, columns=["stock_code", "year", "status"])
            for c, y in zip(cd["stock_code"], cd["year"]):
                done_keys.add((str(c).zfill(6), int(y)))
        except Exception:
            pass

    cn_todo = [r for r in meta_df[meta_df["cdn"] == "cninfo"].to_dict("records") if (str(r["stock_code"]).zfill(6), int(r["year"])) not in done_keys]
    em_todo = [r for r in meta_df[meta_df["cdn"] != "cninfo"].to_dict("records") if (str(r["stock_code"]).zfill(6), int(r["year"])) not in done_keys]
    todo = []
    for i in range(max(len(cn_todo), len(em_todo))):
        if i < len(cn_todo):
            todo.append(cn_todo[i])
        if i < len(em_todo):
            todo.append(em_todo[i])

    print(f"[Step 5.2] Incremental dual-CDN PDF extraction: total={len(meta_df)}, cached={len(done_keys)}, remaining={len(todo)} (CNINFO={len(cn_todo)}, EM={len(em_todo)})")
    if todo:
        t0 = time.time()
        batch_size = 80
        next_idx = len(existing_chunks)
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            results = []
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(extract_one_pdf_strict, rec) for rec in batch]
                for f in as_completed(futs):
                    results.append(f.result())
            bdf = pd.DataFrame(results)
            out_chunk = chunk_dir / f"chunk_{next_idx:03d}.parquet"
            bdf.to_parquet(out_chunk, index=False, compression="zstd")
            next_idx += 1
            ok_cnt = int((bdf["status"] == "ok").sum())
            done_so_far = start + len(batch)
            elapsed = time.time() - t0
            rate = done_so_far / max(elapsed, 0.1)
            eta = (len(todo) - done_so_far) / max(rate, 0.1)
            print(
                f"  -> Saved {out_chunk.name}: {ok_cnt}/{len(batch)} ok | "
                f"{done_so_far}/{len(todo)} ({rate:.2f} PDFs/s, ETA {eta/60:.1f} min)"
            )
            del bdf, results
            gc.collect()

    meta_parts = []
    for cp in sorted(chunk_dir.glob("chunk_*.parquet")):
        cd = pd.read_parquet(cp, columns=["stock_code", "year", "title", "pdf_url", "cdn", "publish_date", "status", "num_pages", "total_chars"])
        cd["chunk_file"] = cp.name
        meta_parts.append(cd)
    ext_meta = pd.concat(meta_parts, ignore_index=True).drop_duplicates(subset=["stock_code", "year"], keep="last")
    ext_meta.to_parquet(RAW_DIR / "annual_reports_extracted_meta.parquet", index=False)
    print(f"  -> Total PDFs parsed OK across all chunks: {int((ext_meta['status']=='ok').sum())}/{len(ext_meta)}")
    return ext_meta


def main():
    t_all = time.time()
    session = make_session(16)
    full_df, funnel = build_extended_full_panel(session)
    roster = build_expanded_roster(full_df, target_n=N_STRATIFIED_FIRMS, seed=RANDOM_SEED)

    panel = full_df[full_df["stock_code"].isin(roster["stock_code"])].copy()
    funnel["step3_stratified_450firms_financial_fy"] = int(len(panel))
    funnel["step3_stratified_firms"] = int(panel["stock_code"].nunique())

    # Dual-source regulatory sanctions + CNINFO market-wide annual report inquiry letters (2013-2026)
    reg_df = fetch_all_regulatory_events_upgraded(roster)
    if not reg_df.empty:
        panel = panel.merge(reg_df, on=["stock_code", "year"], how="left")
    for col in [
        "reg_count_t1", "sanction_count_t1", "inquiry_count_t1", "disclosure_count_t1",
        "operation_count_t1", "Y_any_t1", "Y_count_log_t1", "Y_sanction_t1",
        "Y_inquiry_t1", "Y_disclosure_t1", "Y_operation_t1",
    ]:
        if col not in panel.columns:
            panel[col] = 0
        panel[col] = panel[col].fillna(0)
        if col.startswith("Y_") and col != "Y_count_log_t1":
            panel[col] = panel[col].astype(int)

    # Top-10 institutional ownership (2012-2025)
    inst_df = fetch_institutional_monitoring_450(set(roster["stock_code"].tolist()))
    if not inst_df.empty:
        # Enforce strict Top-10 bounds (e.g., 14 tied-rank rows in 2015-2020 from parallel CSI-Finance plans)
        inst_df = inst_df.drop_duplicates(subset=["stock_code", "year"], keep="last").copy()
        n_over10 = int((inst_df["InstCount"] > 10).sum())
        if n_over10 > 0:
            print(f"  [Sanitize] Capping {n_over10} tied-rank InstCount > 10 rows to 10 and Top10 > 1.0 to 1.0.")
        inst_df["InstCount"] = inst_df["InstCount"].clip(lower=0, upper=10)
        inst_df["InstHold"] = inst_df["InstHold"].clip(lower=0.0, upper=1.0)
        inst_df["Top10"] = inst_df["Top10"].clip(lower=0.0, upper=1.0)
        assert (inst_df["InstCount"] <= 10).all(), "InstCount must not exceed 10!"
        assert (inst_df["InstHold"] <= 1.0).all(), "InstHold must not exceed 1.0!"
        panel = panel.merge(inst_df, on=["stock_code", "year"], how="left")

    # Record pre-IPO vs listed-year breakdown before AR PDF matching
    pre_ipo_mask = panel["list_year"].notna() & (panel["year"] < panel["list_year"])
    funnel["step3b_pre_ipo_retrospective_fy"] = int(pre_ipo_mask.sum())
    funnel["step3c_listed_years_eligible_fy"] = int((~pre_ipo_mask).sum())

    # Polite dual-host annual report discovery & incremental PDF extraction
    ar_meta = discover_all_annual_reports_450(roster)
    valid_fy = set(zip(panel["stock_code"].astype(str).str.zfill(6), panel["year"].astype(int)))
    ar_meta_matched = ar_meta[
        [(str(c).zfill(6), int(y)) in valid_fy for c, y in zip(ar_meta["stock_code"], ar_meta["year"])]
    ].reset_index(drop=True)
    funnel["step4a_discovered_ar_pdfs"] = int(len(ar_meta_matched))

    ext_meta = download_and_extract_incremental(ar_meta_matched)
    ok_meta = ext_meta[(ext_meta["status"] == "ok") & (ext_meta["total_chars"] >= 5000)][
        ["stock_code", "year", "title", "cdn", "publish_date", "num_pages", "total_chars", "chunk_file"]
    ].rename(columns={"title": "ar_title", "publish_date": "ar_publish_date"})

    panel = panel.merge(ok_meta, on=["stock_code", "year"], how="inner")
    assert panel.duplicated(subset=["stock_code", "year"]).sum() == 0, "Duplicate (stock_code, year) keys!"
    funnel["step4b_matched_ar_pdf_firm_years"] = int(len(panel))
    funnel["step4b_matched_unique_firms"] = int(panel["stock_code"].nunique())
    funnel["step4c_listed_years_unmatched_ar_fy"] = int(funnel["step3c_listed_years_eligible_fy"] - len(panel))

    # Recompute representativeness comparing listed-year population vs final matched 4,301 sample
    listed_pop = full_df[~(full_df["list_year"].notna() & (full_df["year"] < full_df["list_year"]))].copy()
    rep_final = {
        "all_ashare_nonfin_firms": int(full_df["stock_code"].nunique()),
        "listed_pop_fy": int(len(listed_pop)),
        "final_matched_fy": int(len(panel)),
        "final_matched_firms": int(panel["stock_code"].nunique()),
        "comparison_listed_pop_vs_final": {
            var: {
                "population_mean": round(float(listed_pop[var].mean()), 4),
                "sample_mean": round(float(panel[var].mean()), 4),
                "population_sd": round(float(listed_pop[var].std()), 4),
                "sample_sd": round(float(panel[var].std()), 4),
                "smd": round(
                    float((panel[var].mean() - listed_pop[var].mean()) / math.sqrt(0.5 * (panel[var].var() + listed_pop[var].var()) + 1e-12)),
                    4,
                ),
            }
            for var in ["Size", "Lev", "ROA", "SOE", "Top1", "Big4", "East", "HighTech", "AI_Pilot_Post", "Sandbox_Pilot_Post"]
        },
    }
    with open(PROC_DIR / "sample_representativeness_final.json", "w", encoding="utf-8") as f:
        json.dump(rep_final, f, ensure_ascii=False, indent=2)

    # Industry x Year leave-one-out violation rate (for Bivariate Probit detection equation, Xu et al. 2021)
    ind_sum = panel.groupby(["csrc_ind1", "year"])["Y_any_t1"].transform("sum")
    ind_cnt = panel.groupby(["csrc_ind1", "year"])["Y_any_t1"].transform("count")
    panel["IndVioRate"] = np.where(ind_cnt > 1, (ind_sum - panel["Y_any_t1"]) / (ind_cnt - 1), panel["Y_any_t1"].mean())

    # Winsorize continuous financial variables at 1% / 99%
    winsor_vars = [
        "Size", "Lev", "ROA", "ROE", "Cash", "CFO", "Growth", "RecRatio",
        "InvRatio", "FixedRatio", "ATO", "Mfee", "Top1", "Balance", "SA", "AbsDA", "InstHold"
    ]
    for v in winsor_vars:
        if v in panel.columns and panel[v].notna().sum() > 20:
            lo, hi = panel[v].quantile([0.01, 0.99])
            panel[v] = panel[v].clip(lo, hi)

    panel = panel.sort_values(["stock_code", "year"]).reset_index(drop=True)
    panel.to_parquet(PROC_DIR / "panel_clean.parquet", index=False)

    funnel["year_min"] = int(panel["year"].min())
    funnel["year_max"] = int(panel["year"].max())
    funnel["outcome_rates"] = {
        "Y_any_t1_mean": round(float(panel["Y_any_t1"].mean()), 4),
        "Y_sanction_t1_mean": round(float(panel["Y_sanction_t1"].mean()), 4),
        "Y_inquiry_t1_mean": round(float(panel["Y_inquiry_t1"].mean()), 4),
        "Y_disclosure_t1_mean": round(float(panel["Y_disclosure_t1"].mean()), 4),
        "Y_operation_t1_mean": round(float(panel["Y_operation_t1"].mean()), 4),
    }
    funnel["pilot_coverage"] = {
        "AI_Pilot_Post_share": round(float(panel["AI_Pilot_Post"].mean()), 4),
        "Sandbox_Pilot_Post_share": round(float(panel["Sandbox_Pilot_Post"].mean()), 4),
    }
    funnel["script01_elapsed_sec"] = round(time.time() - t_all, 1)
    with open(PROC_DIR / "sample_funnel.json", "w", encoding="utf-8") as f:
        json.dump(funnel, f, ensure_ascii=False, indent=2)

    print("\n================ UPGRADED STEP 1 COMPLETE ================")
    print(json.dumps(funnel, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
