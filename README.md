# 金融科技应用、内部治理与企业违规风险——基于年报文本挖掘与双重机器学习的证据

本仓库为论文《金融科技应用、内部治理与企业违规风险——基于年报文本挖掘与双重机器学习的证据》的公开复现代码、数据来源说明、实证图表与论文终稿合集。全部实证表格、统计量与图表均由 Python 脚本自动化生成。

## 一、仓库目录结构

```text
.
├── README.md                              # 项目总览、复现指南与表图—脚本映射
├── DATA_SOURCES.md                        # 详细公开数据来源、接口清单与样本构造说明（不托管原始数据文件）
├── requirements.txt                       # Python 运行环境依赖
├── code/
│   ├── 00_master.py                       # 一键清零重跑主控脚本
│   ├── dml_utils.py                       # 共享特征工程、DoubleML PLR/PLIV、Anderson-Rubin CI 与传统基准函数
│   ├── 01_fetch_and_clean_data.py         # 公开接口数据抓取、财务/治理/监管/问询清洗、样本漏斗与代表性校验
│   ├── 02_build_fintech_text_index.py     # 年报五维词典、分章节切分、时变四大审计提取与效度审计、TF-IDF+SVD
│   ├── 03_doubleml_baseline.py            # 描述统计（表3-1）、基准 DoubleML 与传统对照（表3-2）
│   ├── 04_mechanism_heterogeneity.py      # 两步法机制检验（表3-3）、双变量 Probit、异质性与 CATE（表3-4）
│   ├── 05_robustness_pliv.py              # 工具变量 PLIV、城市聚类交错 DID/Stacked DID/事件研究与多维稳健性（表3-5、3-6）
│   ├── 06_export_tables_figures.py        # 自动导出三线表（CSV/MD/TeX）与出版级图表（PDF/SVG/600-DPI PNG）
│   ├── 07_compile_docx_pdf.py             # 论文 Markdown 自动排版编译为 Word/PDF 脚本
│   └── 08_p1_diagnostics.py               # P1 补充诊断脚本（CRE、滞后 SVD、纯时变内控、SA 控制成立年限、安慰剂与 MDE）
├── outputs/
│   ├── tables/                            # 自动导出的全部实证表（CSV/Markdown/LaTeX）与结构化结果
│   └── figures/                           # 自动导出的全部出版级图表（PDF/SVG/600-DPI PNG）
└── paper/
    ├── manuscript.md                      # 论文终稿（Markdown）
    ├── manuscript.docx                    # 论文终稿（Word）
    ├── manuscript.pdf                     # 论文终稿（PDF）
    └── sections/                          # 分章节 Markdown 稿件
```

## 二、数据来源与公开可获得性声明

本文全部数据均来自公开市场披露与官方公开数据接口，不涉及商业受限数据库再分发或个人隐私信息。为控制仓库体积并遵循合规规范，**本仓库仅提供公开数据来源说明与自动化获取脚本，不包含原始及中间 `.parquet` 数据文件**。完整接口清单、字段口径与样本筛选漏斗详见 [**DATA_SOURCES.md**](DATA_SOURCES.md)：

1. **财务与公司治理基础数据**：东方财富公开数据中心接口（2012—2025 年沪深 A 股非金融上市公司财报、前十大股东、基本工商与注册/办公地址信息）。
2. **正式年度报告 PDF 文本**：巨潮资讯网（CNINFO）与东方财富公告中心公开披露的 2012—2025 年年度报告正式 PDF 文件。
3. **监管处分与交易所问询记录**：东方财富 F10 违规处理公开档案与巨潮资讯网全市场《年报问询函》公告（覆盖 2013—2026 年，匹配滞后一期 $Y_{i,t+1}$）。
4. **外生城市政策试点名单**：科技部国家新一代人工智能创新发展试验区（2019—2022 年分批批复）与中国人民银行金融科技创新监管试点（监管沙盒，2019—2022 年分批落地）官方公开批复城市名单。

## 三、论文阅读

- 在线阅读 Markdown 终稿：[`paper/manuscript.md`](paper/manuscript.md)
- 下载排版版终稿：[`paper/manuscript.pdf`](paper/manuscript.pdf) / [`paper/manuscript.docx`](paper/manuscript.docx)

## 四、运行环境与一键复现

- **运行环境**：Python 3.11+，安装依赖：
  ```bash
  pip install -r requirements.txt
  ```
- **固定随机种子**：全部抽样、交叉拟合、Bootstrap 与随机森林均固定 `seed = 42`。
- **一键复现命令**（自动抓取公开接口、重建 `data/` 并重新生成全部实证表图）：
  ```bash
  python code/00_master.py
  ```

## 五、表图—脚本映射

| 正文表/图编号 | 对应生成脚本 | 输出文件 |
| :--- | :--- | :--- |
| 表 2-1、样本筛选漏斗 | `code/01_fetch_and_clean_data.py` | 运行时生成 `data/processed/sample_funnel.json`、`sample_representativeness_final.json` |
| 表 3-1（描述统计） | `code/03_doubleml_baseline.py`、`code/06_export_tables_figures.py` | `outputs/tables/Table1_descriptive_stats.{csv,md,tex}` |
| 图 3-1（年度趋势） | `code/06_export_tables_figures.py` | `outputs/figures/fig1_fintech_violation_trends.{png,pdf,svg}` |
| 表 3-2、图 3-2（基准回归与消融） | `code/03_doubleml_baseline.py`、`code/06_export_tables_figures.py` | `outputs/tables/Table2_baseline_dml_twfe.{csv,md,tex}`、`fig2_baseline_coef_comparison.*` |
| 表 3-3、图 3-3（两步法机制与双变量 Probit） | `code/04_mechanism_heterogeneity.py`、`code/06_export_tables_figures.py` | `outputs/tables/Table3_mechanisms.*`、`Table3b_*`、`Table4c_*`、`fig3_mechanism_comparison.*` |
| 表 3-4、图 3-4（异质性、BLP 与 CATE） | `code/04_mechanism_heterogeneity.py`、`code/06_export_tables_figures.py` | `outputs/tables/Table4_heterogeneity_cate.*`、`Table4b_cate_blp.csv`、`fig4_heterogeneity_cate.*` |
| 表 3-5、图 3-5（PLIV 与城市政策交错 DID/事件研究） | `code/05_robustness_pliv.py`、`code/06_export_tables_figures.py` | `outputs/tables/Table5a_*`、`Table5c_*`、`Table5d_*`、`fig6_biprobit_policy_did.*` |
| 表 3-6（多维稳健性与安慰剂汇总） | `code/05_robustness_pliv.py`、`code/08_p1_diagnostics.py`、`code/06_export_tables_figures.py` | `outputs/tables/Table5b_robustness_results.csv`、`p1_supplemental_diagnostics.json`（另附补充图 `fig5_robustness_pliv.*`） |
