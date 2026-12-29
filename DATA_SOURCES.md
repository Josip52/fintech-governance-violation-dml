# 数据来源与复现获取说明（Data Sources & Provenance）

本研究《金融科技应用、内部治理与企业违规风险——基于年报文本挖掘与双重机器学习的证据》所使用的全部实证数据均来自中国资本市场公开披露信息与政府官方公开批复名单，**不涉及商业受限数据库的再分发或任何个人隐私数据**。

出于仓库体积控制与合规原则，本仓库**不直接托管原始抓取数据与年报全文缓存（`data/` 目录）**；所有数据均可通过本仓库 [`code/01_fetch_and_clean_data.py`](code/01_fetch_and_clean_data.py) 与 [`code/02_build_fintech_text_index.py`](code/02_build_fintech_text_index.py) 从下述公开源头自动重建。

---

## 一、公开数据源与接口明细

| 数据类别 | 覆盖时间窗 | 数据来源平台 | 具体接口 / 数据表 / 文献依据 | 对应脚本 |
| :--- | :---: | :--- | :--- | :--- |
| **上市公司基本工商与办公/注册地址** | 2012—2025 | 东方财富公开数据中心 | `https://datacenter-web.eastmoney.com/api/data/v1/get`<br>表名：`RPT_F10_BASIC_ORGINFO`（含 `REG_ADDRESS`、`ADDRESS`，用于精确映射地级市） | `code/01_fetch_and_clean_data.py` |
| **上市公司财务报表**（资产负债表、利润表、现金流量表） | 2012—2025 | 东方财富公开数据中心 | `https://datacenter-web.eastmoney.com/api/data/v1/get`<br>表名：`RPT_DMSK_FN_BALANCE`、`RPT_DMSK_FN_INCOME`、`RPT_DMSK_FN_CASHFLOW` | `code/01_fetch_and_clean_data.py` |
| **前十大股东与机构投资者持股** | 2012—2025 | 东方财富公开数据中心 | `https://datacenter-web.eastmoney.com/api/data/v1/get`<br>表名：`RPT_F10_EH_HOLDERS` | `code/01_fetch_and_clean_data.py` |
| **正式年度报告 PDF 文本** | 2012—2025 | 巨潮资讯网（CNINFO）<br>东方财富公告中心 | 巨潮公告检索：`http://www.cninfo.com.cn/new/hisAnnouncement/query`（文件托管于 `https://static.cninfo.com.cn/`）<br>东方财富公告：`https://np-anotice-stock.eastmoney.com/api/security/ann`（文件托管于 `https://pdf.dfcfw.com/`） | `code/01_fetch_and_clean_data.py`<br>`code/02_build_fintech_text_index.py` |
| **正式监管违规处分档案** | 2013—2026（匹配滞后一期 $Y_{i,t+1}$） | 东方财富 F10 违规处理公开库 | `https://emweb.securities.eastmoney.com/PC_HSF10/CompanyBigNews/PageAjax?code={sym}`（`wgcl` 模块） | `code/01_fetch_and_clean_data.py` |
| **沪深交易所《年报问询函》** | 2013—2026（匹配滞后一期 $Y_{i,t+1}$） | 巨潮资讯网（CNINFO）全市场公告检索 | `http://www.cninfo.com.cn/new/hisAnnouncement/query`（关键词 `年报问询函`，覆盖沪深 A 股并按公司—年度去重） | `code/01_fetch_and_clean_data.py` |
| **国家新一代人工智能创新发展试验区名单** | 2019—2022（分批批复） | 中华人民共和国科学技术部官方批复文件 | 覆盖 18 个地级市及 1 个县级试验区（2019：北京、上海、天津、深圳、杭州、合肥、德清；2020：重庆、成都、西安、济南、广州、武汉；2021：苏州、长沙、郑州、沈阳、哈尔滨；2022：南京） | `code/01_fetch_and_clean_data.py` |
| **央行金融科技创新监管试点（监管沙盒）名单** | 2019—2022（分批落地） | 中国人民银行官方公告 | 覆盖 36 个试点城市/新区（2019：北京；2020：上海、重庆、深圳、雄安、杭州、苏州、成都、广州；2021：南京、济南、武汉等 18 城；2022：太原、石家庄等 9 城） | `code/01_fetch_and_clean_data.py` |

---

## 二、文本指标词典与变量构造依据

1. **金融科技应用五维词典（76 个核心关键词）**
   - 沿用吴非、胡慧芷、林慧妍、任晓怡（2021）《企业数字化转型与资本市场表现——来自股票流动性的经验证据》（《管理世界》第 7 期，图 1，第 134 页）构建的 5 大维度（人工智能 AI、大数据 BD、云计算 CC、区块链 BC、数字技术应用 ADT）共 76 个特征词。
   - 在词频统计前采用否定词过滤规则（排除关键词前 4 字内出现“未、无、没、不、非、暂无、尚未、并非、并未、没有、不再”等否定表述），并按年报章节结构区分管理层讨论与分析（MD&A，剔除风险提示子节）与风险因素/非实质章节。
2. **操纵性应计盈余管理（$|DA|$）**
   - 基于全市场 2012—2025 年沪深 A 股非金融上市公司总体（63,796 条观测、5,132 家公司），按行业—年度截面估计修正琼斯模型（Dechow et al., 1995）。
3. **高维年报叙事控制变量**
   - 对遮蔽金融科技词库后的年报文本构建 TF-IDF + TruncatedSVD（20 维，含折内无泄漏拟合对照）特征，用于控制年报整体披露语境混杂。

---

## 三、样本构造漏斗概览

- **原始财报池**：69,832 条公司—年度观测（5,621 家公司，2012—2025 年）。
- **全市场非金融总体**：限定沪深 A 股、剔除金融业及资不抵债/异常观测后，保留 63,796 条观测（5,132 家公司）。
- **分层抽样与年报匹配**：按证监会行业 × 上市板块分层随机抽取 450 家存续 $\ge 4$ 年公司（固定随机种子 `seed = 42`），剔除上市前追溯财报年份（`year < 上市年份`）后剩余 4,343 条上市年份观测；匹配并解析正式年报 PDF（剔除未检索到的 15 份及损坏/不足 5,000 字的 27 份），最终形成 **446 家公司、4,301 条公司—年度观测**的实证面板（年报匹配率 99.03%）。

---

## 四、从公开源头复现数据与全流程

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 一键抓取公开接口、清洗面板、构建文本指数并复现全部表与图
python code/00_master.py
```

> **提示**：由于公开接口（巨潮资讯网与东方财富）存在速率限制，`01_fetch_and_clean_data.py` 内置了礼貌限速、断点续传与本地 `data/raw/` 分块缓存机制；首次从零完整抓取并解析约 4,300 份年报 PDF 耗时较长，建议保持网络稳定。所有已生成的实证结果表与出版级图表已保存在本仓库 [`outputs/`](outputs/) 目录中，可直接查阅。
