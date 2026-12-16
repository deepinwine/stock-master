# 数据准备与复现实验

[项目首页](../README.md) · [策略规则](strategy.md) · [验证报告](validation.md)

## 1. 固定输入

先在项目根目录按首页安装环境。验证使用 Python 3.12.11、NumPy 2.3.5、pandas 2.3.3、Hikyuu 3.0.3、DuckDB 2.0.1 和 BaoStock 0.9.4。以下命令面向新数据目录。已有数据时先另存，避免覆盖。使用前请核实各数据源的授权和用途限制，原始数据不随仓库分发。

- [A 股日线快照 FREE_DATA_v0](https://github.com/noblechang/a-share-data/releases/tag/FREE_DATA_v0)：取原始日线、前收、风险警示、停复牌、沪深 300 价格指数、行业和日历。仅作学术研究。数据库只读打开，禁用外部访问。
- [中证指数](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300factsheet.pdf)：基准为沪深 300 全收益指数 H00300，市场信号使用价格指数 000300。要求基准逐交易日完整。
- [BaoStock](https://www.baostock.com/)：按周一请求历史沪深 300 名单，每周文件须有 300 个不同代码。拒绝返回未来日期或早于请求日 7 天及以上的快照。脚本可重复运行以补缺；接口修订可能改变结果。
- [Qlib 快照 2026-12-15](https://github.com/chenditc/investment_data/releases/tag/2026-12-15)：仅取成分起止区间。启用 `--fallback` 后，仅在原名单缺失且当天区间恰含 300 只时补入，绝不覆盖有效周。区间日期并非已核实的公告生效时刻。

```bash
mkdir -p data
curl -fL 'https://github.com/noblechang/a-share-data/releases/download/FREE_DATA_v0/ashare_pit.duckdb' -o data/market.duckdb
curl -fL 'https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=H00300&startDate=20100101&endDate=20260924' -o data/tri.json
python -m fishbowl.members
curl -fL 'https://github.com/chenditc/investment_data/releases/download/2026-12-15/qlib_bin.tar.gz' -o data/qlib_bin.tar.gz
tar -xzf data/qlib_bin.tar.gz -C data qlib_bin/instruments/csi300.txt
shasum -a 256 data/market.duckdb data/tri.json data/qlib_bin/instruments/csi300.txt data/qlib_bin.tar.gz
```

本次 SHA-256 如下。若服务端修订文件或重排 JSON，应先核对实际内容，不能将不同输入当作同一次验证。

```text
95601e2f1f5b62595a80e735a52da3a64c7446ebe7f8c984e3394b96f90e4778  data/market.duckdb
c38c946010c0f24d970f277b2192ab1ef72548e9139f3fc2d8c85ffd5fb59819  data/tri.json
78e1f90b5e5a77ce03c680bc1b513437089221c7002fd4b704a1e8e7c2b57096  data/qlib_bin/instruments/csi300.txt
c04323d539e11634b2028660f8b8378cd6b4c4eac675ea12e5abebc0d713fa71  data/qlib_bin.tar.gz
```

成分指纹按交易日升序拼接日期、空格、逗号分隔的有序代码和换行，再取 SHA-256。对照 [补缺清单](validation/manifest.json) 和 [不补缺清单](validation/strict-manifest.json)。这比仅核对成分数量更严格。

## 2. 运行和比对

```bash
python -m pytest -q
ruff check fishbowl tests
python -m fishbowl study --source snapshot --fallback --hku --out outputs/study
python -m fishbowl backtest --source snapshot --hku --start 2010-07-01 --out outputs/strict
python -m fishbowl backtest --source snapshot --hku --start 2023-01-01 --end 2025-12-31 --out outputs/strict-test
python -m fishbowl backtest --source snapshot --fallback --start 2010-07-01 --out outputs/pandas
python -m fishbowl scan --source snapshot --date 2026-09-24 --hku --out outputs/scan
cmp outputs/study/all/daily.csv outputs/pandas/daily.csv
cmp outputs/study/all/orders.csv outputs/pandas/orders.csv
cmp outputs/study/comparison.csv docs/validation/comparison.csv
```

`study` 将完整策略的结果按 development、validation、test、observation、all 分目录保存，所有实验汇总到 `comparison.csv`。区间固定，数据不足时只使用实际交集，少于两天则跳过；在自有数据上应先核对覆盖范围。不同版本或平台如有浮点差异，先比较持仓和成交，再核对净值到分。

| 文件 | 解释 |
| --- | --- |
| manifest.json | 提交、运行环境、数据覆盖、成分指纹和主参数 |
| scan.csv | 通过基础过滤的证券、状态、分项、总分、截面排名、市场上限及空仓入选原因 |
| plans.csv | 有效周度目标、市场上限、目标现金；暂停周见 daily.csv |
| orders.csv | 信号与执行日期、数量、含滑点价格、费用、原因、成交或受阻状态 |
| holdings.csv、daily.csv | 按日持仓、收盘估值、现金、净值、持股数、成交额、暂停标识和基准 |
| closed.csv、attribution.csv | 从建仓至清仓的已实现损益、天数和按首次入场类型汇总的胜率、盈亏比 |
| metrics.csv | 策略与基准指标；收益和回撤使用小数，换手以倍数计 |

单次试验可在本地 `data/params.json` 保存 `{"entry": 70, "hold": 55, "cash": 1000000, "risk": true}`，用 `--config data/params.json` 覆盖 [参数](../fishbowl/selection.py)。`study` 不允许更改区间和配置。不要把调参后的同一区间重新当成未知样本。

## 3. 使用自己的行情

### CSV

用 `--source csv --data data` 读取以下文件。日期统一为 YYYY-MM-DD，代码如 SH600000、SZ000001，布尔量用 0 或 1。为需要分析的日期留足预热日线。

- `calendar.csv`：date,index,benchmark。交易日唯一升序，后两列为价格指数、全收益基准收盘值。
- `bars.csv`：date,code,open,high,low,close,preclose,volume,amount,trading,st。未复权，preclose 是当日可见的除权参考前收；价格单位为元，成交量和金额在全市场使用一致单位。可附 industry、can_buy、can_sell。停牌日 trading=0；缺行也按不可交易处理，请先排查意外断档。
- `members/YYYY-MM-DD.txt`：文件名用该周周一日期，每行一个代码，共 300 个。只用该周已经可知的名单；不能拿未来调样名单向前填充。缺文件暂停调仓，存在但不完整则报错。

### Hikyuu 原生日线

已初始化的 StockManager 可通过 [原生适配器](../fishbowl/native.py) 读取 KData。历史交易状态、风险警示和除权参考价需另行提供。以下示例假设已准备上述 CSV，用本机 Hikyuu 的日线替换 CSV 中的量价列：

```python
import hikyuu as h
from fishbowl.data import build, from_csv
from fishbowl.native import from_hikyuu
from fishbowl.engine import run
from fishbowl.selection import Config
from fishbowl.report import audit, summarize

index, bars, members = from_csv("data")
status = {k: v[["preclose", "trading", "st"]] for k, v in bars.items()}
query = h.Query(h.Datetime(20100101), h.Datetime(20260925),
                ktype=h.Query.DAY, recover_type=h.Query.NO_RECOVER)
inputs = from_hikyuu(h.StockManager.instance(), query, index, members, status)
panel = build(*inputs, hku=h)
result = run(panel, Config(), start="2010-07-01", hku=h)
audit(result)
print(summarize(result))
```

查询区间左闭右开。只接受未复权日线、有效历史证券和匹配的状态记录。请确保本机加载了完整历史市场及退市证券，并检查不同市场的成交额单位。真实快照实验不依赖本机证券库。

`--hku` 调用 Hikyuu MA 计算均线及真实波幅均值，Python 生成组合目标和成交。模拟账户 TradeManager 对照每次成交、费用和公司行为后的现金及股数，不连接券商。批量实验共用 Hikyuu 特征，只对全区间 full 逐笔复核，其余组执行通用审计。这不是两套彼此独立的撮合模型。

## 4. 模拟账户的边界

初始资金 100 万元，现金不计息。佣金双向万三、每笔最低 5 元，卖出另收千一，买卖各向不利方向滑动万五；均为固定研究假设，不是历年真实费率。未模拟过户费、分红税、盘口深度、竞价排队或冲击成本。按开盘估值定量且假设可以在该价格附近成交，不等于可提前精确提交的集合竞价委托。

如无交易方向标志，普通股票用 10%、风险警示股票用 5%、科创板及自 2020-08-24 起的创业板用 20% 宽度近似涨跌停，涨停开盘禁买、跌停开盘禁卖。未覆盖全部制度变更及特殊交易日。停牌按上次收盘估值，缺行也可能造成估值滞后。

除权参考前收变化近似视为分配再投资，按等值换算整数股、差额入现金，不再另计分红。以下为显式换股映射，按新股可交易日转换，零股向下取整；并非完整公司行为库。若新旧证券均持有则合并成本和股数，沿用新证券的风控锚点。

| 日期 | 原证券 → 新证券 | 每股换得新股 |
| --- | --- | ---: |
| 2011-08-31 | [SH600631 → SH600827](https://static.cninfo.com.cn/finalpage/2011-07-29/59741683.PDF)（[新增股份上市日](https://static.cninfo.com.cn/finalpage/2011-08-29/59888838.PDF)） | 0.861 |
| 2013-09-18 | [SZ000527 → SZ000333](https://static.cninfo.com.cn/finalpage/2013-09-12/63073800.PDF) | 0.3447 |
| 2015-01-26 | [SZ000562 → SZ000166](https://static.cninfo.com.cn/finalpage/2015-01-22/1200566718.PDF) | 2.049382716 |
| 2015-06-03 | [SH600832 → SH600637](https://static.cninfo.com.cn/finalpage/2015-05-22/1201045132.PDF)（[后续披露](https://static.cninfo.com.cn/finalpage/2016-05-12/1202317584.PDF)） | 1 / 3.05 |
| 2015-06-08 | [SH601299 → SH601766](https://static.cninfo.com.cn/finalpage/2015-08-29/1201519103.PDF) | 1.10 |
| 2015-12-30 | [SZ000024 → SZ001979](https://static.cninfo.com.cn/finalpage/2015-12-29/1201871229.PDF) | 1.6008 |
| 2025-09-16 | [SH601989 → SH600150](https://static.cninfo.com.cn/finalpage/2025-09-12/1224653312.PDF) | 0.1339 |

## 5. 首批验收用例

| 输入 | 预期 |
| --- | --- |
| 无旧仓，7 只入选，市场上限 10 只 | 目标股票仓位 70%，现金 30% |
| 9 只合格，市场上限 4 只 | 最多持有 4 只 |
| 已有持仓，有效目标为空 | 生成退出意图，在下一交易日尝试清仓 |
| 成分数据源中断 | 报告缺失，不将数据故障解释为空仓 |
| 周五休市，周四是本周最后交易日 | 周四收盘生成信号，下个交易日尝试成交 |
| 10 只旧仓中拟换出的 1 只无法卖出 | 仍占用 1 个名额，不能买入第 11 只 |
| 突破日产生新高 | 突破参照窗口只含此前 20 个交易日 |
| 追加未来行情或未来调样记录 | 既有信号、排名和成交记录不变 |
