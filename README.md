# Stock Master · A 股选股研究

用 Python 和 [Hikyuu](https://github.com/fasiondog/hikyuu) 比较多种选股、仓位和退出规则。v3 比较五个历史股票池，统一在月末选股，下一交易日开盘模拟成交。早期版本使用沪深 300，每周检查，最多持有 10 只。项目原名 FishBowl，保留历史策略、Python 模块名和默认 v1 参数，方便复验旧结果。

## v4.0 研究分支

[验证报告](docs/v4.0.md) · [12 组回测](docs/v40/comparison.csv) · [三年滚动窗口](docs/v40/origins.csv) · [数据核验](docs/v40/audit40.json)

**0/12 通过四项验收。** 以 v3.1 为基准，在两个股票池中各比较 6 种方案，保留防御策略，每年按此前三年的表现重选攻防规则。2020—2025 年从现金起步，按标准成本计算，中证 800 原版的扣费年化最高（18.00%），仍低于 20% 的目标。夏普 1.283、最大回撤 12.69%，均达到原门槛。

在 1,800 只股票池中，原版和三因子组合的扣费年化分别为 16.61% 和 11.01%。分析师预期仅作数据核验，未用于选股。规则冻结后的完整前瞻月份为 0，默认策略不变。

## v3.9 研究分支

[验证报告](docs/v3.9.md) · [28 组回测](docs/v39/comparison.csv) · [分期结果](docs/v39/grid.csv) · [三年滚动窗口](docs/v39/origins.csv) · [数据核验](docs/v39/audit39.json)

**0/28 通过四项验收。** 主比较采用沪深 300 四因子纯进攻策略，2020—2025 年从同一日期以现金起步。等权配置下，每个行业最多入选 2 只股票的限制使扣费年化从 10.82% 降至 10.45%。

保留行业限额，改用逆波动加权后，扣费年化升至 13.86%。再以 12% 为组合目标波动率控制仓位，年化降至 11.95%，最大回撤从 19.23% 降至 14.20%。规则冻结后的完整前瞻月份为 0，默认策略不变。

## v3.8 研究分支

[验证报告](docs/v3.8.md) · [24 组回测](docs/v38/comparison.csv) · [相对收益](docs/v38/relative.csv) · [前十选股诊断](docs/v38/diagnostic_periods.csv) · [数据核验](docs/v38/audit38.json)

**0/24 通过四项验收。** 在预先指定的中证 800 主比较中，2020—2025 年从现金起步，等权融合的扣费年化低于原排序 E：纯进攻为 12.25% 对 12.58%，攻防切换为 13.39% 对 15.97%。

纯进攻时，只有沪深 300 池的四因子等权和等权融合在验证期、测试期、全期和独立现金起点下的扣费年化都高于同池 E。两组均未达到绝对目标。规则冻结后的完整前瞻月份为 0，默认策略不变。

## v3.7 研究分支

[验证报告](docs/v3.7.md) · [12 组回测](docs/v37/comparison.csv) · [共同机会](docs/v37/paired.csv) · [逐次切换](docs/v37/events.csv) · [前瞻增量核验](docs/v37/coverage_days.csv)

**0/12 通过四项验收。** 2020—2025 年同起点现金账户中，原信号一次进攻年化最高（15.97%）；原信号分批控波夏普最高（1.228），年化 15.05%，最大回撤 10.91%。验证期和全期均无一组达标。已核对至 2026-12-17 的增量数据，冻结后的完整前瞻月份为 0，默认策略不变。

## v3.6 研究分支

[完整验证报告](docs/v3.6.md) · [八组对照](docs/v36/comparison.csv) · [逐次损益](docs/v36/events.csv) · [切换方向汇总](docs/v36/directions.csv) · [数据缺口](docs/v36/coverage.json)

**两档均未通过验收。** 2020—2025 年同起点下，原仓位市场切换年化 15.97%、夏普 1.126、最大回撤 12.46%。转防御后有 7/8 次优于继续进攻，转进攻仅 4/8 次优于继续防御。两档年度二选一连续六年都选防御。保留 v3.1 收益基准和 v3.2 风控基准，冻结后的前瞻验证尚未开始。

## v3.5 研究分支

[完整验证报告](docs/v3.5.md) · [12 组回测](docs/v35/grid.csv) · [前十分期诊断](docs/v35/periods.csv) · [年报覆盖](docs/v35/coverage.csv) · [年度选型](docs/v35/selection.csv)

**未通过验收。** 2020—2025 年逐年重选账户扣费年化 9.58%、夏普 0.838、最大回撤 22.81%。同样从现金起步，固定控波动防御为 11.56%、1.019、10.55%。加入下行损失预测的四组配对均优于只预测收益，但没有一种排序能在三个阶段持续选出优于第 11 名至前 20% 的前十股票。保留默认策略。

## v3.4 研究分支

[完整验证报告](docs/v3.4.md) · [21 组回测](docs/v34/grid.csv) · [前十选股诊断](docs/v34/diagnostics.csv) · [仓位信号](docs/v34/signals.csv) · [三年起点](docs/v34/origins.csv)

**未通过验收。** 2020—2025 年逐年重选账户从现金起步，扣费年化 12.76%、夏普 1.099、最大回撤 11.44%，年化未达 20%。接续旧仓后年化 7.96%、夏普 0.783、最大回撤 12.31%。2023—2025 年有 6 组固定规则达标，但 2020—2022 年验证期和 2017—2025 年全期均无一达标。保留默认策略。

## v3.3 研究分支

[完整验证报告](docs/v3.3.md) · [十组策略](docs/v33/grid.csv) · [行业排名诊断](docs/v33/diagnostics.csv) · [月度归因](docs/v33/attribution.csv) · [三年起点](docs/v33/origins.csv)

**未通过验收。** 2020—2025 年逐年重选账户扣费年化 11.06%、夏普 0.838、最大回撤 22.02%，仅夏普过线。2017—2025 年，全池排名与行业动量按 70% / 30% 混合后，纯进攻年化从 4.80% 提至 9.85%，但攻防切换年化从 8.69% 降至 5.44%。重选账户 37 个三年现金起点均未同时满足三项目标。保留默认策略。

![行业动量在强弱信号后的月均收益差](docs/v33/effect.svg)

## v3.2 研究分支

[完整验证报告](docs/v3.2.md) · [16 组实验](docs/v32/grid.csv) · [双倍成本](docs/v32/stress.csv) · [37 个起点](docs/v32/origins.csv)

**未通过验收。** 2020—2025 年逐年重选账户从现金起步，扣费年化 15.87%、夏普 1.245、最大回撤 11.43%。接续旧仓后为 13.45%、1.058、15.65%。2017—2025 年 16 组固定配置无一同时达到年化 ≥20%、夏普 ≥0.8、回撤 ≤15%。三年现金起步复验中，重选与原切换均仅 7/37 个窗口达标，且集中在相同月份。

![37 个不同现金起点的三年年化与回撤](docs/v32/origins.svg)

## v3.1 研究分支

[完整验证报告](docs/v3.1.md) · [十组月末策略](docs/v31/grid.csv) · [逐年选型](docs/v31/selection.csv) · [初始持仓对照](docs/v31/starts.csv)

**未通过三项验收目标。** 2020—2025 年仅用此前三年表现逐年重选，现金起步的账户扣费年化 18.00%、夏普 1.283、最大回撤 12.69%。接续原持仓后为 15.04%、1.075、16.40%。2017—2025 年十组固定规则均未同时达到年化 ≥20%、夏普 ≥0.8、最大回撤 ≤15%。保留弱市空仓与年报增强对照，不修改默认策略。

![2020—2025 年逐年重选与冻结账户、沪深 300 全收益的净值对照](docs/v31/nav.svg)

## v3.0 研究分支

[完整验证报告](docs/v3.md) · [160 组实验](docs/v3/grid.csv) · [年度选型](docs/v3/selection.csv) · [成本与基准](docs/v3/comparison.csv) · [同预算对照](docs/v3/controls.csv)

**没有组合在 2017—2025 年同时达到扣费年化 20%、夏普 0.8、最大回撤不超过 15%。** 全期年化最高 10.08%。夏普最高的 1,800 只股票池防御预测组持有上限 30 只，年化 9.61%、夏普 0.804、回撤 17.66%。2023—2025 年有两组事后达标，但只用此前三年业绩逐年重选的账户在 2020—2025 年年化仅 3.39%，回撤 29.62%。

![三年和九年的风险收益对照](docs/v3/frontier.svg)

## v2.2 研究分支

[完整验证报告](docs/v2.2.md) · [48 组趋势策略](docs/v22/fishbowl/envelope.csv) · [24 组独立选股](docs/v22/independent/envelope.csv) · [逐年滚动结果](docs/v22/independent/v22-annual.csv)

**未达到三项目标。** 2010-07-01 至 2026-09-24，在扣费夏普 ≥ 0.8、最大回撤 ≤ 15% 的 3 组中，年化最高为 7.31%，低于 20%。这是事后统计。开发期选出的非鱼盆防御组合全期年化 5.37%、夏普 0.802、回撤 12.00%；每年用前五年重选规则的组合在 2019—2025 年回撤 19.31%。均不作为实盘推荐。

![72 组扣费复合年化与最大回撤](docs/v22/frontier.svg)

## v2.1 研究分支

[完整验证报告](docs/v2.1.md) · [36 组开发实验](docs/v21/development.csv) · [分期业绩](docs/v21/comparison.csv) · [配对差与区间](docs/v21/effects.csv)

2010-07-01 至 2026-09-24，冻结组合 `quality_wide_biweekly_vol8` 保留鱼盆趋势与质量排序，双周调仓，使用中长期趋势和 8% 波动预算。相对 v2 保护组，扣费夏普由 0.064 升至 0.534，最大回撤从 35.72% 收窄至 18.64%。平均仓位 36.19%，年化 4.21%，低于沪深 300 全收益指数的 5.83%。通过 25% 历史回撤筛选，不是实盘回撤保证。仅用于研究。

![鱼盆 v2.1 与 v2、指数的回撤比较](docs/v21/drawdown.svg)

安装后用 `python -m fishbowl optimize --source demo` 检查流程；合成数据不用于判断收益。

## v2.0 研究分支

[完整 v2 研究报告](docs/v2.md) · [夏普及回撤对比](docs/v2/comparison.csv) · [配对差值与区间](docs/v2/effects.csv)

用鱼盆判定趋势，独立比较两套个股排序、三种续持方式及市场择时开关。2010-07-01 至 2026-09-24，开择时的放宽续持与 20 日保护组扣费夏普分别为 0.040 和 0.064，最大回撤分别为 −38.48% 和 −35.72%。两组累计收益仍为负，夏普差不足以确认哪组稳定胜出。该分支用于研究，主线及 v1 标签不变。

![各项策略变化对扣费夏普的影响](docs/v2/sharpe.svg)

安装后可运行 `python -m fishbowl research --source demo` 检查流程。真实数据按 [复现说明](docs/v2.md) 运行，原有命令默认使用 v1。

## v1 历史基线

**v1.0.0 验证结论：策略未通过收益检验。** 在补齐缺周名单的研究样本中，2010-07-01 至 2026-09-24 累计收益为 −55.65%，沪深 300 全收益指数为 +150.76%。2023—2025 年样本外收益为 −7.88%。缺周不补、取消交易成本两种对照也都亏损。项目用于复现研究，不连接券商。

[完整验证报告](docs/validation.md) · [策略规则](docs/strategy.md) · [数据与复现](docs/research.md) · [版本记录](CHANGELOG.md)

![策略与沪深 300 全收益指数的年末净值对照](docs/validation/nav.svg)

## 快速开始

建议使用 Python 3.12。以下命令在 macOS 或 Linux 终端执行。合成示例无需下载行情，输出不代表真实收益。

```bash
git clone --branch codex/stock-master-v3-3 https://github.com/deepinwine/stock-master.git
cd stock-master
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hku,data,test,research]'
python -m pytest -q
python -m fishbowl backtest --source demo --hku
python -m fishbowl scan --source demo
```

若平台没有合适的 Hikyuu 安装包，改装 `python -m pip install -e '.[data,test,research]'` 并去掉 `--hku`。此时使用 pandas 均线，跳过 Hikyuu 专项测试和模拟账户对账。

## 真实数据与开发入口

按 [数据说明](docs/research.md) 准备本地快照后执行：

```bash
python -m fishbowl scan --source snapshot --date 2026-09-24 --hku --out outputs/scan
python -m fishbowl backtest --source snapshot --start 2010-07-01 --hku --out outputs/strict
python -m fishbowl study --source snapshot --fallback --hku --out outputs/study
```

- `python -m fishbowl.v33`：行业内选股、行业动量、攻防贡献和 8 月独立起步观察，见 [运行命令](docs/v3.3.md)。
- `python -m fishbowl.v32`：市场宽度、排名缓冲、40 日续持和独立起点复验，见[数据与运行命令](docs/v3.2.md)。
- `python -m fishbowl.filings` 和 `python -m fishbowl.v31`：缓存年报、比较攻防切换和弱市仓位，见 [数据与复验步骤](docs/v3.1.md)。
- `python -m fishbowl.v3`：月末跨池选股、LightGBM 训练、固定配置与滚动前向验证。需额外提供 Hikyuu 权息快照，见[复现命令](docs/v3.md)。
- `scan`：指定日期的截面排名。以空仓为起点标出新仓候选，排名第一不一定入选。非调仓日的扫描只作观察。
- `backtest`：单次模拟，默认缺周暂停调仓。可用 `--variant` 选择版本、`--config` 指定 JSON 参数文件、`--out` 隔离结果。
- `forward` / `compare`：v2.2 趋势组与独立选股组。需要两份额外指数，见[复现命令](docs/v2.2.md)；固定分段、滚动训练和压力检验共用[前向验证](fishbowl/forward.py)。
- `optimize`：v2.1 开发期回撤约束选型、冻结复验、逐项对照和双倍成本压力测试。
- `research`：v2 固定交叉实验、纯指数择时、成本压力、配对夏普差及交互分析。
- `study`：按固定区间和参数跑对照实验。报告主表显式启用 `--fallback`，用第二来源补齐缺失名单。
- 代码入口：[单股特征](fishbowl/signals.py)、[截面评分](fishbowl/selection.py)、[撮合](fishbowl/engine.py)、[Hikyuu 数据](fishbowl/native.py)、[模拟账户](fishbowl/ledger.py)、[统计](fishbowl/report.py)。

仓库只收录代码、测试、文档和汇总结果。请勿提交行情、账户信息、持仓明细或密钥。
