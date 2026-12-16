# FishBowl · 鱼盆趋势轮动

用 Python 和 [Hikyuu](https://github.com/fasiondog/hikyuu) 研究沪深 300 个股趋势。每周最后一个交易日收盘后选股，次日开盘模拟成交。上限 10 只，单股目标为净值的 10%，不够 10 只时保留现金。日线扫描、周度调仓、风险退出共用一套指标和候选规则。

**v1.0.0 验证结论：策略未通过收益检验。** 在补齐缺周名单的研究样本中，2010-07-01 至 2026-09-24 累计收益为 −55.65%，沪深 300 全收益指数为 +150.76%。2023—2025 年样本外收益为 −7.88%。缺周不补、取消交易成本两种对照也都亏损。项目用于复现研究，不连接券商。

[完整验证报告](docs/validation.md) · [策略规则](docs/strategy.md) · [数据与复现](docs/research.md) · [版本记录](CHANGELOG.md)

![策略与沪深 300 全收益指数的年末净值对照](docs/validation/nav.svg)

## 快速开始

建议使用 Python 3.12。以下命令在 macOS 或 Linux 终端执行。合成示例无需下载行情，输出不代表真实收益。

```bash
git clone https://github.com/deepinwine/fishbowl-hikyuu.git
cd fishbowl-hikyuu
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hku,data,test]'
python -m pytest -q
python -m fishbowl backtest --source demo --hku
python -m fishbowl scan --source demo
```

若平台没有合适的 Hikyuu 安装包，改装 `python -m pip install -e '.[data,test]'` 并去掉 `--hku`。此时使用 pandas 均线，跳过 Hikyuu 专项测试和模拟账户对账。

## 真实数据与开发入口

按 [数据说明](docs/research.md) 准备本地快照后执行：

```bash
python -m fishbowl scan --source snapshot --date 2026-09-24 --hku --out outputs/scan
python -m fishbowl backtest --source snapshot --start 2010-07-01 --hku --out outputs/strict
python -m fishbowl study --source snapshot --fallback --hku --out outputs/study
```

- `scan`：指定日期的截面排名。以空仓为起点标出新仓候选，排名第一不一定入选。非调仓日的扫描只作观察。
- `backtest`：单次模拟，默认缺周暂停调仓。可用 `--variant` 选择版本、`--config` 指定 JSON 参数文件、`--out` 隔离结果。
- `study`：按固定区间和参数跑对照实验。报告主表显式启用 `--fallback`，用第二来源补齐缺失名单。
- 代码入口：[单股特征](fishbowl/signals.py)、[截面评分](fishbowl/selection.py)、[撮合](fishbowl/engine.py)、[Hikyuu 数据](fishbowl/native.py)、[模拟账户](fishbowl/ledger.py)、[统计](fishbowl/report.py)。

仓库只收录代码、测试、文档和汇总结果。请勿提交行情、账户信息、持仓明细或密钥。
