# Stock Master v3.8 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 根据 [已确认规格](../specs/2026-12-17-stock-master-v3-8-design.md) 分开验证选股、换池和切换的贡献。

**架构：** 输入审计和历史模拟分开。排序与诊断共享候选表，交易与相对评价共享日净值，不改变旧引擎。

**技术栈：** Python 3.12、pandas、LightGBM、DuckDB、Hikyuu、pytest。

---

### 任务 1：前瞻数据与冻结输入

- [x] 在 tests/test_audit38.py 写入换股前后边界、未知缺口、指纹漂移测试，运行 `python -m pytest -q tests/test_audit38.py` 确认缺模块。
- [x] 新建 fishbowl/audit38.py，调用 inventory、inspect_extra、audit_actions，对比 docs/v37 的指纹和覆盖；按公告核对两券 18 个股日，逐阶段统计、比对股本和重复分红、标出阻断项。只读，不生成替代价格。
- [x] 复跑测试、检查真实审计输出后提交 `feat(数据): 复核冻结输入与换股缺口（任务 1）`。

```python
from fishbowl.audit38 import stage
assert stage("2026-10-29") == "listed"
```

### 任务 2：同池选股与诊断

- [x] 新建 tests/test_factors38.py，先运行 `python -m pytest -q tests/test_factors38.py` 确认缺接口。覆盖行业并列、缺失、未来标签、兑现期、三等分。
- [x] 新建 fishbowl/factors38.py（同池 E、four、blend；复用 ranked 和 with_filings）、fishbowl/diagnostics38.py（含单因子、前十、前五分之一、分档和分期）。用全体合格股切市值档；不按未来可交易性删行。
- [x] 同命令通过后提交 `feat(选股): 比较行业四因子与同池融合排序（任务 2）`。

```python
import pandas as pd
from fishbowl.factors38 import percentile
assert percentile(pd.Series([2, 2, 3]),pd.Series([1,1,1])).tolist()==[.25,.25,1]
```

### 任务 3：账户与对照

- [x] 新建 tests/test_v38.py，运行 `python -m pytest -q tests/test_v38.py` 先验证缺接口，覆盖信号时序、同池比较、零跟踪误差、基线、四项判定。
- [x] 新建 fishbowl/v38.py 和 fishbowl/relative38.py；使用 v3.simulate、v32.fresh、原 E 和 F，标准和双倍成本各 24 组，输出历史、现金、年度、观察、888 个起点与本地净值。相对 E、全收益、换池与切换分开。
- [x] 同命令通过，提交 `feat(回测): 验证选股增益和攻防账户（任务 3）`。复核规格与质量后运行下列命令，预期通过 v3.6 两条基线。

```bash
python -m fishbowl.v38 --data data --reports data/annual --weights data/stock.db --out outputs/v38 --hku
```

### 任务 4：复核与交付

- [x] 从净值复算全部三项指标，单独核验正差判定、前十配对、标签截止、旧基准和观察期。运行下列命令，要求全部成功。
- [x] 整理 docs/v3.8.md、docs/v38/ 的汇总与指纹，更新 README.md、CHANGELOG.md；核对链接、字节与隐私。提交 `docs(研究): 发布选股超额验证报告（任务 4）`，仅推送研究分支并核对远端提交。

```bash
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git push -u origin codex/stock-master-v3-8
```
