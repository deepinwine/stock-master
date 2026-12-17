# Stock Master v3.6 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 按 [规格](../specs/2026-12-17-stock-master-v3-6-design.md) 比较八个账户，逐次重放不切换情形，分清历史验收和未见样本。

**架构：** 新增 counterfactual.py，沿 v3.simulate 从现金重放到下一信号；v36.py 用同一套信号和账户完成选型、对照、验收和导出。coverage36.py 只读输入，不影响决策。复用历史数据和 Hikyuu 账本，不改变原版引擎。

**技术栈：** Python 3.12、pandas、LightGBM、DuckDB、Hikyuu、pytest。

---

### 任务 1：逐次切换

- [x] 新建 tests/test_counterfactual.py，运行 `python -m pytest tests/test_counterfactual.py -q` 确认缺少重放功能。用三个月信号验证首次建仓排除、原方向换新股票、期末缺月，以及成交成本。
- [x] 新建 fishbowl/counterfactual.py。以信号收盘为基点，从原账户起点回放，核对成交、持仓、现金。只计之后实际成交的税费与滑点，分别计算两侧净值路径、回撤与差额。

```python
import pandas as pd
nav = pd.Series([100, 90, 110])
assert round((nav / nav.cummax() - 1).min(), 5) == -.10
assert round(nav.iloc[-1] / nav.iloc[0] - 1, 5) == .10
```

- [x] 重跑同一测试要求全绿，提交 `feat(归因): 增加逐月同账户切换重放`。

### 任务 2：两档各四组

- [x] 新建 tests/test_v36.py。运行 `python -m pytest tests/test_v36.py -q` 确认缺少组合构建。验证同档候选、信号月份、年度滞后以及四项验收。
- [x] 创建 fishbowl/v36.py，调用 ranked、plan、scaled、choose。2017 年起复验六组旧账户，2020 年起八组均现金起步。年度规则仅当年首个月末变化，另跑接续旧仓。两档各自判断，不重选压力测试规则。

```python
from fishbowl.v32 import ORIGINS
from fishbowl.forward import meets
assert len(ORIGINS) * 8 == 296
assert not meets(dict(cagr=.1999999, sharpe=.8, max_dd=-.15))
```

- [x] 复跑测试及 tests/test_counterfactual.py 通过，提交 `feat(策略): 比较两档八组选择机制`。

### 任务 3：审计与回测入口

- [x] 新建 tests/test_coverage36.py，运行 `python -m pytest tests/test_coverage36.py -q` 确认缺少审计模块。检查末条事件不能证明覆盖期、旧样本不满足冻结后条件。
- [x] 创建 fishbowl/coverage36.py，读取 DuckDB、权息库、历史成分、指数、年报，生成日期和指纹；在 fishbowl/v36.py 接入命令行、基准、清单和 2026 年独立观察。输出目录非空时拒绝覆盖。

```python
from pathlib import Path
from fishbowl.v3 import digest
assert len(digest(Path("docs/v34/grid.csv"))) == 64
```

- [x] 复跑上述测试及 `python -m pytest -q`，全绿后提交 `feat(验证): 审计输入并接入 v3.6 回测`，检查规格和实现。

### 任务 4：复验与报告

- [ ] 按仓库数据布局运行下列命令，对照旧版基准和双倍费用，独立重算主账户指标、逐月损益、296 个起点和两档验收。

```bash
python -m fishbowl.v36 --data data --weights data/stock.db --reports data/annual --out outputs/v36 --hku
python -m pytest -q
ruff check fishbowl tests
```

- [ ] 新建 docs/v3.6.md 和 docs/v36/ 下汇总表、清单，更新 README.md、CHANGELOG.md。记录完整结果和前瞻缺口。检查链接、隐私与 `git diff --cached --check`，提交 `docs(验证): 发布 v3.6 切换损益与回测报告`。
- [ ] 推送 `git push -u origin codex/stock-master-v3-6`，核对远端提交，不改主线。
