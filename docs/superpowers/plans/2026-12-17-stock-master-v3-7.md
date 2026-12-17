# Stock Master v3.7 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 执行 [冻结规格](../specs/2026-12-17-stock-master-v3-7-design.md)，在相同进攻机会下比较避损和错失收益。

**架构：** 新增 intake.py 只读核验增量，asymmetric.py 管理状态，opportunities.py 比较共同起点，v37.py 复用旧账本和排名。历史模拟与增量分开，防止已知行情误入前瞻。

**技术栈：** Python 3.12、pandas、DuckDB、LightGBM、Hikyuu、pytest。

---

### 任务 1：数据先行

- [x] 在 data/increments/20261217 独立收集 Qlib 成分包、沪深 300 价格与全收益、可用的日线和行业。用 tests/test_intake.py 构造日期错位、同日冲突、旧快照不可覆盖；运行 `python -m pytest tests/test_intake.py -q` 看缺模块失败。
- [x] 新建 fishbowl/intake.py，核对重叠日、证券覆盖、指纹及日期。缺项不进入盲测。复跑原命令和 tests/test_coverage36.py，全部通过，提交 `feat(数据): 隔离核验前瞻增量`。

```python
from fishbowl.coverage36 import gaps
assert "weights_uncertified" in gaps({"last_weight": "2026-12-31"}, "2026-12-31")
```

### 任务 2：入场状态

- [x] 新建 tests/test_asymmetric.py，运行 `python -m pytest tests/test_asymmetric.py -q` 确认缺少状态模块。测试 5 日窗口、宽度严格过半、撤销、首月从防御开始。
- [x] 新建 fishbowl/asymmetric.py。只在防御时检查附加条件；先合并目标再控波动。复跑测试通过，提交 `feat(策略): 实现非对称入场与分批加仓`。

```python
from fishbowl.asymmetric import advance
assert advance("defense", True, True, True) == "mix"
assert advance("mix", False, True, True) == "defense"
assert advance("mix", True, False, True) == "attack"
```

### 任务 3：归因与账户

- [x] 创建 tests/test_opportunities.py 和 tests/test_v37.py；运行 `python -m pytest tests/test_opportunities.py tests/test_v37.py -q` 确认缺接口。检验分叉前一致、跳过、延后、未完成和四项判定。
- [x] 新建 fishbowl/opportunities.py，从原账户复核下月和首次退出两种窗口。新建 fishbowl/v37.py，复用 v36.prepare、counterfactual.replay、v32.fresh，逐起点重算状态，输出主账户、事件、净值和清单。测试全绿后提交 `feat(回测): 对齐共同机会与实际调仓损益`，请求独立审查。

```python
from fishbowl.v32 import ORIGINS
from fishbowl.forward import meets
assert 12*len(ORIGINS)==444
assert not meets(dict(cagr=.199999, sharpe=.8, max_dd=-.15))
```

### 任务 4：验证和发布

- [x] 按仓库布局运行以下命令。依审查建议，历史账户与最终增量审计分两次执行，后者在采集退出后运行，避免将采集中间状态归档。核验 12 组各四项、双倍费、444 个现金账户、重放净损益与 v3.6 双基线；逐项核实 v3.1、v3.2 参照数和前瞻缺口。

```bash
python -m fishbowl.v37 --data data --weights data/stock.db --reports data/annual --out outputs/release37 --hku
python -m fishbowl.verify37 --run outputs/release37 --data data --weights data/stock.db --extra data/increments/20261217 --out outputs/audit37
python -m pytest -q
ruff check fishbowl tests
```

- [x] 新增 docs/v3.7.md 与 docs/v37/ 汇总及明细，更新 README.md、CHANGELOG.md，核对链接、隐私和归档字节。提交 `docs(研究): 发布非对称切换验证报告`。运行 `git push -u origin codex/stock-master-v3-7` 并核对远端，不改主线。
