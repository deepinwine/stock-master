# Stock Master v3.9 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 按 [冻结规格](../specs/2026-12-17-stock-master-v3-9-design.md) 验证行业限额与风险控制。

**架构：** 先拆分行业选股、目标风险与开盘归因，再接入旧账户及相对评价。数据核验、日净值复算和交付独立于策略。

**技术栈：** Python 3.12、Hikyuu、LightGBM、pandas、DuckDB、pytest。

---

### 任务 1：行业选股、风险贡献与归因

- [x] 创建 tests/test_industry39.py；运行 `python -m pytest -q tests/test_industry39.py` 确认接口缺失，覆盖并列、缺失、零波、时间边界、现金和分解恒等式。
- [x] 创建 fishbowl/industry39.py 形成 28 组目标，逐月计算目标集中度及有符号风险贡献。创建 fishbowl/attribution39.py 按兑现日、完整配对月分解行业配置、选股及现金影响，剔除最大贡献行业再比较。
- [x] 同命令通过后提交 `feat(选股): 限制行业名额并分解风险与收益（任务 1）`。

```python
from fishbowl.industry39 import select
import pandas as pd
x = pd.DataFrame(dict(code=list("ABCD"), industry=["I","I","I","J"], four=[4,3,2,1]))
assert select(x, "four", True) == ["A","B","D"]
```

### 任务 2：账户回测与对照

- [x] 在 tests/test_v39.py 测试现金重置、成交时序、实际集中度、比较配对、基准与验收，运行 `python -m pytest -q tests/test_v39.py` 确认接口缺失。
- [x] 新建 fishbowl/v39.py 与 fishbowl/relative39.py，复用 v38 和 v32，按 28 组运行标准及压力账户，对账旧 8 组，输出实际权重统计与成本、分段、相对表现、观察、1,036 个起点及本地净值。按原规格独立核算防御降仓。
- [x] 同命令通过后提交 `feat(回测): 验证行业和权重对照账户（任务 2）`。全量命令如下，预期无基线差异。

```bash
python -m fishbowl.v39 --data data --reports data/annual --weights data/stock.db --out outputs/v39 --hku
```

### 任务 3：核验与交付

- [x] 主研究者从第一步即独立审计原库与增量，运行下列核对，新增原始证据独立留存。按规格第五节检查调样、换股与公告、财报版本，汇总至 docs/v39/，未核准不入账。
- [x] 从净值、配对月份及交易重算验收和归因，核对两次回测输出与隐私；编写 docs/v3.9.md，更新 README.md 与 CHANGELOG.md，运行以下测试，要求全部通过。
- [x] 提交 `docs(研究): 发布行业优选与风险控制验证报告（任务 3）`，仅推送研究分支并检查远端。

```bash
python -m fishbowl.audit38 --data data --reports data/annual --weights data/stock.db --extra data/increments/20261217 --out outputs/audit38
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git push -u origin codex/stock-master-v3-9
```
