# Stock Master v3.4 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 按 [研究规格](../specs/2026-12-17-stock-master-v3-4-design.md) 复验旧账户并比较 21 组预测、组合与风险控制规则。

**架构：** 复用 models.py 的训练边界及 engine.py 的单账户执行。新增 conviction.py 计算诊断，allocation.py 生成带权篮子与风险信号，v34.py 串联基线和验收；最后在 docs/v34/ 归档公开汇总。

**技术栈：** Python 3.12、pandas、NumPy、DuckDB、LightGBM、Hikyuu、pytest。

---

### 任务 1：预测与分组

- [x] 独立运行下方 v3.1 命令，逐表对照 docs/v31/。在 tests/test_conviction.py 固定同分规则、月度分组、缺失收益不补位与训练截止，执行 `python -m pytest tests/test_conviction.py -q`，预期缺失新接口。
- [x] 修改 fishbowl/models.py 的 predictions 增加可选二分类；新增 fishbowl/conviction.py，先按分数降序和代码升序选前十，再与已兑现收益对齐。复跑同一命令，预期全部通过。提交预测模块和测试。

```python
order = sample.sort_values(["date", "target", "code"], ascending=[True, False, True])
groups = order.groupby("date")
labels = (groups.cumcount() * 5 < groups.target.transform("size")).astype(int)
assert labels.loc[order.index[:2]].tolist() == [1, 0]  # 当月五只股票
```

### 任务 2：单账户与风险控制

- [x] 新建 tests/test_allocation.py，运行 `python -m pytest tests/test_allocation.py -q`，确认不支持权重、组合与风险历史。覆盖同名持仓、缺位、非法权重、预热、停牌、未来价格扰动和回撤系数。
- [x] 修改 fishbowl/engine.py 的 Basket 和月末订单权重，创建 fishbowl/allocation.py 合并权重，使用截至决策日的 60 日个股收益矩阵。对比手算结果，重复上述命令，全部通过后提交。

```python
from math import isclose
import numpy as np

weights = np.array([0.5 / 10 + 0.425 / 30, 0.425 / 30])
assert isclose(weights.sum(), 0.05 + 0.85 / 30)
daily = np.tile([[-0.02, 0.01], [0.02, -0.01]], (30, 1))
vol = (daily @ weights).std(ddof=1) * np.sqrt(252)
assert min(1, 0.12 / vol) == 1
```

### 任务 3：策略矩阵与验收入口

- [x] 新建 tests/test_v34.py，执行 `python -m pytest tests/test_v34.py -q`，确认缺失 v34；用强弱两个月验证 7 种组合、原规则、波动与回撤分档以及缺月拒绝。
- [x] 创建 fishbowl/v34.py，按月构建三档风险预算。复用 v31.compare、v3.validate、v31.sensitivity、v32.origins、observation.observe。复跑测试及全量回归，预期均通过，提交后执行 v3.4 命令。

```python
assert len(orders) == 21
assert orders["switch"][weak] == orders["defense"][weak]
assert orders["switch"][strong] == orders["attack"][strong]
assert orders["mix_vol_guard"][weak].guard
```

### 任务 4：复算、报告与推送

- [ ] 独立核对 21 组标准与双倍成本、三条旧基线、训练日期、四条门槛、接续旧仓、111 个起点及 2026 年观察。逐年重选按历史三年，复核归档路径与指标一致。
- [ ] 编写 docs/v3.4.md，归档 docs/v34/，更新 README.md、CHANGELOG.md。核对测试、格式、链接和发布范围，提交并仅推送 codex/stock-master-v3-4，确认远端提交与本地一致。

```bash
python -m fishbowl.v31 --data data --weights data/stock.db --reports data/annual --out outputs/v31-replay --hku
python -m fishbowl.v34 --data data --weights data/stock.db --out outputs/v34 --hku
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git diff --check f105df0 HEAD
git push -u origin codex/stock-master-v3-4
git ls-remote origin refs/heads/codex/stock-master-v3-4
```
