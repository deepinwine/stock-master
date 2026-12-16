# Stock Master v3.2 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 按[已冻结的 16 组规格](../specs/2026-12-16-stock-master-v3-2-design.md)检验 40 日续持、排名缓冲与四票择时，报告全部结果和 37 个三年起点。

**架构：** 成交驱动的组合状态决定续持，月末截面决定可选标的和路由，两者共同决定逐年重选和独立账户。依次内联实现，复用原撮合与风险指标。

**技术栈：** Python 3.12、DuckDB、pandas、LightGBM、Hikyuu、pytest。

---

### 任务 1：撮合时读取真实持仓

- [x] 创建 tests/test_retention.py，执行 `python -m pytest tests/test_retention.py -q`，确认 Basket 不支持续持时失败。覆盖未成交、切换、卖出重试、资格消失和优先级。
- [x] 修改 fishbowl/engine.py，在每个账户中记录前次攻防方向，以真实建仓成交日计算年龄。只从当期排名中续持；同一测试通过后提交。

```python
ages = {c: i + 1 - p.start for c, p in pos.items()}
protected = {c for c in candidates if ages.get(c, 40) < 40 and c not in exits}
assert 30 * 3 // 2 == 45
```

### 任务 2：信号与网格

- [x] 创建 tests/test_breadth.py，执行 `python -m pytest tests/test_breadth.py -q`，确认缺少模块；校验 80% 覆盖、半数临界、波动率等号、无未来数据与路由。
- [x] 在 fishbowl/v31.py 提取指数读取，在 fishbowl/breadth.py 复用原选股排名，保留有资格的完整排名并生成四种配置 × 四种续持。重跑同一测试并提交。

```python
new_attack = (trend_votes + (breadth > 0.5) + calm) >= 3
assert len(orders) == 16
```

### 任务 3：回测入口与起点复验

- [x] 创建 tests/test_v32.py，执行 `python -m pytest tests/test_v32.py -q`，确认缺少入口，覆盖原切换基线、现金开局、首月不交易和尾月截止。
- [x] 泛化 fishbowl/v31.py 基线校验，在 fishbowl/v32.py 落实双成本、冻结和滚动账户、起点敏感性与输入指纹。复跑目标测试及全套回归，通过后提交。

```python
months = pd.period_range("2020-01", "2023-01", freq="M")
assert len(months) == 37 and str(months[-1]+35) == "2025-12"
```

### 任务 4：交付

- [x] 在空目录运行下列命令，独立复算指标、资金和时序，核对三条原规则及 111 个起点账户。
- [x] 更新 docs/v3.2.md、docs/v32/、README.md、CHANGELOG.md，仅归档汇总；校验链接、文件内容和差异。
- [x] 提交并推送 codex/stock-master-v3-2，验证远端提交、报告哈希与主线。

```bash
python -m fishbowl.v32 --data data --weights data/stock.db --out outputs/v32 --hku
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git diff --check
```
