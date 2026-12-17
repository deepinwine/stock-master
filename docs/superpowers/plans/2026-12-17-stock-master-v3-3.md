# Stock Master v3.3 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 按 [研究规格](../specs/2026-12-17-stock-master-v3-3-design.md) 完成十组对照，检验个股与行业信号的贡献和三项门槛。

**架构：** 先隔离截面信号与未来标签，再将排序接入历史账户并按信号日切分下月交易。7 月最终目标名单只在主实验结束后另开 8 月现金账户，复核后归档。各阶段依赖前一阶段的日期与名单，按顺序执行。

**技术栈：** Python 3.12、pandas、DuckDB、LightGBM、Hikyuu、pytest。

---

### 任务 1：排名和预测诊断

- [x] 创建 tests/test_rotation.py，核验不足 5 只及缺行业的回退、行业等权排序、平分、未来数据不变性和标签截止。执行 `python -m pytest tests/test_rotation.py -q` 确认缺实现时失败。
- [x] 创建 fishbowl/rotation.py，按月生成四列排名与覆盖；先定五分组再过滤未兑现标签，另算秩相关。复跑同一测试，通过后提交。

```python
def percentile(x):
    return (x.rank() - 0.5) / x.count()

assert percentile(pd.Series([1, 1, 3, 4])).tolist() == [0.25, 0.25, 0.625, 0.875]
score = 0.7 * stock + 0.3 * sector
```

### 任务 2：组合与逐月归因

- [x] 创建 tests/test_v33.py，执行 `python -m pytest tests/test_v33.py -q`，确认缺失模块，覆盖切换、缺月、同分顺序与下月成交归属。
- [x] 创建 fishbowl/v33.py；在 fishbowl/v31.py 的 compare 中为标准成本增加可选统计入口。只看上月末信号后的交易与敞口。重跑测试并提交。

```python
assert len(orders) == 10
assert orders["switch"][weak] == orders["defense"][weak]
part = daily.loc[(daily.index > signal) & (daily.index <= end)]
turnover = (part.turnover / part.nav).sum()
```

### 任务 3：新增观察与运行入口

- [ ] 创建 tests/test_observation.py，执行 `python -m pytest tests/test_observation.py -q` 确认缺失实现；核验首日建仓、数据缺口、月末估值、禁止新增信号与年化。
- [ ] 创建 fishbowl/observation.py，单独加载 7 月末信号所需股票及 8 月行情；补齐 fishbowl/v33.py 入口，复用基线校验、四项验收、双成本、接续旧仓及多起点。复跑测试与全量回归，提交后检查覆盖。

```python
r = simulate(panel, {signal: basket}, hku=hku, start=signal, end="2026-08-31")
assert r.daily.holdings.iloc[0] == 0
total = r.daily.nav.iloc[-1] / r.daily.nav.iloc[0] - 1
```

### 任务 4：验证与推送

- [ ] 执行以下命令，复算逐月归因、10 组双成本、4 条基线、年度选择、111 个起点、账户净值与新增观察。
- [ ] 更新 docs/v3.3.md、docs/v33/、README.md 和 CHANGELOG.md。核对链接、归档哈希和公开范围，提交后仅推送 codex/stock-master-v3-3，核验远端与主线。

```bash
python -m fishbowl.v33 --data data --weights data/stock.db --out outputs/v33 --hku
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git diff --check d155211 HEAD
```
