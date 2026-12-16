# Stock Master v3.0 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** [统一月末实验](../specs/2026-12-16-stock-master-v3-design.md)，检验三项指标能否同时达标。

**架构：** 共享月末截面和日行情，先计算分池预测，再经同一撮合器连续回放。数据、标签、仓位与成交紧密耦合，按顺序内联验证。

**技术栈：** Python 3.12、DuckDB、SQLite、pandas、NumPy、LightGBM、Hikyuu、pytest。

---

### 任务 1：历史输入

- [ ] 写 tests/test_universe.py，运行 `python -m pytest tests/test_universe.py -q` 确认缺少接口。
- [ ] 实现 fishbowl/universe.py，读取三套区间，按实体合并 300114 和 302132。核对 Hikyuu 权息并仅向后续日期传播，生成月末因子和下月标签；同命令验证后提交。

```python
assert (counts == 1800).all()
assert (events.bonus / 10000 >= 0).all()
```

### 任务 2：选股和预测

- [ ] 在 tests/test_models.py 覆盖四因子方向、中性化、分红门槛、跨年截断，运行 `python -m pytest tests/test_models.py -q` 确认失败。
- [ ] 编写 fishbowl/models.py 和 pyproject.toml 研究依赖，每年只对年初前标签已知的截面拟合。测试通过后提交。

```python
train = frame[(frame.date.dt.year >= year - 5) & (frame.realized.dt.year < year)]
assert train.realized.max().year < year
```

### 任务 3：组合和验证

- [ ] 写 tests/test_v3.py，运行 `python -m pytest tests/test_v3.py -q` 验证月末信号、名额、年度切换测试失败。
- [ ] 在 fishbowl/engine.py 增加可选月末计划，fishbowl/report.py 支持指定上限，fishbowl/v3.py 组织选型、基准、压力和输出。测试新旧场景后提交。

```python
assert len(grid()) == 160
assert (result.orders.date > result.orders.signal).all()
```

### 任务 4：复验

- [ ] 执行主实验、逐日账本和成本核对，校验日期与未舍入指标。更新 docs/v3.md、docs/v3/、README.md、CHANGELOG.md，只保存脱敏汇总。
- [ ] 复核以下命令退出码、文档链接及文件清单并提交研究版本。

```bash
python -m fishbowl.v3 --data data --weights data/stock.db --out outputs/v3 --hku
python -m pytest -q
ruff check fishbowl tests
git diff --check
```
