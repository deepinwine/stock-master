# Stock Master v3.1 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 执行 [已确认的十组实验](../specs/2026-12-16-stock-master-v3-1-design.md)，验证年报、攻防和空仓的收益与风险。

**架构：** 在 v3.0 排名之后加入年报分，复用原撮合、年度重选与连续验证。年报可见时间决定截面，截面决定组合，再据组合对账，依赖紧密，按顺序内联执行。

**技术栈：** Python 3.12、DuckDB、pandas、LightGBM、Hikyuu、pytest。

---

### 任务 1：年报输入与时间边界

- [x] 创建 tests/test_filings.py，运行 `python -m pytest tests/test_filings.py -q`，确认缺少模块时失败。
- [x] 创建 fishbowl/filings.py，逐页验证 2014—2025 年年报总数、唯一键和日期，按市场代码映射，日内不可见，缺失中性，旧报告过期。
- [x] 同命令通过后运行 `python -m fishbowl.filings --out data/annual`，核对分年统计并提交代码和测试。

```python
available = reports[["notice", "updated"]].max(axis=1)
assert (visible.available < visible.date).all()
assert (visible.period >= visible.date - pd.DateOffset(years=3)).all()
```

### 任务 2：原排名与增强组合

- [x] 创建 tests/test_regime.py，验证未来指数不影响状态、两票边界、十组数量和清仓重试；运行 `python -m pytest tests/test_regime.py -q` 先确认缺失实现。
- [x] 创建 fishbowl/regime.py，按月在 E 或 F 的候选集中将预测和四项年报分合成，按票数路由。复用 Basket 与 plan，运行同一测试通过后提交。

```python
votes = (price > price.rolling(120).mean()).astype(int) + (price > price.shift(60)).astype(int)
assert len(orders) == 10
assert orders["cash"][weak_day].codes == []
```

### 任务 3：回测与验证

- [x] 创建 tests/test_v31.py，验证次月归因不跨错日期、原始基线校验和年度选型；运行 `python -m pytest tests/test_v31.py -q` 确认失败。
- [x] 创建 fishbowl/v31.py，复用 v3 的 simulate、elect、validate，按日期计算下月实际收益，输出覆盖、训练、十组双成本结果、选择与基准、输入指纹。通过同一测试、全套回归并提交。

```python
monthly = nav.reindex(signals).pct_change(fill_method=None).shift(-1)
assert len(names) == 6
assert names[2020] == focus
```

### 任务 4：交付

- [x] 在新目录执行命令，独立复算冻结和滚动账户，校验基线、三项目标与归档文件，再更新 docs/v3.1.md、docs/v31/、README.md 和 CHANGELOG.md。
- [x] 验证本地链接和公开文件范围，提交后推送 codex/stock-master-v3-1，核对远端提交与报告哈希，不改主线。

```bash
python -m fishbowl.v31 --data data --weights data/stock.db --reports data/annual --out outputs/v31 --hku
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git diff --check
```
