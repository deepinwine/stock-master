# Stock Master v3.5 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 落实 [v3.5 规格](../specs/2026-12-17-stock-master-v3-5-design.md)，区分收益、损失与年报特征的边际贡献。

**架构：** 在 models.py 复用逐年训练，新增 dual.py 管理年报时点、两类标签与五种排序。conviction.py 负责后验诊断，v35.py 只组合固定的 12 组规则并调用旧账户验收。

**技术栈：** Python 3.12、LightGBM、DuckDB、pandas、Hikyuu、pytest。

---

### 任务 1：预测与年报

- [x] 新增 tests/test_dual.py，执行 `python -m pytest tests/test_dual.py -q` 确认缺少目标参数和双模型模块。检验负收益、同日披露、过期、未来标签扰动和预测池一致。
- [x] 修改 fishbowl/models.py 的 predictions，复用 training 过滤后的样本；创建 fishbowl/dual.py，以 filings.align 对齐年报并计算覆盖。复跑测试和 tests/test_models.py 后提交。

```python
import pandas as pd
r = pd.Series([-.08, .03, 0.])
loss = (-r).clip(lower=0)
assert loss.tolist() == [.08, 0., 0.]
assert (r - loss).tolist() == [-.16, .03, 0.]
```

### 任务 2：分组和误差

- [x] 创建 tests/test_downside.py，执行 `python -m pytest tests/test_downside.py -q` 确认缺接口。前十有两项缺失时只用八项，检查不同兑现年、全缺失、平均损失与负收益频率。
- [x] 修改 fishbowl/conviction.py 的 diagnostics 保留旧默认值，新增 fishbowl/dual.py 的误差与分期统计。只在同一已兑现月份配对；复跑上述测试和 tests/test_conviction.py，提交。

```python
import pandas as pd
r = pd.Series([-.06, .03, None]).dropna()
assert (-r).clip(lower=0).mean() == .03
assert (r < 0).mean() == .5
```

### 任务 3：组合、复验和入口

- [x] 创建 tests/test_v35.py，执行 `python -m pytest tests/test_v35.py -q` 确认缺 v35，核对风险缩放、弱市防御、缺月、四条基线与观察期空值。
- [x] 新建 fishbowl/v35.py。复用 v34.save_summary，更新 fishbowl/v31.py 的基线比较，只对已屏蔽年化的观察期排除年化列；保留收益、仓位、回撤核验。复跑测试、全量回归并提交。

```python
assert len(orders) == 12
assert orders["switch_dual"][weak] == orders["defense"][weak]
assert orders["attack_vol"][strong].budget <= 1
```

### 任务 4：回测、报告和发布

- [ ] 运行以下回测与检查，独立复算四窗口、双倍费用、年度重选和 111 个起点，核对年报覆盖、三段收益差、v3.1 对照与 v3.4 基线，确认两次运行输出一致。
- [ ] 编写 docs/v3.5.md，归档 docs/v35/，更新 README.md、CHANGELOG.md。检查链接、授权范围和汇总表后提交，推送研究分支，验证远端提交。

```bash
python -m fishbowl.v35 --data data --weights data/stock.db --reports data/annual --out outputs/v35 --hku
python -m fishbowl.v35 --data data --weights data/stock.db --reports data/annual --out outputs/v35-verify --hku
diff -qr outputs/v35 outputs/v35-verify
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git diff --check 4cd6ad6 HEAD
git push -u origin codex/stock-master-v3-5
git ls-remote origin refs/heads/codex/stock-master-v3-5
```
