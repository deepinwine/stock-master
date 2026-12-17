# Stock Master v4.0 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 按 [已确认的规格](../specs/2026-12-17-stock-master-v4-0-design.md) 核验 12 组方案。

**架构：** 独立采集季度数据，与年度输入分隔。按月生成候选和排序，再送交原攻防与年度选择；信号和未来收益分开验证。

**技术栈：** Python 3.12、Hikyuu、LightGBM、DuckDB、pandas、pytest。

---

### 任务 1：季度因子与扩池
- [ ] 新建 tests/test_factors40.py，执行 `python -m pytest tests/test_factors40.py -q`，先确认缺接口。覆盖分页数量、日期、同比、过期、价格窗口、封顶、并列及标签隔离。
- [ ] 新建 fishbowl/quarters40.py 校验 51 季、加载同比；fishbowl/factors40.py 生成两池六方案十路径、进攻诊断及因子覆盖，复用 regime.route，不改旧引擎。
- [ ] 重跑专项测试和 Ruff 通过后提交 `feat(因子): 扩展进攻池并加入季报改善和相对动量（任务 1）`。

```python
from fishbowl.quarters40 import PERIODS
assert len(PERIODS) == 51

```

### 任务 2：重选回测与归因
- [ ] 新建 tests/test_v40.py 验证年度隔离、基准、锁定、成本和验收。执行 `python -m pytest tests/test_v40.py -q` 确认缺接口。
- [ ] 新建 fishbowl/v40.py 与 fishbowl/accounts40.py，按规格复用 v31 选型和账户，对账 800 原版，保存成本、仓位、相对、重置与观察，输出本地净值。主研究者执行以下命令。
- [ ] 通过专项测试和 Ruff 后提交 `feat(回测): 对照扩池、选股与年度重选（任务 2）`。

```bash
python -m fishbowl.v40 --data data --reports data/annual --weights data/stock.db --quarters data/quarters40 --out outputs/v40 --hku

```

### 任务 3：独立查验与交付
- [ ] 主研究者从第一步即复查 v3.9、隔离采集季度及前瞻证据、核对覆盖及冲突；不将未核准数据拼入原账户。
- [ ] 独立复算验收、年度选择、滚动和因子诊断，检查两次输出一致；交付 docs/v4.0.md、docs/v40/，更新 README.md、CHANGELOG.md。
- [ ] 核验以下命令，提交 `docs(研究): 发布扩池与新因子验证报告（任务 3）`，仅推送研究分支并查验远端。

```bash
python -m pytest -q
ruff check fishbowl tests
ruff format --check fishbowl tests
git push -u origin codex/stock-master-v4-0

```
