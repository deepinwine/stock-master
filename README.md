# FishBowl · 鱼盆趋势轮动

面向沪深 300 的个股趋势研究项目，计划使用 Python 和 [Hikyuu](https://github.com/fasiondog/hikyuu) 实现。研究重点是比较两种入场时机——突破整理区间，以及上涨途中回踩后重新走强。

**当前阶段为策略设计。** 仓库保存了组合约束、FishBowl V2 研究草案和回测验收用例。尚无可执行策略、行情数据或收益结果。

## 组合约束

- 按信号日有效的沪深 300 历史成分股选股，先过滤再评分。
- 每周最后一个交易日收盘后决定目标组合，下一交易日开盘尝试成交。
- 最多持有 10 只股票，每只目标权重为组合净值的 10%。只有 7 只符合条件时，目标现金比例为 30%。

## 阅读与开发

| 文档 | 内容 |
| --- | --- |
| [策略设计](docs/strategy.md) | 已确定的规则、V2 备选方案、待验证的参数 |
| [开发与回测计划](docs/research.md) | Hikyuu 接口、数据要求、对照实验和验收用例 |
| [变更记录](CHANGELOG.md) | 设计快照和后续版本的变化 |

```bash
git clone https://github.com/deepinwine/fishbowl-hikyuu.git
cd fishbowl-hikyuu
git log --oneline --decorate
```

首个设计快照使用标签 `design-v0.1`。FishBowl V2 是研究方案名。软件版本会在可运行实现完成后单独记录。

请将本地行情、账户配置和密钥保留在仓库之外。研究假设尚未验证，文档不构成投资建议。
