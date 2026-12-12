# HotpotQA 阶段工作回顾与复现

整理日期：2026-12-12。本文档组记录已完成的工作，以代码、设计合同和保存的回放报告为依据。

## 阅读顺序

1. [01_阶段任务完成情况.md](01_阶段任务完成情况.md)：对应原 12 步计划，明确交付、证据和剩余事项。
2. [02_架构与逻辑链路.md](02_架构与逻辑链路.md)：理解模块分工、一次决策的流转与关键约束。
3. [03_本地复现与验证.md](03_本地复现与验证.md)：准备依赖、执行检查、重放公开轨迹和判断结果。

## 当前结论

已完成固定问题划分、状态与特征设计合同、CPU 增量状态和 40 维特征首版、动态经验刷新、短指导、行为诊断及离线回放。当前排序仍是固定加权规则；没有训练新 LightGBM，没有生成固定 train 的真实状态与标签，也没有部署服务器或开展新的官方 EM 评测。

1,000 条公开轨迹的回放证明了已有记录上的协议兼容性与来源约束，不证明回答正确率提升。实际语义抽取较窄，复杂关系和回答就绪判断仍是主要缺口。

## 关键入口

| 资源 | 链接 |
| --- | --- |
| 阶段代码及说明 | [hotpot_improvements_20261211](../../../hotpot_improvements_20261211/README.md) |
| 原设计与详细答辩说明 | [hotpotQA检索设计12_11.md](../hotpotQA检索设计12_11.md) |
| 特征合同 | [features.json](../features.json) |
| 运行时状态合同 | [state.schema.json](../state.schema.json) |
| 独立监督合同 | [supervision.schema.json](../supervision.schema.json) |
| 冻结技能规格 | [skills.json](../skills.json) |
| MemSkill 参考范围 | [memskill_reference.md](../memskill_reference.md) |
| 已保存的完整回放报告 | [public_1000_replay_report.json](../../../hotpot_improvements_20261211/reports/public_1000_replay_report.json) |
| GitHub 仓库 | [lsy040203/hotpotqa-agent](https://github.com/lsy040203/hotpotqa-agent) |

本文档组对应代码快照 `a59a0ae`，后续架构说明提交为 `e1262db`。历史文档或截图中的旧代码路径 `experiments/hotpot_dynamic_v1/` 已迁移至根目录 `hotpot_improvements_20261211/`。不要使用旧路径直接运行命令。
