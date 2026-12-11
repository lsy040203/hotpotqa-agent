# 目录整理说明（2026-12-11）

本阶段的动态状态、40 维特征、经验刷新、短指导及离线回放统一放在根目录 `hotpot_improvements_20261211/`。代码集中保存一份；历史 `deliverables/` 快照保持原样。

## 本阶段文件

| 文件 | 内容 |
| --- | --- |
| `evidence_state.py` | 增量证据状态、搜索/阅读记录、来源和行为诊断 |
| `dynamic_features.py` | 规定顺序的 40 维特征 |
| `experience_retrieval.py` | 历史步骤索引、经验检索与刷新 |
| `short_guidance.py` | 问题字段、证据缺口、恢复建议和下一步工具动作 |
| `planning_adapter.py` | 官方 PlanningAlgorithm 接口适配器，尚未部署 |
| `offline_replay.py` | 已有公开轨迹离线回放和状态约束检查 |
| `test_evidence_state_features.py` | 状态、来源、可见性及 40 维特征检查 |
| `test_short_guidance.py` | 经验刷新、来源隔离和指导检查 |
| `test_offline_replay.py` | 回放输入、官方查询语义和接口适配检查 |
| `run_checks.ps1` | 统一检查入口；可选公开轨迹回放 |
| `reports/public_1000_replay_report.json` | 已有 1,000 条公开轨迹完整回放报告 |
| `reports/public_20_smoke.local.json` | 本地 20 条迁移检查报告，不上传 Git |
| `README.md` | 实现范围、运行方法、验证结果及未完成项 |

旧目录 `experiments/hotpot_dynamic_v1/` 已迁移至 `hotpot_improvements_20261211/`。旧模块名 `state/features/experience/guidance/algorithm/replay` 分别更名为 `evidence_state/dynamic_features/experience_retrieval/short_guidance/planning_adapter/offline_replay`，内部导入、资源路径和运行命令一并更新。

## 根目录文件迁移

| 原路径 | 新路径 |
| --- | --- |
| `最小运行说明.md` | `docs/legacy_minimal_run.md` |
| `HotpotQA基准测试记录.md` | `docs/legacy_hotpotqa_benchmark_log.md` |
| `build-local.ps1` | `scripts/build_local.ps1` |
| `download-official-data.ps1` | `scripts/download_official_data.ps1` |
| `extract-official-data.py` | `scripts/extract_official_data.py` |
| `article.html` | `references/article_original.html` |
| `official-source.zip` | `archives/official_source_original.zip` |

准备脚本已按新目录修正官方 starter 路径，但没有执行下载、解压或 Docker 构建。历史说明保留当时的结果和命令，不代表当前任务授权重新运行基线或进行文件哈希校验。本轮没有计算文件哈希。

## 保持原路径的资源

`official-source/`、`experiments/hotpot_state_design_20261211/`、各历史实验目录及 `deliverables/` 保持原位置，避免破坏数据路径和历史可复现性。当前模块仍从设计目录读取技能、schema 和特征合同；因此本阶段目录是独立的代码目录，但不是包含官方数据的独立分发包。

数据集、权重、压缩包、原始文章、凭证、Python 缓存和 `.local.json` 文件继续排除在 Git 外。仅本轮代码、文档、准备脚本及汇总回放报告纳入版本控制。
