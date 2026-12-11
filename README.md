# HotpotQA Agent

HotpotQA 动态多轮搜索、阅读状态、经验检索与短指导的实验代码。

## 目录导航

**本阶段改进代码统一放在 [`hotpot_improvements_20261211/`](hotpot_improvements_20261211/README.md)。** 日期表示阶段版本，Python 文件使用英文功能名，便于导入和服务器运行。

| 目录 | 用途 |
| --- | --- |
| `hotpot_improvements_20261211/` | 本轮实现、检查和回放报告；后续修改从这里开始 |
| `docs/` | 历史运行说明、基准记录和目录迁移说明 |
| `scripts/` | 本地构建、下载和解压准备脚本 |
| `references/` | 本地文章原始 HTML，正文不上传 Git |
| `archives/` | 本地官方源码压缩归档，压缩包不上传 Git |
| `official-source/` | 官方 starter 和数据，保留原路径，本地使用 |
| `experiments/` | 设计合同、数据划分及历史实验，保留原路径 |
| `deliverables/` | 旧阶段交付快照，本地保留；不作为当前开发目录 |

完整文件用途和新旧路径对应见 [`docs/folder_organization.md`](docs/folder_organization.md)。

## 本阶段运行入口

在项目根目录的 PowerShell 中执行：

```powershell
.\hotpot_improvements_20261211\run_checks.ps1
```

默认仅运行 19 项离线检查；加 `-Replay` 同时回放 1,000 条本地公开轨迹。均不调用模型，不启动服务器评测。Python 默认路径为 `D:/Users/anaconda_ts/python.exe`，可用 `-PythonPath` 指定其它解释器。

## 当前基线

- `experiments/hotpot_state_design_20261211/`：划分脚本、状态与监督 schema、40 维特征规格、技能规格和既有检查记录。
- `experiments/server_qwen_20261208/dynamic_hotpot_20261211/`：已有动态算法代码，作为下一阶段修改的参考基线。
- `experiments/server_qwen_20261208/article_sources/`：已有文章排序器参考代码。保留原有来源，不代表已重新训练或验证。

初始化仓库时未重新执行训练、模型调用或评测。设计目录中的 `verification.json` 是历史检查记录。交接提及的 `state_and_training_design.md` 在本地缺失，后续须核实或恢复；不能据此声称设计合同完整。

## 开发与提交

在本地编写并离线验证，每个阶段完成后独立 Git 提交，报告提交 ID、改动和验证结果。服务器运行与本地已提交版本对应的代码。后续阶段依次为：动态状态及 40 维特征、经验刷新及短指导、真实已有轨迹的离线回放验证。

官方 starter、数据集、划分题目清单、轨迹、权重、凭证和运行产物保留在仓库外。当前忽略规则采用明确纳入路径，新增版本目录时须同步更新规则。现有脚本运行所需的官方 starter 路径及环境参见各目录说明。

## 约束

只使用本题当前可见的搜索和阅读信息；特征不读取候选全文或标准答案。训练、内部验证及官方 dev 保持隔离。提交与评分遵循官方工具和 EM；文本 `finish[...]` 不算真实提交。40 维特征不能直接使用旧 19/34 维模型权重。
