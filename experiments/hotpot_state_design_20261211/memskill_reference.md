# MemSkill 核对记录与本次采用范围

参考本地上游：`D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream`，检查时 HEAD 为 `f65b797338033f4f9c34822f1810f9c2747e6022`。未修改上游，也未运行其脚本或模型。

论文文件：[MemSkill Learning and Evolving Memory Skills for.pdf](<D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream/paper/MemSkill Learning and Evolving Memory Skills for.pdf>)。以下页码是 PDF 物理页码，文本核对版本共 43 页。

| 上游证据 | 核对到的事实 | 对当前设计的影响 |
| --- | --- | --- |
| README 第 36 行；论文 §3，PDF 第 3–5 页 | memory skills 是“提取/记住/更新什么”的方法，区别于任务事实和经验内容 | 共享技能库、本题证据库、历史步骤索引分别管理 |
| src/executor.py 第 43 行起 | 选定技能参与 executor prompt；输出 INSERT/UPDATE/DELETE 等记忆操作 | 设计来源、更新、冲突状态；本次不执行上游 LLM executor |
| src/memory_bank.py 第 38 行起 | MemoryItem 带 content、metadata、双 embedding、更新历史和访问记录 | 本题证据带来源、版本和事件，不只保留摘要；本次未训练双 encoder |
| src/designer.py 第 28、132、263 行起 | 收集预测/标签/记忆快照，困难案例去重和快照管理 | 后续从 train 失败中改技能，验证前冻结，记录可回退版本；不在测试时读答案改技能 |
| src/data_processing/hotpotqa.py 第 36、114、169 行起；eval_hp.sh 第 10–14 行 | 支持 fixed-length/paragraph/full-session；默认 1024/128，示例评测用 512/64，top7 skills、检索20记忆 | 采用文档内切分与来源边界；512/64 只作为待测起点，不照搬 topk 配置 |
| skills/conversational_skills/handle_entity_relationships.md；capture_entity_nuances.md | 强调实体关系、角色、别名和细节 | 处理错身份、关系方向和比较属性；不能把别名相似直接当同一实体 |
| 论文 §4.3，PDF 第 7–8 页，§B.1 第 17 页 | LoCoMo 学出的技能直接迁移 HotpotQA；上下文是 50/100/200 文档，报告 LLM judge | 不能据此推断在比赛 50.7 万文档搜索 + EM 环境能达到同一得分 |
| README 第 144 行起；main.py 第 93、1031 行附近 | eval_50/100/200 是不同上下文长度配置；HotpotQA 单独装载评测文件 | 不把 50 当作同一份官方 50 开发题；不照搬没有本任务内部验证集的读取方式 |
| src/eval/hotpotqa.py 第 49、103、151 行起；PDF 第 30 页 | 代码包含答案解析与 F1；论文提示使用 `<answer>` 格式，有一般知识作答行为 | 比赛保持真实 hotpotqa_step finish 与官方 EM，不采用其解析/F1作评分，不将一般知识当已观察证据 |

本地 `data/` 中未找到上游说明的 HotpotQA `eval_50/100/200` 数据文件。本次使用比赛资源内的原始 HotpotQA train，不把缺失上游数据视为已复现。

本次采用的是**可迁移的记忆管理设计**：从事件增量抽取有来源的证据、按任务缺口选择技能、记录错误分支与困难案例、技能版本冻结。没有复现 MemSkill 完整 controller/PPO/designer 训练，也没有复现文章公开 distractor 实验的全部指标。

可点击源码：[HotpotQA processor](D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream/src/data_processing/hotpotqa.py:36)、[Executor](D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream/src/executor.py:43)、[MemoryItem](D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream/src/memory_bank.py:38)、[困难案例与快照](D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream/src/designer.py:28)、[HotpotQA evaluator](D:/agent_study/WSDM2027-AgenticSearch/MemSkill-upstream/src/eval/hotpotqa.py:103)。
