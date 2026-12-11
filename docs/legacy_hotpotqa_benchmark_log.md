# HotpotQA BM25 完整开发集测试记录

运行日期：2026-12-04。方法：官方 BM25；模型：SiliconFlow 的 Qwen/Qwen3.5-9B；关闭 thinking，保持官方任务预算。

## 运行结果

计划运行 50 道，实际尝试 11 道后，连续三道服务错误触发官方评测器自动中止。

- complete=false；rankable=false；score=null。没有有效的完整开发集成绩。
- 前 8 道均失败：4 道提交答案但答错，1 道模型提前停止，3 道达到 300 秒时间上限。
- 第 9 道三次尝试均遇到 HTTP 429；第 10、11 道返回 HTTP 402。
- 通过最小 API 请求确认 HTTP 402 的服务端消息为 `Sorry, your account balance is insufficient`，即账号余额不足。确认后未继续发起模型调用。
- 轨迹中记录 150 次 API 响应事件，其中 145 次无 failure；记录到的输入 token 合计 2,526,271，输出 token 合计 6,954。包含失败任务、重试中的调用；这不是账单金额，最终用量和费用以服务商为准。

结果目录：`official-source/wsdm2027-cup.github.io-main/starter-kit/results/containers_26cb7c4087/20261204_135024_hotpotqa_cdd21305/`。

`summary.json` 为完整性检查；`episodes.jsonl` 为逐题结果；`attempts.jsonl` 包含重试；`traces.jsonl` 包含检索、模型调用和环境过程。

## 后续条件

先补充指定服务商账号余额或提供另一个支持同一模型的可用账号，再继续测试。既有结果保留；恢复时应明确选择补测或重新完整运行，不能把这次中断结果当作正式基准。

后续算法可以优先研究重复搜索、缺少进展判断和答案类型不匹配。当前不改动官方 Agent 或其预算。
