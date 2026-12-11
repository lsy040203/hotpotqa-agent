# 官方 baseline 最小运行

## 当前状态

- 完整 50 道 HotpotQA BM25 测试已启动但未完成：实际尝试 11 道，随后连续三道服务错误触发官方自动停止。最终 complete=false、rankable=false、score=null。已确认服务商 HTTP 402 消息为账号余额不足，需要补充余额后再继续。详见同目录 legacy_hotpotqa_benchmark_log.md。

- 已确认 Ubuntu WSL2、Docker Compose、Python 和 Git 可用。Docker Desktop 已恢复，已成功读取客户端与服务端版本。
- Docker 代理已生效，Clash Verge 使用 7897。WSL 的构建认证仍有直连问题，因此在 Windows PowerShell 构建，在 WSL 运行评测。
- 已成功构建 agentic-algorithm:cpu，包含官方指定版本的 BGE ONNX 模型。
- 官方 Agent 镜像已构建成功，系统依赖、第三方源码哈希校验及 Python 依赖检查均通过。网络中断导致旧 pip 下载不完整，新增 Dockerfile.algorithm.local / Dockerfile.official.local：升级 pip、启用断点续传、重试；官方镜像另加下载缓存。原始 Dockerfile、依赖版本、运行代码均保留。
- 在项目根目录运行 scripts/build_local.ps1 可复现本地构建；需要 Clash Verge 的 7897 端口保持开启。构建代理通过临时进程环境和 build-arg 传入。
- 官方源码已下载到 `official-source/wsdm2027-cup.github.io-main/starter-kit/`。
- Docker 镜像构建及重试均失败：连接 `auth.docker.io` 超时。自动审批拒绝了修改 Docker 代理配置，仅返回 blocked by policy；配置仍为系统代理模式，没有改动。
- 官方数据已下载并完整解压到 starter-kit 下的 data/、resources/、licenses/。
- 数据包大小为 5,584,760,943 字节；SHA256 为 5297387496f08bc3adad98091e2a8d5bcb591b76c52b8641e9ddbf7c10cfe539，与官方 SHA256SUMS 一致。
- 已确认每个领域 1,000 条轨迹和 50 个开发任务，共 3,000 条轨迹和 150 个开发任务。解压过程完成且通过压缩文件读取校验。
- WSL 下载环境 `.download-env` 已安装 huggingface_hub；Token 未写入项目文件。
- 用户提供的新模型密钥已通过 SiliconFlow 的 Qwen/Qwen3.5-9B 普通对话及工具调用测试。config.yaml 已配置服务地址、模型 ID 和 enable_thinking=false，密钥未写入配置。
- 官方 HotpotQA check 已通过：50 tasks / 1000 loaded references；检查结果在 results/containers_e95f4be4ea。
- 两道 HotpotQA BM25 测试已完整运行：complete=true、attempted_tasks=2、errors=0、score=0.0、successful_tasks=0。共调用模型 8 次，输入 28,270 tokens、输出 307 tokens，reasoning_tokens=0。两题均正常提交答案但答错；无模型调用失败。这仅是 smoke 检查（rankable=false），不是完整开发集或比赛成绩。
- 结果目录：starter-kit/results/containers_a87a38c7cd/20261204_124431_hotpotqa_65e7bea3/。summary.json 是汇总，episodes.jsonl 是逐题结果，traces.jsonl 是检索、模型、工具与环境过程。
- 第一题问刊物类型，模型提交 Sick（刊物名称），未按问题要求提交类型；第二题根据历史前身信息回答 Syracuse University，被官方评分判错。均可作为后续检索指导的 badcase，尚未改动算法。

## 1. 下载官方数据

在浏览器登录 https://huggingface.co/datasets/agentic-search-review-team/agentic-search ，申请访问，然后下载 `data-resources.zip` 和 `SHA256SUMS`。

把两个文件放在本项目目录。校验 SHA256 与文件中记录一致后，解压并把 `data/` 和 `resources/` 放入 `starter-kit/`，与 `run.py` 并列。保留压缩包中的目录结构。Windows 解压使用 7-Zip，避免资源管理器丢失长路径文件。

## 2. 进入 Ubuntu 项目目录

以下命令在 Ubuntu Bash 中执行：

```bash
cd '/mnt/c/Users/Lenovo/Documents/ChatGPT/agent竞赛/official-source/wsdm2027-cup.github.io-main/starter-kit'
```

## 3. 构建并检查

```bash
python3 docker/launch.py build
python3 docker/launch.py check --dataset hotpotqa
```

构建失败时先解决 Docker 的外网连接；check 不调用模型。

## 4. 配置模型

在 `config.yaml` 填入服务商确认支持的 Qwen3.5-9B 接口地址和精确模型 ID，并按服务商说明关闭 thinking。保持官方预算和其他模板设置。

密钥在 Ubuntu 终端隐藏输入，不粘贴到聊天、不写入源码：

```bash
read -rsp 'Model API key: ' MODEL_API_KEY
export MODEL_API_KEY
```

已核实服务商为 SiliconFlow，模型 ID 为 Qwen/Qwen3.5-9B。不要把其他模型的分数当作官方模型的可比成绩。

## 5. 两道任务最小测试

```bash
python3 docker/launch.py run --dataset hotpotqa --smoke 2 --method algorithms/baselines/bm25.py
```

检查终端给出的 `results/containers_*/` 下各任务记录与 `summary.json`。必须确认无模型调用错误且运行完整；两道任务仅用于验证流程。

跑通后再去掉 `--smoke 2` 测试 50 道 HotpotQA 开发任务，最后使用 `--dataset all` 测试全部三个领域。
