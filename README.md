# Ecom-RL：面向 $\tau^3$-bench Retail 的多轮电商客服智能体强化学习基准与算法库

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-blue">
  <img alt="verl" src="https://img.shields.io/badge/verl-0.6.1-brightgreen">
  <img alt="tau2-bench" src="https://img.shields.io/badge/tau2--bench-Retail%2016%20Tools-orange">
  <img alt="Model" src="https://img.shields.io/badge/Backbone-Qwen3--4B%20(Base%20%2F%20Instruct)-purple">
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-lightgrey">
</p>

**Ecom-RL** 是一个面向官方 **$\tau^3$-bench / `tau2-bench` Retail**（原生 16 工具、严格内存数据库状态校验与自然语言断言裁判）的多轮工具调用 Agentic RL 开源项目。本项目在统一的纯 **Non-CoT** 交互协议与 `verl 0.6.1` 框架下，系统性地实现并横向对比了 **3 种 4B 规模的后训练方法**：

1. **方法 1（`Base → SFT → GRPO`）**：从零协议能力的裸基座 `Qwen3-4B-Base`（`test-40 = 0.0%`）出发，经 `glm-5.3-flash` 纯 Non-CoT 轨迹合成（853 条轨迹 / 7,646 决策）、**LoRA + 6 个共享协议 Token 行解冻 SFT**、双精度无损合并，再经 60 轮在线 LoRA GRPO（混合胜负覆盖采样 + 协议错误计零 + 三阶段零近似系统加速 `31.6m → 13.2m`/轮）。
2. **方法 2（`Instruct → Run 1 Dr. GRPO`）**：直接基于 `Qwen3-4B-Instruct-2507` 执行 60 步多轮 **Dr. GRPO**（去除组内标准差归一化 + DAPO Clip-Higher `0.20/0.28` + 增量 Chat Template 严格 Token 掩码 + 纯二值终局 `0/1` 奖励）。
3. **方法 3（`Instruct → Run 2 KL-Anchored + Anti-Collapse Shaped GRPO`）**：针对方法 2 的策略遗忘、偷懒转人工与 `ALL-0` 死组坍缩问题，引入 **LoRA `ref_in_actor` 零显存增量 KL 锚定**（`low_var_kl, coef=0.03`）、**低学习率预热与余弦退火**，以及防 Reward Hacking 的**两层有界可验证奖励**（成功 `[0.94, 1.00]` vs 失败 `[-0.30, 0.30]`，断层 `≥ 0.64`，零梯度死组率从 **`38.3%` 降至 `8.3%`**）。

---

## 一、三方法总体架构

```mermaid
flowchart TB
    ENV["官方冻结 τ³-bench / tau2-bench Retail 环境<br/>16 原生工具 · 隔离内存 DB · glm-5.3-flash UserSim & NL Judge · 纯 Non-CoT"]

    subgraph M1["方法 1：Qwen3-4B-Base (SFT → GRPO)"]
        B0["Qwen3-4B-Base 裸基座<br/>test-40: 0.0%"]
        S1["Stage 1: Non-CoT 轨迹合成<br/>853 轨迹 / 7,646 决策 (train60+合成)"]
        S2["Stage 2: LoRA(r=64) + 6 协议 Token 行 SFT<br/>step-0750 双门禁精确合并"]
        G1["Stage 3: 60 轮在线 LoRA GRPO (train60)<br/>混合覆盖采样 · 协议计零 · 变长 FA2 打包 2.4× 加速"]
        B0 --> S1 --> S2 --> G1
    end

    subgraph M23["方法 2 & 3：Qwen3-4B-Instruct-2507 (直接多轮 GRPO)"]
        I0["Qwen3-4B-Instruct-2507<br/>test-40 (t=4): Pass^1 51.25%"]
        R1["方法 2 (Run 1): Standard Dr. GRPO (train74)<br/>Clip-Higher 0.20/0.28 · 无 KL · 纯 0/1 终态奖励"]
        R2["方法 3 (Run 2): KL + Anti-Collapse Shaped GRPO (train74)<br/>ref_in_actor KL=0.03 · Cosine LR · 两层可验证奖励"]
        I0 --> R1
        I0 --> R2
    end

    ENV --> M1
    ENV --> M23
    G1 --> EVAL["官方 test-40 四轮稳定性终评 (t=4, 160 局/模型)<br/>Pass^1..Pass^4 · Pass@4 · DB Match · Write Acc · NL Pass"]
    R1 --> EVAL
    R2 --> EVAL
```

---

## 二、核心实验结果对比（官方 `test-40`）

### 2.1 四轮稳定性与能力上限主表（`test-40 × 4 trials = 160 局/模型`）

| 方法 / 模型 | 起点模型 | 训练划分 | 单次扫测峰值 (`t=1`) | **Pass^1** *(Avg@4)* | **Pass^2** | **Pass^3** | **Pass^4** *(4/4 全稳过)* | **Pass@4** *(≥1/4 上限)* | 题目分布 (`4/4` / 波动 / `0/4`) | 相对起点增益 (`Pass^1` / `Pass@4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Bare Base* | `Qwen3-4B-Base` | — | `0.0%` (0/40) | `0.00%` | `0.00%` | `0.00%` | `0.00%` (0) | `0.00%` (0) | `0 / 0 / 40` | — |
| *SFT 冷启动* (`step-0750`) | `Qwen3-4B-Base` | `train60`+合成 | `57.5%` (23/40) | `55.00%` | `37.50%` | `28.12%` | `22.50%` (9) | `85.00%` (34) | `9 / 25 / 6` | 基线（相对裸 Base `+55.0%`） |
| **方法 1：Base SFT→GRPO (`step_40`)** | `Qwen3-4B-Base` | `train60` | 🏆 **`70.0%` (28/40)** | **`58.13%`** | `40.00%` | `30.00%` | `25.00%` (10) | `87.50%` (35) | `10 / 25 / 5` | **`+3.13%` / `+2.50%`** *(vs SFT，全 k 占优)* |
| *Instruct 基线* (`Step 0`) | `Qwen3-4B-Instruct` | — | `57.5%` (23/40) | `51.25%` | `41.67%` | `37.50%` | `35.00%` (14) | `70.00%` (28) | `14 / 14 / 12` | 基线 |
| **方法 2：Instruct Run 1 Dr.GRPO (`step_60`)** | `Qwen3-4B-Instruct` | `train74` | `60.0%` (24/40) | 🏆 **`60.62%`** | 🏆 **`45.42%`** | `36.25%` | `30.00%` (12) | `85.00%` (34) | `12 / 22 / 6` | **`+9.37%` / `+15.00%`** *(DB `63.1%`, Write `65.4%`)* |
| **方法 3：Instruct Run 2 KL+Shaped (`step_60`)** | `Qwen3-4B-Instruct` | `train74` | `60.0%` *(s55: 62.5%)* | **`59.38%`** | `42.92%` | `35.00%` | `30.00%` (12) | 🏆 **`90.00%` (36)** | `12 / 24 / 4` | **`+8.13%` / `+20.00%`** *(`0/4` 死题仅剩 4 题)* |

> **评测口径透明说明**：三组实验均在完全相同的官方 40 道 Retail `test` 题、`temperature=0.0`、`glm-5.3-flash` UserSimulator & NL Judge 下完成；其中方法 1 使用自研 `ecom_rl.base_sft_grpo.eval.passk`（`max_steps=200`, `seeds=[300..303]`, 单轮生成上限 1,024 tok），方法 2/3 使用原生 `tau2 run` CLI（`max_steps=50`, `seed=42`, `--num-trials 4`, 单轮上限 2,048 tok）。跨路线对比应优先观察**各自相对起点基线的净增益**与稳定性结构。

### 2.2 实验结果可视化

#### （1）四轮终评 `Pass^k` / `Pass@4` 与逐题稳定性分布
![三方法四轮稳定性与能力上限对比](assets/three_methods_passk_comparison.png)

#### （2）60 轮训练 Checkpoint 扫测演化与 `t=4` 黄金校准
![训练演化曲线与四轮黄金校准](assets/training_sweeps_curves.png)

#### （3）系统加速（`2.4×` 零近似）与 Anti-Collapse 分层奖励死组救活（`38.3% → 8.3%`）
![核心系统优化与算法改进消融实证](assets/engineering_ablations.png)

---

## 三、核心算法与工程创新摘要

| 维度 | 核心改进 | 实现模块 | 实测收益 |
| :--- | :--- | :--- | :--- |
| **裸基座协议解锁** | 解冻绑定 `embed_tokens`/`lm_head` 上 6 个协议 Token 行（FP32 master 参数，`lr=1e-3`）配合 LoRA (`r=64/α=128`) | `ecom_rl/common/protocol_tokens.py`<br>`ecom_rl/base_sft_grpo/sft/` | `Qwen3-4B-Base` `test-40` 从 `0.0%` 跃升至 `57.5%`，双精度合并 Top-1 一致率 `100%` |
| **防格式退化与混合覆盖** | 协议/语法错误显式计零（`score_protocol_failures_zero=true`）+ 无效槽位补采 + 动态重采 + 覆盖窗口限频（`mixed-batch-coverage-v1`） | `ecom_rl/base_sft_grpo/grpo/{buffer,dynamic,refill,agent_loop}.py` | 60/60 轮 100% 有效更新，55/60 题产出混合组，`MODEL_ERROR` 低至 `0~1/40` |
| **零近似系统提速 `2.4×`** | Phase B：2 Worker × 16 协程 + `threading.local()` 路由去锁 + `BoundedSemaphore(6)`；Phase C：跨卡按长交错均衡 + 跳过冗余 `old_log_prob`/熵 + 变长 FA2 打包 | `ecom_rl/base_sft_grpo/grpo/{episode,core,worker,response_logits}.py` | 单轮均时 **`31.6m → 13.2m`**，数值差 **`0.000000`**，3×RTX 5090 显存峰值 `23.08 GiB` |
| **增量分词精确 Mask** | `Tau2RetailAgentLoop` 逐轮增量编码并补齐 `<|im_end|>\n`，严格只对 Agent 输出置 `mask=1`，外部 API 故障整条置 `mask=0` | `ecom_rl/instruct_grpo/agent_loop.py` | 1,920 轨迹训练/推理逐字节对齐，外部 API 波动零污染梯度 |
| **Anti-Collapse 分层可验证奖励** | 成功层 `[0.94, 1.00]`、失败层 `[-0.30, 0.30]`（`ActionRecall` + 工具报错惩罚 + 偷懒转人工 `-0.15`），`≥ 0.64` 断层防 Hacking + `ref_in_actor` 零显存 KL | `ecom_rl/instruct_grpo/reward_shaping.py` | 零梯度死组率 **`38.3% → 8.3%`**，`Pass@4` 推高至 **`90.0%` (36/40)**，回退题更少 |

---

## 四、仓库结构

```text
Ecom-RL/
├── README.md                          # 本文档：三方法全景对比与复现指南
├── LICENSE                            # Apache-2.0 开源协议
├── pyproject.toml                     # 统一包配置与依赖锁定
├── .env.example                       # 环境变量模板（API Key / 路径占位符）
├── assets/                            # 基于真实评测汇总生成的高清对比图
│   ├── three_methods_passk_comparison.png
│   ├── training_sweeps_curves.png
│   └── engineering_ablations.png
├── configs/                           # 脱敏、路径参数化（${ECOM_RL_ROOT}）的核心超参配置
│   ├── official_retail_glm.json       # 官方 UserSimulator / NL Judge 参数
│   ├── scenarios_v1.json              # Stage 1 合成场景配置
│   ├── method1_sft_qwen3_4b.json      # 方法 1 Stage 2 SFT 配置
│   ├── method1_grpo_qwen3_4b.yaml     # 方法 1 Stage 3 GRPO 配置（含 Phase B/C 加速）
│   ├── method1_agent_loops.yaml       # 方法 1 AgentLoop 注册配置
│   ├── method2_instruct_grpo_run1.yaml # 方法 2 (Run 1) Dr. GRPO 配置
│   ├── method2_agent_loop_run1.yaml   # 方法 2 AgentLoop 配置（纯 0/1 奖励）
│   ├── method3_instruct_grpo_run2.yaml # 方法 3 (Run 2) KL + Cosine + Shaped GRPO 配置
│   └── method3_agent_loop_run2.yaml   # 方法 3 AgentLoop 配置（Anti-Collapse 分层奖励）
├── data/
│   ├── README.md                      # 数据卡片（来源、防泄漏校验与 SHA-256 哈希）
│   ├── sft_qwen3_4b_non_cot/          # 853 轨迹 / 7,646 决策 Non-CoT SFT 数据集
│   │   ├── train.jsonl.gz             # 无损压缩完整数据集（101 MB → 2.61 MB）
│   │   ├── sample_10.jsonl            # 10 条明文样本预览
│   │   ├── selected_episodes.json     # 853 条收录轨迹来源索引
│   │   ├── retail_tools.json          # 原生 16 工具 JSON Schema
│   │   ├── manifest.json              # 合成契约与防泄漏清单（排除 dev14/test40）
│   │   └── report.json                # 统计指标与文件 SHA-256 校验和
│   └── rl_splits/                     # 官方 Retail 训练/验证/测试划分（零泄漏）
│       ├── official_train60.jsonl     # 方法 1 官方 60 题训练池
│       ├── official_dev14.jsonl       # 方法 1 官方 14 题独立验证池
│       ├── retail_train.parquet       # 方法 2/3 verl 格式官方 74 题训练池
│       └── retail_test.parquet        # 方法 2/3 verl 格式官方 40 题测试池
├── ecom_rl/
│   ├── common/                        # 共享协议、6 协议 Token、tau2 适配、API 客户端、合成场景
│   ├── base_sft_grpo/                 # 方法 1：sft/（合成、DDP SFT、双门禁合并）、grpo/、eval/
│   └── instruct_grpo/                 # 方法 2 & 3：Tau2RetailAgentLoop、Anti-Collapse 奖励、分析器
└── manifests/                         # 锁定 tau2-bench Retail 契约与划分哈希
```

---

## 五、环境准备与复现指南（标准 CLI 示例）

> 本仓库不包含模型权重、运行日志或服务器绑定的 `.sh` 脚本；所有路径均通过 `ECOM_RL_ROOT`（默认当前仓库根目录）参数化。

### 5.1 安装依赖与配置密钥

```bash
# 1. 创建 Python 3.12 环境并安装核心依赖（固定 tau2-bench commit 4ce7c03 与 verl==0.6.1）
pip install -e ".[train,dev]"

# 2. 准备环境变量（填入你自己的智谱 / OpenAI 兼容 API Key）
cp .env.example .env
set -a && source .env && set +a
export ECOM_RL_ROOT="$(pwd)"

# 3. 准备基座模型至 models/ 目录（从 Hugging Face / ModelScope 下载）
#    - models/Qwen3-4B-Base
#    - models/Qwen3-4B-Instruct-2507
```

### 5.2 方法 1：`Qwen3-4B-Base` 纯 Non-CoT `SFT → GRPO`

```bash
# (可选) 重新合成 Non-CoT 轨迹；或直接使用仓库自带的 data/sft_qwen3_4b_non_cot/train.jsonl.gz
python -m ecom_rl.base_sft_grpo.sft.synthesize --workers 12

# Stage 2: 3 卡 DDP LoRA(r=64) + 6 个共享协议 Token 行 SFT（支持直接读取 train.jsonl.gz）
torchrun --nproc_per_node=3 -m ecom_rl.base_sft_grpo.sft.train \
  --config configs/method1_sft_qwen3_4b.json

# Stage 2.5: 双门禁（FP32 SDPA + BF16 FA2）权重合并与逐位校验
python -m ecom_rl.base_sft_grpo.sft.merge \
  --config configs/method1_sft_qwen3_4b.json \
  --checkpoint artifacts/method1/sft-qwen3-4b-base/checkpoint-0750 \
  --output artifacts/method1/sft_merged/step-0750

# Stage 3: 3 卡在线 LoRA GRPO（先 --check-only 检查就绪门禁，去掉参数正式训练）
python -m ecom_rl.base_sft_grpo.grpo.main --config configs/method1_grpo_qwen3_4b.yaml --check-only
python -m ecom_rl.base_sft_grpo.grpo.main --config configs/method1_grpo_qwen3_4b.yaml

# Stage 4: 官方 test-40 评测与 4 试验 pass^k / pass@k 稳健性评测
python -m ecom_rl.base_sft_grpo.eval.official_eval \
  --split test40 \
  --model artifacts/method1/sft_merged/step-0750/model \
  --adapter artifacts/method1/grpo-train60/global_step_40/actor/lora_adapter \
  --output artifacts/eval/method1_step40 --gpus 0,1,2 --seed 300
```

### 5.3 方法 2 & 方法 3：`Qwen3-4B-Instruct-2507` 直接多轮 GRPO

```bash
# (可选) 重新生成 verl parquet 划分（仓库 data/rl_splits/ 已内置）
python -m ecom_rl.instruct_grpo.prepare_data

# 方法 2 (Run 1): Standard Multi-Turn Dr. GRPO（纯二值 0/1 奖励、无 KL）
python -m verl.trainer.main_ppo \
  --config-path "$ECOM_RL_ROOT/configs" \
  --config-name method2_instruct_grpo_run1

# 方法 3 (Run 2): KL-Anchored + Low-LR Cosine + Anti-Collapse Verifiable Shaped GRPO
python -m verl.trainer.main_ppo \
  --config-path "$ECOM_RL_ROOT/configs" \
  --config-name method3_instruct_grpo_run2

# 离线评测结果分析（单轮失误归因 + 多轮 Pass^k / Pass@k 汇总）
python -m ecom_rl.instruct_grpo.analyze_eval path/to/eval_output/results.json
```

> **提示**：`verl 0.6.1` 启动方法 2 / 3 时，也可按标准 Hydra CLI 覆写参数（例如 `trainer.n_gpus_per_node=2`、`actor_rollout_ref.rollout.agent.agent_loop_config_path=configs/method3_agent_loop_run2.yaml`），具体完整超参请查阅 `configs/method2_instruct_grpo_run1.yaml` 与 `configs/method3_instruct_grpo_run2.yaml`。

---

## 六、数据集说明与核心方法论要点

- **数据集卡片**：详见 [**`data/README.md`**](data/README.md)（853 条 Non-CoT 轨迹构造细节、2 项数据修复、严格防泄漏证明与校验和）。
- **核心结论摘要**：
  1. **裸 Base 解锁可行**：解冻 6 个共享协议 Token 行（FP32）+ LoRA SFT 将裸基座 `test-40` 从 `0.0%` 推至 `57.5%`，在线 GRPO 进一步推至单种子峰值 **`70.0%`**，并在 4 试验下实现 `Pass^1..Pass^4` 与 `Pass@4` 全维度占优。
  2. **两种死组治理范式互补**：方法 1 通过采样侧动态覆盖（`mixed-batch-coverage-v1`）保持纯 `{0,1}` 目标下 100% 有效更新；方法 3 通过奖励侧 Anti-Collapse 分层奖励零额外裁判成本将死组率由 `38.3%` 降至 `8.3%`，把 `Pass@4` 推高至 **`90.0%` (36/40)**。
  3. **多轮 `Pass^k` 选模不可替代**：方法 3 单轮峰值 `Step 55 (62.5%)` 在 `t=4` 终评回落至 `50.0%`，而余弦收官的 `Step 60` 稳定在 `59.38%` / `Pass@4=90.0%`，说明小样本多轮 Agent 基准必须以多轮 `Pass^k` 选模。

---

## 七、致谢与开源协议

本项目基于以下优秀开源项目构建，特此致谢：
- [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)（$\tau^3$-bench / `tau2-bench` Retail 官方环境与评测器，MIT License）
- [volcengine/verl](https://github.com/volcengine/verl)（`verl 0.6.1` 分布式强化学习与异步 `AgentLoop` 框架，Apache-2.0 License）
- [QwenLM/Qwen3](https://github.com/QwenLM/Qwen3)（`Qwen3-4B-Base` 与 `Qwen3-4B-Instruct-2507` 基座模型）

本仓库源代码采用 **Apache-2.0** 协议开源，详见 [`LICENSE`](LICENSE)。
