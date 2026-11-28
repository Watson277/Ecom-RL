# Ecom-RL 数据卡片（Data Card）

本目录包含 Ecom-RL 三个方法所使用的完整 SFT 轨迹数据集与官方 Retail RL 任务划分，均严格排除官方 `test-40` 测试集，确保零数据泄漏。

---

## 1. 方法 1 纯 Non-CoT SFT 数据集（`data/sft_qwen3_4b_non_cot/`）

| 字段 | 说明 |
| :--- | :--- |
| **定位** | 面向裸基座 `Qwen3-4B-Base` 的纯 Non-CoT（无 `<think>`、无 `think` 工具）多轮工具调用冷启动数据集 |
| **Teacher 与环境** | `glm-5.3-flash` 在官方冻结 `tau2-bench` Retail（16 工具）与原生 `UserSimulator` 下交互采样 |
| **轨迹规模** | **853 条唯一验收轨迹** = 官方 `train60` 多次采样 **280 条** + 程序合成 LLM-User Retail **573 条** |
| **样本规模** | **7,646 条决策样本**，有效监督目标 **521,229 tokens**，最长单样本 **13,808 tokens**（上限 16,384） |
| **严格防泄漏** | 显式排除全部 `official_dev14`（14 题）与 `official_test40`（40 题），排除列表与哈希锁定于 `manifest.json` |
| **质量门禁** | 每条收录轨迹均通过：① 官方 `EvaluationType.ALL` 得 `1.0`；② 实时 + 持久化双 DB Replay 一致；③ 3 点 GLM 质量审计（身份认证、写操作前明确授权、回复与工具结果一致） |
| **存储与压缩** | `train.jsonl.gz` 为原 `101.0 MB` `train.jsonl` 的无损 `gzip -9` 压缩版（仅 **2.61 MB**），解压后 SHA-256 与原始导出逐字节一致（见 `report.json`） |

### 文件清单
- `train.jsonl.gz`：完整 7,646 条决策样本（每行一条 JSON，含 `episode_id`, `source`, `task_id`, `step_id`, `weight`, `sqrt_weight`, `prompt_messages`, `completion_message`, `tool_schema_ref`）。
- `sample_10.jsonl`：前 10 条明文 JSONL 样例，便于直接在 GitHub 网页预览数据结构。
- `selected_episodes.json`：853 条唯一收录轨迹的来源、任务 ID、决策数与转录本 SHA-256 指纹。
- `retail_tools.json`：冻结的官方 16 个原生 Retail 工具 OpenAI JSON Schema。
- `manifest.json` / `report.json`：构造契约、排除题目 ID 列表与文件校验和。

### 构造阶段的 2 项关键数据修复
1. **自然英文姓氏替换**：修复程序合成用户姓氏带十六进制尾缀（如 `Emma Leec2110f`）导致 LLM UserSimulator 省略尾缀而认证失败的问题。
2. **写任务评价口径对齐**：合成写操作任务采用严格 `RewardType.DB` + 3 点 GLM 质量审计（避免脆弱子串 `COMMUNICATE` 误杀），信息查询与转人工任务保留原有精确检查。修复后先导实验通过率从 `3/6 (50%)` 提升至 **`8/8 (100%)`**。

### 快速读取示例
```python
import gzip, json

with gzip.open("data/sft_qwen3_4b_non_cot/train.jsonl.gz", "rt", encoding="utf-8") as f:
    sample = json.loads(next(f))
print(sample["episode_id"], len(sample["prompt_messages"]), sample["completion_message"])
```

---

## 2. 官方 Retail RL 任务划分（`data/rl_splits/`）

| 文件 | 适用方法 | 任务数 | 说明 |
| :--- | :---: | :---: | :--- |
| `official_train60.jsonl` | 方法 1 (Stage 3 GRPO) | 60 | 从官方 `train` 74 题中划出的训练集（与 `official_dev14` 互斥） |
| `official_dev14.jsonl` | 方法 1 (Stage 2 选模) | 14 | 独立开发验证集，绝不进入 SFT 或 GRPO 训练 |
| `retail_train.parquet` | 方法 2 & 3 (`verl` GRPO) | 74 | 官方完整 `train` 74 题（`verl` AgentLoop 标准 Parquet 格式） |
| `retail_test.parquet` | 离线评测参考 | 40 | 官方 `test` 40 题，**严格禁止**进入任何训练或提示调优 |
