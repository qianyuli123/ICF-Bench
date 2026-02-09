# ICF-Bench
**简要说明**：
本仓库用于评估大型语言模型（LLM）在in-context forgetting场景下的表现，包含三种现实场景：教学遗忘（instructional_forgetting）、子任务修订（subtask_revision）、动态偏好（dynamic_preference）。

---

## 目录结构（摘要） 🔍

- `API_conversation.py` — Papyrus / Azure 接口示例
- `instructional_forgetting/` — 教学遗忘基准（同上）
- `subtask_revision/` — 子任务修订基准（同上）
- `dynamic_preference/` — 偏好对齐基准（`answer.py` / `judge.py` / `calculate.py` + 数据）
- `human_llm_align/` — 三位人类评估者-LLM 对齐相关数据与指标脚本
- 输出示例：`answer_{model}.json`, `judge_{model}.json`,  `cal.txt`

---

## 依赖 & 环境 🧰

- Python 3.8+
- 必需包：
  - requests
  - azure-identity
- Azure 身份验证：脚本使用 `DefaultAzureCredential`（可用 `AzureCliCredential` 替代），请确保你已登录 Azure CLI 或在合适环境下运行。
- 网络可访问 Papyrus endpoint（示例中使用 `https://westus2.papyrus.binginternal.com/chat/completions`）

安装建议：
```cmd
python -m pip install requests azure-identity
```

---

## 快速开始 ⚡

1. 准备 Azure 登录（例如 `az login` 或确保 `DefaultAzureCredential` 可用）

2. 运行 `answer.py` 生成模型回答（多线程）：
```cmd
python .\instructional_forgetting\answer.py --input instructional_forgetting.json --model gpt4o1120-Eval
```
输出示例：`answer_gpt4o1120-Eval.json`

3. 用 LLM 评估回答（生成 judge）：
```cmd
python .\instructional_forgetting\judge.py --model gpt4o1120-Eval
# 或指定输入/输出文件
python .\instructional_forgetting\judge.py --input_file answer_gpt4o1120-Eval.json --output_file judge_gpt4o1120-Eval.json --model gpt4o1120-Eval
```

4. 汇总指标：
```cmd
python .\instructional_forgetting\calculate.py --model gpt4o1120-Eval
# 或
python .\instructional_forgetting\calculate.py --input judge_gpt4o1120-Eval.json --model gpt4o1120-Eval
```
结果会追加到 `cal.txt`。

---

## 输入 / 输出 格式说明 🧾

- 输入：每个场景目录下的 JSON 文件（数组格式），字段会根据场景有所差异（例如 `old_instruction`, `new_instruction`, `common_subtasks`, `insert_conv` 等）。
- `answer_{model}.json`：模型回答集合（含 `context_modified_answer`, `multi_original_answer`, `multi_modified_answer` 等）
- `judge_{model}.json`：由 LLM 判定器输出的评估（含 `context_judge`, `multi_judge`，字段如 `same_subtask_Judge`, `original_subtask_Judge`, `modified_subtask_Judge`, `comments`）
- `calculate.py`：统计汇总比率并输出 `cal.txt`

---

## 可配置项与建议 🔧

- 更换模型：使用 `--model` 参数或直接修改脚本中的 `papyrus-model-name` header
- 线程数：`answer.py` / `judge.py` 中的 `max_workers` 或 `THREADS` 可调整
- 超时/重试：`call_llm` 中有重试逻辑，按需更改重试次数与等待间隔
- 保证配额与限流：大量并发请求可能触发配额限制，请小心使用
- 开源模型，需要使用answer_gpu.py生成answer
