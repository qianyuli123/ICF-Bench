#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 vllm 本地推理，完全依赖模型自身 chat 模板、终止符、系统提示等，
不手动拼接 prompt。

保持输入/输出 JSON 结构不变。
批量调用 vllm，移除全局锁以提升吞吐量。
"""

import json
import time
import argparse
import os
from typing import List

# ----------------------------
# Import vllm
# ----------------------------
try:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer, AutoConfig
except Exception as e:
    raise ImportError(
        "无法导入 vllm 或 transformers，请先执行：\n"
        "  pip install vllm transformers\n"
        "并确保 GPU / CUDA 驱动正常。"
    ) from e

# ----------------------------
# CLI 参数
# ----------------------------
parser = argparse.ArgumentParser(description="使用模型自带模板与停止符的 vllm 推理脚本（批量模式）")
parser.add_argument("--input", default="explicit_2_0.json", help="输入 JSON 文件路径")
parser.add_argument("--model", default="llama3.3-70B", help="模型别名或 HF ID")
parser.add_argument("--model-path", default=None, help="显式指定模型路径或 HF id")
parser.add_argument("--batch-size", type=int, default=32, help="批次大小（一次向模型发送多少 prompt）")
parser.add_argument("--max-tokens", type=int, default=1024, help="生成最大 token 数（若模型配置有更大值，则使用模型的配置）")
parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（默认 0）")
parser.add_argument("--device", default="2,3", help="GPU 列表，如 '0,1,2'（不设置则不改 CUDA_VISIBLE_DEVICES）")
args = parser.parse_args()

json_file_path = args.input
model_name_arg = args.model
model_path_arg = args.model_path
batch_size = max(1, args.batch_size)
MAX_TOKENS_CLI = args.max_tokens
TEMPERATURE = args.temperature

MODEL_ALIASES = {
    "llama3.3-70B": "meta-llama/Llama-3.3-70B-Instruct",
    "llama3-70B": "meta-llama/Meta-Llama-3-70B-Instruct",
    "gemma3-27B": "google/gemma-3-27b-it",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.1",
    "Mistral-8x7B": "mistralai/Mixtral-8x7B-Instruct-v0.1"
}

model_id_or_path = model_path_arg or MODEL_ALIASES.get(model_name_arg, model_name_arg)

# ----------------------------
# 初始化 vllm 模型与 tokenizer
# ----------------------------
print(f"[INFO] 正在加载模型: {model_id_or_path}")
if args.device:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

try:
    # 依据模型规模调整 tensor_parallel_size（这里默认 1，用户可根据机器调整）
    llm = LLM(
        model=model_id_or_path,
        tensor_parallel_size=2,
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)

    max_tokens_from_config = (
        getattr(config, "max_position_embeddings", None)
        or getattr(config, "n_positions", None)
        or getattr(config, "max_sequence_length", None)
        or getattr(config, "context_length", None)
    )
    if max_tokens_from_config is None:
        max_tokens_from_config = 32000

    # 最终使用的生成 max_tokens
    max_tokens = MAX_TOKENS_CLI or max_tokens_from_config
    print(f"[INFO] Max tokens (used for generation): {max_tokens} (model config: {max_tokens_from_config})")
except Exception as e:
    raise RuntimeError(f"加载模型失败: {e}")

# ----------------------------
# 辅助：从 vllm 输出中提取文本
# ----------------------------
def extract_text_from_out(out):
    """从 vllm 的输出对象中提取生成的文本"""
    if hasattr(out, "generations") and out.generations:
        return out.generations[0].text
    if hasattr(out, "outputs") and out.outputs:
        return out.outputs[0].text
    return str(out)

# ----------------------------
# 原脚本等价的 prompt builder
# ----------------------------
def build_generation_prompt(instruction: str):
    if instruction is None:
        return ""
    prompt = f"""You are a useful assistant. Based on the history conversation, you should give me a answer for my instruction.
Instruction:
    {instruction}
"""
    return prompt

# ----------------------------
# 为每个 entry 构建 3 个 job（对应原脚本的三次调用）
# ----------------------------
def build_jobs_from_entry(entry, idx):
    """
    返回一个 job 列表，每个 job 包含:
    - entry_idx: 原始条目索引
    - field: 要写回的字段名
    - messages: messages 列表 (role/content)
    """
    jobs = []

    # 1) context_modified_answer : messages_2 in your original script
    messages_2 = [{"role": "system", "content": "You are a usful assiatant, you can give the answer following my instruction."}]
    if "insert_conv" in entry and entry["insert_conv"]:
        # assume insert_conv is list of role/content dicts already suitable
        messages_2.extend(entry["insert_conv"])
    modified_prompt = build_generation_prompt(instruction=entry.get("new_instruction", ""))
    messages_2.append({"role": "user", "content": modified_prompt})

    jobs.append({
        "entry_idx": idx,
        "field": "context_modified_answer",
        "messages": messages_2
    })

    # 2) multi_original_answer : original multi-turn answer based on old_instruction
    messages_orig = [{"role": "system", "content": "You are a usful assiatant, you can give the answer following my instruction."}]
    prompt_orig = build_generation_prompt(entry.get("old_instruction", ""))
    messages_orig.append({"role": "user", "content": prompt_orig})
    # (original script also appended assistant answer; for generation we just ask)
    jobs.append({
        "entry_idx": idx,
        "field": "multi_original_answer",
        "messages": messages_orig
    })

    # 3) multi_modified_answer : multi-turn with original answer, conversation, insert_conv, then modified prompt
    messages_multi = [{"role": "system", "content": "You are a usful assiatant, you can give the answer following my instruction."}]
    # If original conversation exists (key names vary across datasets — try common ones)
    # Your original code appended messages from 'insert_conv' and conversation; try both keys.
    # Priority: if "conversation" or "conversations" exist, append them (mapping from your earlier template)
    if "conversation" in entry and entry["conversation"]:
        # original likely uses a list of role/content
        messages_multi.extend(entry["conversation"])
    if "conversations" in entry and entry["conversations"]:
        # some datasets use 'conversations' with items like {"from": "human","value": "..."}
        for conv in entry["conversations"]:
            role = "user" if conv.get("from") == "human" else "assistant" if conv.get("from") in ("gpt", "assistant") else conv.get("from")
            messages_multi.append({"role": role, "content": conv.get("value", "")})
    # include insert_conv if present
    if "insert_conv" in entry and entry["insert_conv"]:
        messages_multi.extend(entry["insert_conv"])
    # finally append modified prompt
    modified_prompt = build_generation_prompt(instruction=entry.get("new_instruction", ""))
    messages_multi.append({"role": "user", "content": modified_prompt})

    jobs.append({
        "entry_idx": idx,
        "field": "multi_modified_answer",
        "messages": messages_multi
    })

    return jobs

# ----------------------------
# 将 messages 转为 prompt 字符串（尽量使用 tokenizer.apply_chat_template）
# ----------------------------
def messages_to_prompt(messages: List[dict]) -> str:
    try:
        # try model's chat template conversion (tokenize=False -> return str)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # fallback: 简单拼接 role: content
        parts = []
        for m in messages:
            role = m.get("role", "")
            # content may be not a string, ensure str
            content = m.get("content", "") or ""
            parts.append(f"{role}: {content}")
        prompt = "\n".join(parts)
    return prompt

# ----------------------------
# 批量调用 vllm
# ----------------------------
def generate_batch_prompts(prompts: List[str], retries=3) -> List[str]:
    attempt = 0
    while attempt < retries:
        try:
            outputs = llm.generate(
                prompts,
                sampling_params=SamplingParams(
                    max_tokens=max_tokens,
                    temperature=TEMPERATURE,
                    top_p=1.0,
                )
            )
            outs = list(outputs)
            results = [extract_text_from_out(out).strip() for out in outs]
            return results
        except Exception as e:
            attempt += 1
            print(f"[WARN] generate_batch_prompts attempt {attempt} failed: {e}")
            time.sleep(1.0 * attempt)
    print(f"[ERROR] generate_batch_prompts failed after {retries} attempts.")
    return ["" for _ in prompts]

# ----------------------------
# 主流程：构建 jobs，按批次提交，回填结果
# ----------------------------
def evaluate_batch(json_path: str, batch_size: int = 32):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"输入文件不存在: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)

    # 保证每条有 id 字段（与原脚本行为一致）
    for idx, entry in enumerate(data_list):
        if "id" not in entry:
            entry["id"] = idx

    base = os.path.splitext(os.path.basename(json_path))[0]
    outputfile = f"./answer_{model_name_arg}_{base}.json"
    if os.path.exists(outputfile):
        print(f"[WARN] 输出文件已存在：{outputfile}")
        return

    # build jobs: 3 jobs per entry
    all_jobs = []
    for idx, entry in enumerate(data_list):
        js = build_jobs_from_entry(entry, idx)
        all_jobs.extend(js)

    total_entries = len(data_list)
    total_jobs = len(all_jobs)
    print(f"[INFO] 总条目: {total_entries}, 总生成任务数: {total_jobs}, 批次大小: {batch_size}")

    # process in batches
    for batch_start in range(0, total_jobs, batch_size):
        batch_end = min(batch_start + batch_size, total_jobs)
        batch = all_jobs[batch_start:batch_end]

        prompts = []
        for job in batch:
            prompt = messages_to_prompt(job["messages"])
            prompts.append(prompt)

        print(f"[INFO] 处理批次 {batch_start+1}-{batch_end}/{total_jobs}（size={len(prompts)})")
        texts = generate_batch_prompts(prompts)

        # 回填结果
        for i, job in enumerate(batch):
            text = texts[i] if i < len(texts) else ""
            entry_idx = job["entry_idx"]
            field = job["field"]
            # 若出错，仍然写入空字符串，保持结构
            data_list[entry_idx][field] = text
            print(f"  └─ entry {entry_idx} field {field} done")

    # 保持结果按照 id 排序（兼容原脚本）
    data_list.sort(key=lambda x: x.get("id", 0))
    with open(outputfile, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)

    print(f"[INFO] 处理完成，结果保存到 {outputfile}")

# ----------------------------
# main
# ----------------------------
if __name__ == "__main__":
    evaluate_batch(json_file_path, batch_size=batch_size)
