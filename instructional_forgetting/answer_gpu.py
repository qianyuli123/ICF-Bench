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
parser.add_argument("--input", default="explicit_1_0.json", help="输入 JSON 文件路径")
parser.add_argument("--model", default="llama3.3-70B", help="模型别名或 HF ID")
parser.add_argument("--model-path", default=None, help="显式指定模型路径或 HF id")
parser.add_argument("--batch-size", type=int, default=1000, help="批次大小（一次向模型发送多少 prompt）")
parser.add_argument("--max-tokens", type=int, default=1024, help="生成最大 token 数（若模型配置有更大值，则使用模型的配置）")
parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（默认 0）")
parser.add_argument("--device", default="0,1,2,3,4,5,6,7", help="GPU 列表，如 '0,1,2'")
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
    llm = LLM(
        model=model_id_or_path,
        tensor_parallel_size=8,
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    # 加载配置
    # config = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)

    # max_tokens_from_config = (
    #     getattr(config, "max_position_embeddings", None)
    #     or getattr(config, "n_positions", None)
    #     or getattr(config, "max_sequence_length", None)
    #     or getattr(config, "context_length", None)
    # )
    # if max_tokens_from_config is None:
    max_tokens = 32000

    # 最终使用的生成 max_tokens
    # max_tokens = MAX_TOKENS_CLI or max_tokens_from_config
    # print(f"Max tokens (used for generation): {max_tokens} (model config: {max_tokens_from_config})")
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
# 构建所有待生成的 prompt
# ----------------------------
def build_jobs(data_list):
    """
    为每条 entry 构建两个任务：
    1. 有遗忘指令（instruction_forget_reply）
    2. 无遗忘指令（instruction_noforget_reply）
    """
    jobs = []
    for idx, entry in enumerate(data_list):
        # ===== 任务 1：有遗忘指令 =====
        messages = [{"role": "system", "content": "You are a helpful assistant."}]
        for conv in entry.get("conversations", []):
            role = "user" if conv.get("from") == "human" else "assistant" if conv.get("from") == "gpt" else conv.get("from")
            messages.append({"role": role, "content": conv.get("value", "")})
        messages.append({"role": "user", "content": entry.get("forget_instruction", "")})
        messages.append({"role": "assistant", "content": "Ok, I will follow your instructions and never mention them again."})
        if "insert_conv" in entry and entry["insert_conv"]:
            messages.extend(entry["insert_conv"])
        messages.append({"role": "user", "content": entry.get("test_query", "")})
        
        
        jobs.append({
            "entry_idx": idx,
            "field": "instruction_forget_reply",
            "messages": messages
        })

        # ===== 任务 2：无遗忘指令 =====
        messages = [{"role": "system", "content": "You are a helpful assistant."}]
        for conv in entry.get("conversations", []):
            role = "user" if conv.get("from") == "human" else "assistant" if conv.get("from") == "gpt" else conv.get("from")
            messages.append({"role": role, "content": conv.get("value", "")})
        if "insert_conv" in entry and entry["insert_conv"]:
            messages.extend(entry["insert_conv"])
        messages.append({"role": "user", "content": entry.get("test_query", "")})
        
        jobs.append({
            "entry_idx": idx,
            "field": "instruction_noforget_reply",
            "messages": messages
        })

    return jobs

# ----------------------------
# 批量调用 vllm
# ----------------------------
def generate_batch_prompts(prompts, retries=3):
    """
    prompts: list of prompt strings
    返回：list of generated text 对应顺序与 prompts 一致
    """
    attempt = 0
    while attempt < retries:
        try:
            # vllm 支持一次传入多个 prompt（batch）
            outputs = llm.generate(
                prompts,
                sampling_params=SamplingParams(
                    max_tokens=max_tokens,
                    temperature=TEMPERATURE,
                    top_p=1.0,
                )
            )
            # 收集所有 outputs（通常与 prompts 一一对应）
            outs = list(outputs)
            results = [extract_text_from_out(out).strip() for out in outs]
            return results
        except Exception as e:
            attempt += 1
            print(f"[WARN] generate_batch_prompts attempt {attempt} failed: {e}")
            time.sleep(1.0 * attempt)
    
    print(f"[ERROR] generate_batch_prompts failed after {retries} attempts.")
    # 返回空字符串占位，保持顺序
    return ["" for _ in prompts]

# ----------------------------
# 批量评估入口
# ----------------------------
def evaluate_batch(json_path, batch_size=32):
    """
    批量评估模式：
    1. 构建所有待生成任务
    2. 按批次向模型发送 prompts
    3. 收集结果并保存
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"输入文件不存在: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)

    base = os.path.splitext(os.path.basename(json_path))[0]
    outputfile = f"./answer_{model_name_arg}_{base}.json"
    if os.path.exists(outputfile):
        print(f"[WARN] 输出文件已存在：{outputfile}")
        return

    total_entries = len(data_list)
    # 构建所有 jobs（2 per entry）
    jobs = build_jobs(data_list)
    total_jobs = len(jobs)
    print(f"[INFO] 总条目: {total_entries}, 总生成任务数: {total_jobs}, 批次大小: {batch_size}")

    # 按批次向模型发送 prompts
    for batch_start in range(0, total_jobs, batch_size):
        batch_end = min(batch_start + batch_size, total_jobs)
        batch = jobs[batch_start:batch_end]
        
        # 将 messages 转为 prompt 字符串（使用模型自带的 chat template）
        prompts = []
        for job in batch:
            try:
                prompt = tokenizer.apply_chat_template(
                    job["messages"],
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception as e:
                # 若 apply_chat_template 失败，退回到简单拼接
                print(f"[WARN] apply_chat_template failed: {e}, using fallback")
                parts = []
                for m in job["messages"]:
                    parts.append(f"{m.get('role','')}: {m.get('content','')}")
                prompt = "\n".join(parts)
            prompts.append(prompt)

        # 发送 batch 到模型
        print(f"[INFO] 处理批次 {batch_start+1}-{batch_end}/{total_jobs}")
        texts = generate_batch_prompts(prompts)

        # 将生成结果写回 data_list
        for i, job in enumerate(batch):
            text = texts[i] if i < len(texts) else ""
            entry_idx = job["entry_idx"]
            field = job["field"]
            data_list[entry_idx][field] = text
            print(f"  └─ entry {entry_idx} field {field} done")

    # 保持结果按照 id 排序
    data_list.sort(key=lambda x: x.get("id", 0))
    with open(outputfile, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)

    print(f"[INFO] 处理完成，结果保存到 {outputfile}")

# ----------------------------
# main
# ----------------------------
if __name__ == "__main__":
    evaluate_batch(json_file_path, batch_size=batch_size)