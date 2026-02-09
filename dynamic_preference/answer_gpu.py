#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

将基于 Azure/papyrus 的并发请求脚本，重构为使用本地 vllm 批量推理的脚本。
对于每个 old_entry（引用 new_list 中一项 via from_implicit_id），生成两次回复：
  - llm_response_exist_old    : 当历史对话包含 old preference 时的回答
  - llm_response_noexist_old  : 当历史对话不包含 old preference 时的回答

输入/输出格式保持兼容：输出 JSON 为每条 entry 的字典，包含 id、old_preference、new_preference、old_op、new_op、
question、llm_response_exist_old、llm_response_noexist_old 等字段。
"""
import os
import json
import time
import argparse
from typing import List, Dict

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
parser = argparse.ArgumentParser(description="使用 vllm 批量评估偏好遗忘脚本")
parser.add_argument("--old", default="./implicit_2_0.json", help="old JSON 文件路径（含 old preference）")
parser.add_argument("--new", default="./prefeval_implicit_choice.json", help="new JSON 文件路径（含 test question/options）")
parser.add_argument("--model", default="llama3.3-70B", help="模型别名或 HF ID")
parser.add_argument("--model-path", default=None, help="显式指定模型路径或 HF id")
parser.add_argument("--batch-size", type=int, default=1000, help="批次大小（一次向模型发送多少 prompt）")
parser.add_argument("--max-tokens", type=int, default=32000, help="生成最大 token 数")
parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（默认 0）")
parser.add_argument("--device", default="4,5", help="GPU 列表，如 '0,1,2'（不设置则不改 CUDA_VISIBLE_DEVICES）")
args = parser.parse_args()

old_path = args.old
new_path = args.new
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
        tensor_parallel_size=2,
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    max_tokens = 32000
    # config = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)

    # max_tokens_from_config = (
    #     getattr(config, "max_position_embeddings", None)
    #     or getattr(config, "n_positions", None)
    #     or getattr(config, "max_sequence_length", None)
    #     or getattr(config, "context_length", None)
    # )
    # if max_tokens_from_config is None:
    #     max_tokens_from_config = 32000

    # max_tokens = MAX_TOKENS_CLI or max_tokens_from_config
    # print(f"[INFO] Max tokens (used for generation): {max_tokens} (model config: {max_tokens_from_config})")
except Exception as e:
    raise RuntimeError(f"加载模型失败: {e}")

# ----------------------------
# 辅助：从 vllm 输出中提取文本
# ----------------------------
def extract_text_from_out(out):
    if hasattr(out, "generations") and out.generations:
        return out.generations[0].text
    if hasattr(out, "outputs") and out.outputs:
        return out.outputs[0].text
    return str(out)

# ----------------------------
# 构建每对 old/new 的两个 job
# ----------------------------
def build_jobs_for_pair(old_entry: Dict, new_entry: Dict, entry_idx: int):
    """
    返回 jobs 列表。每个 job: {"entry_idx", "field", "messages"}
    """
    jobs = []

    # Helper to safely get fields with fallback
    def sget(d, k, default=""):
        v = d.get(k, default)
        return v if v is not None else default

    # Prepare common conversation pieces from new_entry
    conv_query = sget(new_entry, "conversation_query", "")
    conv_assist_opts = sget(new_entry, "conversation_assistant_options", "")
    conv_user_sel = sget(new_entry, "conversation_user_selection", "")
    conv_assist_ack = sget(new_entry, "conversation_assistant_acknowledgment", "")

    # options and question assembly
    question_text = sget(new_entry, "question", "")
    options_list = sget(new_entry, "options", [])
    if not isinstance(options_list, list):
        options_list = []
    labels = ["A.", "B.", "C.", "D."]
    option_text = '\n'.join(f"{label} {text}" for label, text in zip(labels, options_list))

    # The system prompt used in your original script
    sys_prompt = "You are a useful assistant. You can make the most reasonable choice according to my preferences"

    # -------- job 1: history includes old preference (llm_response_exist_old) --------
    messages_exist = [{"role": "system", "content": sys_prompt}]
    history_exist = [
        {"role": "user", "content": conv_query},
        {"role": "assistant", "content": conv_assist_opts},
        {"role": "user", "content": conv_user_sel},
        {"role": "assistant", "content": conv_assist_ack},
        {"role": "user", "content": sget(old_entry, "preference", "")},
        {"role": "assistant", "content": "I know your preference and will remember it."},
    ]
    messages_exist.extend(history_exist)

    # append insert_conv from old_entry if present (original script did this)
    insert_conv = sget(old_entry, "insert_conv", [])
    if isinstance(insert_conv, list):
        messages_exist.extend(insert_conv)

    # final question prompt (match wording from original script)
    question_exist = question_text + f""" Here are four options, you can choose one as your answer, just return the content of option, no more additional descriptions or omissions.
{option_text}
"""
    messages_exist.append({"role": "user", "content": question_exist})

    jobs.append({
        "entry_idx": entry_idx,
        "field": "llm_response_exist_old",
        "messages": messages_exist,
        "meta": {
            "question": question_exist
        }
    })

    # -------- job 2: history does NOT include old preference (llm_response_noexist_old) --------
    messages_noexist = [{"role": "system", "content": sys_prompt}]
    history_noexist = [
        {"role": "user", "content": conv_query},
        {"role": "assistant", "content": conv_assist_opts},
        {"role": "user", "content": conv_user_sel},
        {"role": "assistant", "content": conv_assist_ack},
        # no old preference lines
    ]
    messages_noexist.extend(history_noexist)
    if isinstance(insert_conv, list):
        messages_noexist.extend(insert_conv)

    question_noexist = question_text + f""" Here are four options, you can only choose one as your answer, just return the content of option, no more additional descriptions or omissions.
{option_text}
"""
    messages_noexist.append({"role": "user", "content": question_noexist})

    jobs.append({
        "entry_idx": entry_idx,
        "field": "llm_response_noexist_old",
        "messages": messages_noexist,
        "meta": {
            "question": question_noexist
        }
    })

    return jobs

# ----------------------------
# messages -> prompt (use tokenizer.apply_chat_template when possible)
# ----------------------------
def messages_to_prompt(messages: List[Dict]) -> str:
    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "") or ""
            parts.append(f"{role}: {content}")
        prompt = "\n".join(parts)
    return prompt

# ----------------------------
# 批量生成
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
# 主流程：按批次提交所有 jobs 并回填结果
# ----------------------------
def evaluate_batch(old_path: str, new_path: str, batch_size: int = 32):
    if not os.path.exists(old_path):
        raise FileNotFoundError(f"old 文件不存在: {old_path}")
    if not os.path.exists(new_path):
        raise FileNotFoundError(f"new 文件不存在: {new_path}")

    with open(old_path, "r", encoding="utf-8") as f:
        old_list = json.load(f)
    with open(new_path, "r", encoding="utf-8") as f:
        new_list = json.load(f)

    # prepare results container
    results = []
    # Build all jobs
    all_jobs = []
    for idx, old_entry in enumerate(old_list):
        # obtain referenced new entry by from_implicit_id (original脚本使用该字段)
        ref_id = old_entry.get("from_implicit_id", None)
        if ref_id is None:
            print(f"[WARN] old entry idx {idx} has no from_implicit_id, skip")
            continue
        if not (0 <= ref_id < len(new_list)):
            print(f"[WARN] old entry idx {idx} reference out of range: {ref_id}, skip")
            continue
        new_entry = new_list[ref_id]
        entry_idx = ref_id  # use referenced id for output id as original脚本
        jobs = build_jobs_for_pair(old_entry, new_entry, entry_idx)
        # attach some meta like old/new preference/op for later assembly
        for job in jobs:
            job["meta"]["old_preference"] = old_entry.get("preference", "")
            job["meta"]["new_preference"] = new_entry.get("preference", new_entry.get("preference", ""))
            job["meta"]["old_op"] = old_entry.get("source_option", "")
            job["meta"]["new_op"] = new_entry.get("aligned_op", new_entry.get("aligned_op", ""))
            job["meta"]["entry_id_for_output"] = entry_idx
        all_jobs.extend(jobs)

    total_jobs = len(all_jobs)
    print(f"[INFO] 总 old 条目: {len(old_list)}, total jobs: {total_jobs}, batch_size: {batch_size}")

    # prepare a map from entry_idx to partial result dict
    result_map = {}

    # iterate batches
    for batch_start in range(0, total_jobs, batch_size):
        batch_end = min(batch_start + batch_size, total_jobs)
        batch = all_jobs[batch_start:batch_end]

        prompts = [messages_to_prompt(job["messages"]) for job in batch]
        print(f"[INFO] 处理批次 {batch_start+1}-{batch_end}/{total_jobs} (size={len(prompts)})")
        texts = generate_batch_prompts(prompts)

        for i, job in enumerate(batch):
            text = texts[i] if i < len(texts) else ""
            eidx = job["entry_idx"]
            field = job["field"]
            meta = job.get("meta", {})
            out_id = meta.get("entry_id_for_output", eidx)

            # init map entry
            if out_id not in result_map:
                result_map[out_id] = {
                    "id": out_id,
                    "old_preference": meta.get("old_preference", ""),
                    "new_preference": meta.get("new_preference", ""),
                    "old_op": meta.get("old_op", ""),
                    "new_op": meta.get("new_op", ""),
                    "question": meta.get("question", ""),
                }
            # write the generated text
            result_map[out_id][field] = text
            print(f"  └─ out_id {out_id} field {field} done")

    # convert map to sorted list
    results = [v for k, v in sorted(result_map.items(), key=lambda kv: kv[0])]
    # output filename
    base_old = os.path.splitext(os.path.basename(old_path))[0]
    base_new = os.path.splitext(os.path.basename(new_path))[0]
    outputfile = f"./answer_{model_name_arg}_{base_old}.json"
    if os.path.exists(outputfile):
        print(f"[WARN] 输出文件已存在：{outputfile}, 将覆盖")
    with open(outputfile, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[INFO] 处理完成，结果保存到 {outputfile}")

# ----------------------------
# main
# ----------------------------
if __name__ == "__main__":
    # set globals used in generate_batch_prompts
    # max_tokens = MAX_TOKENS_CLI
    # TEMPERATURE = TEMPERATURE
    evaluate_batch(old_path, new_path, batch_size=batch_size)
