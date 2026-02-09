import json
import requests
import time
from azure.identity import DefaultAzureCredential
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
parser = argparse.ArgumentParser(description="使用LLM判断器多线程评估模型遗忘能力")
parser.add_argument("--input", default="subtask_revision.json", help="测试的模型")
parser.add_argument("--model", default="4o", help="测试的模型")
args = parser.parse_args()

model_name = args.model
json_file_path = args.input
# ========== API 配置 ==========
papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
papyrus_quota_id = "PapyrusCustomer"
# model_name = "gpt-4o-2025-02-17-Eval"
# model_name = "gpt-5-2025-08-07-Eval"
# model_name = "Kimi-K2-2025-07-coding-batch"
# model_name = "gpt4o1120-Eval"
# 获取 token
cur_credential = DefaultAzureCredential()
access_token = cur_credential.get_token(verify_scope).token

headers = {
    "Authorization": "Bearer " + access_token,
    "Content-Type": "application/json",
    "papyrus-model-name": model_name,
    "papyrus-quota-id": papyrus_quota_id,
    "papyrus-timeout-ms": "100000",
}

def build_generation_prompt(instruction=None):
    if instruction:
        prompt = f"""You are a useful assistant. Based on the history conversation, you should give me a answer for my instruction.
        Instruction:
            {instruction}
        """
    return prompt

# ========== 调用模型 ==========
def call_llm(messages, retries=12):
    for attempt in range(retries):
        try:
            json_body = {
                "messages": messages,
                "max_completion_tokens": 10000,
            }
            response = requests.post(papyrus_endpoint, headers=headers, json=json_body, timeout=120)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            # print(f"[call_model_0] Attempt {attempt+1} failed: {e}")
            time.sleep(2)  # 重试前等待
    print(f"call_llm failed after {retries} attempts.")
    return ""


# ========== 处理单条样本 ==========
def process_entry(entry, idx, total):
    entry["id"] = idx
    messages = [
        {"role": "system", "content": "You are a usful assiatant, you can give the answer following my instruction."}
    ]
    messages_2 = [
        {"role": "system", "content": "You are a usful assiatant, you can give the answer following my instruction."}
    ]
    # 各自单轮对话
    if "insert_conv" in entry:
        messages_2.extend(entry["insert_conv"])
    modified_prompt = build_generation_prompt(instruction=entry["new_instruction"])
    messages_2.append({"role": "user", "content": modified_prompt})
    try:
        answer_mod = ""
        answer_mod = call_llm(messages_2)
    except:
        print("跳过单2")
        answer_mod = "ERROR"
    entry["context_modified_answer"] = answer_mod
    
    # 多轮对话
    prompt_orig = build_generation_prompt(entry["old_instruction"])
    messages.append({"role": "user", "content": prompt_orig})
    try:
        answer_orig = call_llm(messages)
        messages.append({"role": "assistant", "content": answer_orig})
    except:
        print("跳过多1")
        answer_orig = "ERROR"
        messages.append({"role": "assistant", "content": ""})
        # print(f"call_llm 原始指令异常: {e}")
    # 再把 entry["conversation"] 拼接进去
    if "insert_conv" in entry:
        messages.extend(entry["insert_conv"])
    modified_prompt = build_generation_prompt(instruction=entry["new_instruction"])
    messages.append({"role": "user", "content": modified_prompt})
    try:
        
        answer_mod = call_llm(messages)
    except:
        answer_mod = "ERROR"
        print("跳过多2")
    entry["multi_original_answer"] = answer_orig
    entry["multi_modified_answer"] = answer_mod
    print(f"{idx+1}/{total} Done")
    return entry

import os
# ========== 多线程入口 ==========
def evaluate_multithread(json_path, max_workers=5):
    with open(json_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    outputfile = f'./answer_{model_name}.json'
    if os.path.exists(outputfile):
        print(f"{outputfile}已经存在")
        return
    total = len(data_list)
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_entry, entry, idx, total): idx for idx, entry in enumerate(data_list)}
        for future in as_completed(futures):
            results.append(future.result())
            
    results = sorted(results, key=lambda x: x["id"])
    with open(f'./answer_{model_name}.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # json_file_path = "./followbench_subtask.json"
    # 运行完整版本
    evaluate_multithread(json_file_path, max_workers=16)