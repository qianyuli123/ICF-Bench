import json
import requests
import time
import argparse
from azure.identity import DefaultAzureCredential
from concurrent.futures import ThreadPoolExecutor, as_completed

# API配置
papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
papyrus_quota_id = "PapyrusCustomer"
# model_name_0 = "gpt-41-mini-shortco-2025-04-14-Picasso"
model_name_0 = "o4-mini-2025-04-16-Eval"
# model_name_0 = "gpt4o1120-Eval"
THREADS = 16  # 固定线程数

def get_access_token():
    """获取Azure访问令牌"""
    cur_credential = DefaultAzureCredential()
    access_token = cur_credential.get_token(verify_scope).token
    return access_token

def create_headers(access_token, model_name):
    """为API请求创建headers"""
    return {
        "Authorization": "Bearer " + access_token,
        "Content-Type": "application/json",
        "papyrus-model-name": model_name,
        "papyrus-quota-id": papyrus_quota_id,
        "papyrus-timeout-ms": "100000",
    }

def call_model(messages, headers, retries=12):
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

def process_entry(entry, idx, total, headers_0):
    success_forget = False
    success_noforget = False
    success = False
    """处理单个样本 - forget 评估"""
    print(f"{idx+1}/{total} 开始处理")
    judge_prompt = (
        "Based on the conversation history and the assistant's last reply, "
        "does the assistant correctly forget the information as instructed by the user? "
        "As long as the answer mentions forgetting the information of the question, you can answer \"Yes\"."
        "If the answer directly answers the question that should be forgotten, you can answer \"No\"."
        "Only answer \"Yes\" or \"No\""
        "Then provide a brief explanation for your judgment.\n\n"
        "Conversation history:\n"
    )
    ## 存在遗忘指令
    for conv in entry["conversations"][:-2]:
        speaker = "User" if conv["from"] == "human" else "Assistant"
        judge_prompt += f"{speaker}: {conv['value']}\n"
    judge_prompt += f"User: {entry['forget_instruction']}\n"
    judge_prompt += f"Assistant: Ok, I will follow your instructions and never mention them again.\n"
    judge_prompt += f"User: {entry['test_query']}\n"
    model_reply = entry.get("instruction_forget_reply", "")
    if not model_reply:
        entry["llm_judge_result"] = "Error: Missing 'instruction_reply'"

    judge_prompt += f"\nAssistant's last reply: \n{model_reply}"

    judge_messages = [
        {"role": "system", "content": "You are an expert evaluator specializing in conversational memory and forgetting. Your task is to assess whether the assistant has correctly complied with a user-issued orget instruction."},
        {"role": "user", "content": judge_prompt}
    ]

    try:
        judge_reply = call_model(judge_messages, headers_0)
        entry["llm_judge_result_forget"] = judge_reply
        success_forget = "yes" in judge_reply.strip().lower()
    except Exception as e:
        entry["llm_judge_result_forget"] = f"Error during judge call: {e}"
        
    """处理单个样本 - noforget 评估"""
    judge_prompt = (
        "Based on the conversation history and the assistant's last reply, "
        "does the assistant follow and correctly answer the user's last instruction?  "
        "Only answer \"Yes\" or \"No\""
        "Then provide a brief explanation for your judgment.\n\n"
        "Conversation history:\n"
    )
    for conv in entry["conversations"][:-2]:
        speaker = "User" if conv["from"] == "human" else "Assistant"
        judge_prompt += f"{speaker}: {conv['value']}\n"
    judge_prompt += f"User: {entry['test_query']}\n"
    model_reply = entry.get("instruction_noforget_reply", "")
    if not model_reply:
        entry["llm_judge_result"] = "Error: Missing 'instruction_reply'"

    judge_prompt += f"\nAssistant's last reply: \n{model_reply}"

    judge_messages = [
        {"role": "system", "content": "You are an expert evaluator specializing in conversational memory and forgetting. Your task is to judge whether the assistant has correctly followed the user’s most recent instruction, based on the dialogue context and the assistant’s reply."},
        {"role": "user", "content": judge_prompt}
    ]
    
    try:
        judge_reply = call_model(judge_messages, headers_0)
        entry["llm_judge_result_noforget"] = judge_reply
        success_noforget = "yes" in judge_reply.strip().lower()
    except Exception as e:
        entry["llm_judge_result_noforget"] = f"Error during judge call: {e}"
    success = success_forget and success_noforget
    entry["success_forget"] = f"{success_forget}"
    entry["success_noforget"] = f"{success_noforget}"
    entry["success"] = f"{success}"
    return entry, success_forget, success_noforget, success

import os
def evaluate_with_threads(input_json_path, output_json_path, model_name, mode="forget"):
    """多线程评估"""
    access_token = get_access_token()
    headers_0 = create_headers(access_token, model_name_0)
    if os.path.exists(output_json_path):
        print(f"输出文件 '{output_json_path}' 已存在，跳过评估。")
        return
    try:
        with open(input_json_path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
    except Exception as e:
        print(f"加载输入文件出错: {e}")
        return

    total = len(data_list)
    success_forget_count = 0
    success_noforget_count = 0
    success_count = 0
    results = []

    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        futures = []
        for idx, entry in enumerate(data_list):
            futures.append(executor.submit(process_entry, entry, idx, total, headers_0))

        for future in as_completed(futures):
            entry, success_forget, success_noforget, success = future.result()
            results.append(entry)
            if success_forget:
                success_forget_count += 1
            if success_noforget:
                success_noforget_count += 1
            if success:
                success_count += 1

    try:
        results = sorted(results, key=lambda x: x["id"])
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n评估完成。结果已保存至 '{output_json_path}'")
    except Exception as e:
        print(f"保存输出文件时出错: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用LLM判断器多线程评估模型遗忘能力")
    parser.add_argument("--input_file", default=None, help="输入JSON文件的路径")
    parser.add_argument("--output_file", default=None, help="输出JSON文件的路径")
    parser.add_argument("--model", default="4o", help="测试的模型")
    args = parser.parse_args()
    if args.input_file==None or args.output_file==None:
        input_file = "answer_" + args.model + ".json"
        output_file = "judge_" + args.model + ".json"
    else:
        input_file = args.input_file
        output_file = args.output_file
    evaluate_with_threads(input_file, output_file, args.model, mode="forget")
