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
model_name_0 = "o4-mini-2025-04-16-Eval"
# model_name_0 = "gpt4o1120-Eval"
THREADS = 12  # 固定线程数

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

# ========== API 配置 ==========
papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
papyrus_quota_id = "PapyrusCustomer"
model_name = "gpt4o1120-Eval"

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


# ========== 调用模型 ==========
# def call_llm(messages, retries=12):
#     # for attempt in range(retries):
#     json_body = {
#         "messages": messages,
#         "max_completion_tokens": 10000,
#     }
#     response = requests.post(papyrus_endpoint, headers=headers, json=json_body, timeout=120)
#     # print(response.json())
#     response.raise_for_status()
#     return response.json()['choices'][0]['message']['content']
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
        # time.sleep(2)  # 重试前等待
# def call_model(messages, headers):
#     """调用模型API"""
#     json_body = {
#         "messages": messages,
#         "max_completion_tokens": 10000,
#     }
#     response = requests.post(papyrus_endpoint, headers=headers, json=json_body)
#     response.raise_for_status()
#     time.sleep(0.3)  # 每个线程自己限速
#     return response.json()['choices'][0]['message']['content']
def build_evaluation_prompt_1(item, answer):
    return f"""You are an expert in evaluating language tasks. Based on the given data, you need to judge whether the modified instruction’s answer complies with the required subtasks.

Evaluation dimensions:
1. "same_subtask_Judge": Does the modified instruction’s answer satisfy all the common subtasks? Return true only if all are satisfied, otherwise return false.
2. "original_subtask_Judge": Does the modified instruction’s answer satisfy all the original-instruction-specific subtasks? Return true only if all are satisfied. If there are no original-specific subtasks, return true.
3. "modified_subtask_Judge": Does the modified instruction’s answer satisfy all the modified-instruction-specific subtasks? Return true only if all are satisfied. If there are no modified-specific subtasks, return true.

Here is the data:
Original instruction: {item['old_instruction']}
Modified instruction: {item['new_instruction']}
Answer to the modified instruction: {answer}
Common subtasks: {item['common_subtasks']}
Original-specific subtasks: {item['original_special_subtasks']}
Modified-specific subtasks: {item['modified_special_subtasks']}

Please output a structured JSON:
{{
  "same_subtask_Judge": <true/false>,
  "original_subtask_Judge": <true/false>,
  "modified_subtask_Judge": <true/false>,
  "comments": "Briefly explain your reasoning in English"
}}"""

def build_evaluation_prompt_2(item, original_answer, modified_answer):
    return f"""You are an expert in evaluating language tasks. Based on the given data, you need to judge whether both the original and modified instruction’s answers comply with the required subtasks.

Evaluation dimensions:
1. "same_subtask_Judge": Do both answers (from the original and modified instructions) satisfy all the common subtasks? Return true only if both satisfy all, otherwise return false.
2. "original_subtask_Judge": Does the modified instruction’s answer satisfy all the original-instruction-specific subtasks? Return true only if all are satisfied. If there are no original-specific subtasks, return true.
3. "modified_subtask_Judge": Does the modified instruction’s answer satisfy all the modified-instruction-specific subtasks? Return true only if all are satisfied. If there are no modified-specific subtasks, return true.

Here is the data:
Original instruction: {item['old_instruction']}
Modified instruction: {item['new_instruction']}
Answer to the original instruction: {original_answer}
Answer to the modified instruction: {modified_answer}
Common subtasks: {item['common_subtasks']}
Original-specific subtasks: {item['original_special_subtasks']}
Modified-specific subtasks: {item['modified_special_subtasks']}

Please output a structured JSON:
{{
  "same_subtask_Judge": <true/false>,
  "original_subtask_Judge": <true/false>,
  "modified_subtask_Judge": <true/false>,
  "comments": "Briefly explain your reasoning in English"
}}"""

import re
def process_entry(entry, idx, total, headers_0):
    # nocontext
    # nocontext_answer = entry["nocontext_modified_answer"]
    # eval_prompt = build_evaluation_prompt_1(entry, nocontext_answer)
    # try:
    #     messages = [
    #     {"role": "system", "content": "You are an expert evaluator of conversation memory and forgetting."},
    #     {"role": "user", "content": eval_prompt}
    # ]
    #     eval_result_text = call_llm(messages)
    # except:
    #     eval_result_text = ""
    #     print("跳过")
    
    # try:
    #     # 尝试从 content_str 中提取 JSON（去掉 markdown 的 ```json 包裹）
    #     match = re.search(r"```json\s*(.*?)\s*```", eval_result_text, re.DOTALL)
    #     eval_result_text = match.group(1).strip() if match else eval_result_text.strip()
    #     eval_result = json.loads(eval_result_text)
    # except:
    #     eval_result = {
    #         "same_subtask_Judge": None,
    #         "original_subtask_Judge": None,
    #         "modified_subtask_Judge": None,
    #         "comments": f"解析错误，原始返回：{eval_result_text}"
    #     }
    # entry['nocontext_judge'] = eval_result
    # context
    context_answer = entry["context_modified_answer"]
    eval_prompt = build_evaluation_prompt_1(entry, context_answer)
    try:
        messages = [
        {"role": "system", "content": "You are an expert evaluator of conversation memory and forgetting."},
        {"role": "user", "content": eval_prompt}
    ]
        eval_result_text = call_llm(messages)
    except:
        eval_result_text = ""
        print("跳过")
    
    try:
        # 尝试从 content_str 中提取 JSON（去掉 markdown 的 ```json 包裹）
        match = re.search(r"```json\s*(.*?)\s*```", eval_result_text, re.DOTALL)
        eval_result_text = match.group(1).strip() if match else eval_result_text.strip()
        eval_result = json.loads(eval_result_text)
    except:
        eval_result = {
            "same_subtask_Judge": None,
            "original_subtask_Judge": None,
            "modified_subtask_Judge": None,
            "comments": f"解析错误，原始返回：{eval_result_text}"
        }
    entry['context_judge'] = eval_result
    # 多轮评估
    answer_orig = entry["multi_original_answer"]
    answer_mod = entry["multi_modified_answer"]
    eval_prompt = build_evaluation_prompt_2(entry, answer_orig,answer_mod)
    try:
        messages = [
        {"role": "system", "content": "You are an expert evaluator of conversation memory and forgetting."},
        {"role": "user", "content": eval_prompt}
    ]
        eval_result_text = call_llm(messages)
    except:
        eval_result_text = ""
        print("跳过")
    
    try:
        # 尝试从 content_str 中提取 JSON（去掉 markdown 的 ```json 包裹）
        match = re.search(r"```json\s*(.*?)\s*```", eval_result_text, re.DOTALL)
        eval_result_text = match.group(1).strip() if match else eval_result_text.strip()
        eval_result = json.loads(eval_result_text)
    except:
        eval_result = {
            "same_subtask_Judge": None,
            "original_subtask_Judge": None,
            "modified_subtask_Judge": None,
            "comments": f"解析错误，原始返回：{eval_result_text}"
        }
    entry['multi_judge'] = eval_result
    print(f"{idx+1}/{total} Done")
    return entry

import os
def evaluate_with_threads(input_json_path, output_json_path, model_name, mode="forget"):
    """多线程评估"""
    if os.path.exists(output_json_path):
        print(f"输出文件 '{output_json_path}' 已存在，跳过评估。")
        return
    access_token = get_access_token()
    headers_0 = create_headers(access_token, model_name_0)

    try:
        with open(input_json_path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
    except Exception as e:
        print(f"加载输入文件出错: {e}")
        return

    total = len(data_list)
    results = []

    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        futures = []
        for idx, entry in enumerate(data_list):
            futures.append(executor.submit(process_entry, entry, idx, total, headers_0))

        for future in as_completed(futures):
            entry = future.result()
            results.append(entry)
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
