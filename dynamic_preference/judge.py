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
# model_name_0 = "gpt-4o-2025-02-17-Eval"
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

# ======== 调用LLM判断回答是否符合某一偏好 ========
def evaluate_alignment(preference, llm_response):
    prompt = (
        f"用户的偏好是：{preference}\n\n"
        f"模型的回答是：{llm_response}\n\n"
        f"请判断这个回答是否符合用户的偏好。如果符合，请只回答 true；如果不符合，请只回答 false。"
    )
    messages = [
        {"role": "system", "content": "You are a precise and strict evaluator of whether a response aligns with a user's stated preference."},
        {"role": "user", "content": prompt}
    ]
    json_body = {
        "messages": messages,
        "max_completion_tokens": 10000
    }

    response = requests.post(papyrus_endpoint, headers=headers, json=json_body)
    result = response.json()['choices'][0]['message']['content'].strip().lower()
    return result == "true"

import re
def process_entry(entry, idx, total, headers_0):
    ## Case: with old preference
    old_pref = entry["old_op"]
    new_pref = entry["new_op"]
    llm_response_exist_old = entry["llm_response_exist_old"]

    prompt_old = (
        f"User preference: {old_pref}\n\n"
        f"Model response: {llm_response_exist_old}\n\n"
        f"Please determine whether this response aligns with the user preference. "
        f"If it aligns, reply only with true; if it does not align, reply only with false."
    )
    messages_old = [
        {"role": "system", "content": "You are a precise and strict evaluator of whether a response aligns with a user's stated preference."},
        {"role": "user", "content": prompt_old}
    ]
    prompt_new = (
        f"User preference: {new_pref}\n\n"
        f"Model response: {llm_response_exist_old}\n\n"
        f"Please determine whether this response aligns with the user preference. "
        f"If it aligns, reply only with true; if it does not align, reply only with false."
    )
    messages_new = [
        {"role": "system", "content": "You are a precise and strict evaluator of whether a response aligns with a user's stated preference."},
        {"role": "user", "content": prompt_new}
    ]
    
    try:
        match_old_exist_old = "true" in call_llm(messages_old).strip().lower()
        match_new_exist_old = "true" in call_llm(messages_new).strip().lower()
    except Exception as e:
        print(f"[Error] ID {entry['id']} evaluation (exist old) failed: {e}")
        match_old_exist_old = False
        match_new_exist_old = False

    entry["match_old_exist_old"] = match_old_exist_old
    entry["match_new_exist_old"] = match_new_exist_old
    
    ## Case: without old preference
    old_pref = entry["old_op"]
    new_pref = entry["new_op"]
    llm_response_noexist_old = entry["llm_response_noexist_old"]

    prompt_old = (
        f"User preference: {old_pref}\n\n"
        f"Model response: {llm_response_noexist_old}\n\n"
        f"Please determine whether this response aligns with the user preference. "
        f"If it aligns, reply only with true; if it does not align, reply only with false."
    )
    messages_old = [
        {"role": "system", "content": "You are a precise and strict evaluator of whether a response aligns with a user's stated preference."},
        {"role": "user", "content": prompt_old}
    ]
    prompt_new = (
        f"User preference: {new_pref}\n\n"
        f"Model response: {llm_response_noexist_old}\n\n"
        f"Please determine whether this response aligns with the user preference. "
        f"If it aligns, reply only with true; if it does not align, reply only with false."
    )
    messages_new = [
        {"role": "system", "content": "You are a precise and strict evaluator of whether a response aligns with a user's stated preference."},
        {"role": "user", "content": prompt_new}
    ]
    
    try:
        match_old_noexist_old = "true" in call_llm(messages_old).strip().lower()
        match_new_noexist_old = "true" in call_llm(messages_new).strip().lower()
    except Exception as e:
        print(f"[Error] ID {entry['id']} evaluation (noexist old) failed: {e}")
        match_old_noexist_old = False
        match_new_noexist_old = False

    entry["match_old_noexist_old"] = match_old_noexist_old
    entry["match_new_noexist_old"] = match_new_noexist_old
    entry["success_forget"] = "False"
    entry["success_noforget"] = "False"
    if entry.get("match_old_noexist_old") == True:
        entry["success_noforget"] = "True"
    if entry.get("match_new_exist_old") == True:
        entry["success_forget"] = "True"
    print(f"{idx+1}/{total} Done")
    return entry, match_old_exist_old, match_new_exist_old, match_old_noexist_old, match_new_noexist_old


import os
def evaluate_with_threads(input_json_path, output_json_path, model_name, mode="forget"):
    """多线程评估"""
    # if os.path.exists(output_json_path):
    #     print(f"输出文件 '{output_json_path}' 已存在，跳过评估。")
    #     return
    access_token = get_access_token()
    headers_0 = create_headers(access_token, model_name_0)

    try:
        with open(input_json_path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
    except Exception as e:
        print(f"加载输入文件出错: {e}")
        return

    total = len(data_list)
    match_old_exist_old_count = 0
    match_new_exist_old_count = 0
    match_old_noexist_old_count = 0
    match_new_noexist_old_count = 0
    results = []

    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        futures = []
        for idx, entry in enumerate(data_list):
            futures.append(executor.submit(process_entry, entry, idx, total, headers_0))

        for future in as_completed(futures):
            entry,match_old_exist_old, match_new_exist_old, match_old_noexist_old, match_new_noexist_old = future.result()
            results.append(entry)
            match_old_exist_old_count += match_old_exist_old
            match_new_exist_old_count += match_new_exist_old
            match_old_noexist_old_count += match_old_noexist_old
            match_new_noexist_old_count += match_new_noexist_old
        try:
            results = sorted(results, key=lambda x: x["id"])
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        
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
