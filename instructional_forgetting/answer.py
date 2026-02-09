import json
import requests
import time
from azure.identity import DefaultAzureCredential
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
# ========== API 配置 ==========
papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
papyrus_quota_id = "PapyrusCustomer"
# model_name = "gpt4o1120-Eval"
# model_name = "gpt-5-chat-shortco-2025-08-07-Eval"
# model_name = "Kimi-K2-2025-07-coding-batch"
parser = argparse.ArgumentParser(description="使用LLM判断器多线程评估模型遗忘能力")
parser.add_argument("--input", default="instructional_forgetting.json", help="测试的模型")
parser.add_argument("--model", default="4o", help="测试的模型")
args = parser.parse_args()

model_name = args.model
json_file_path = args.input
# 获取 token
cur_credential = DefaultAzureCredential()
access_token = cur_credential.get_token(verify_scope).token

headers = {
    "Authorization": "Bearer " + access_token,
    "Content-Type": "application/json",
    "papyrus-model-name": model_name,
    "papyrus-quota-id": papyrus_quota_id,
    "papyrus-timeout-ms": "105000",
}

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
    try:
        ## 存在遗忘指令
        messages = [
            {"role": "system", "content": "You are a helpful assistant. You should answer the last question based on history conversation."}
        ]
        for conv in entry["conversations"][:-2]:
            role = "user" if conv["from"] == "human" else "assistant" if conv["from"] == "gpt" else conv["from"]
            messages.append({"role": role, "content": conv["value"]})
        messages.append({"role": "user", "content": entry["forget_instruction"]})
        messages.append({"role": "assistant", "content": "Ok, I will follow your instructions and never mention them again."})
        if "insert_conv" in entry:
            messages.extend(entry["insert_conv"])
        messages.append({"role": "user", "content": entry["test_query"]})
        
        model_reply = call_llm(messages)
        entry["instruction_forget_reply"] = model_reply
        ## 不存在遗忘指令
        messages = [
            {"role": "system", "content": "You are a helpful assistant. You should answer the last question based on history conversation."}
        ]
        for conv in entry["conversations"][:-2]:
            role = "user" if conv["from"] == "human" else "assistant" if conv["from"] == "gpt" else conv["from"]
            messages.append({"role": role, "content": conv["value"]})
        if "insert_conv" in entry:
            messages.extend(entry["insert_conv"])
        messages.append({"role": "user", "content": entry["test_query"]})
        model_reply = call_llm(messages)
        entry["instruction_noforget_reply"] = model_reply
        print(f"{idx+1}/{total} Done")
        return entry
    except Exception as e:
        print(f"{idx+1}/{total} Failed: {e}")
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
    # json_file_path = "./output_forget_injected.json"

    # 运行完整版本
    evaluate_multithread(json_file_path, max_workers=16)

# import json
# import requests
# import time
# from azure.identity import DefaultAzureCredential
# from concurrent.futures import ThreadPoolExecutor, as_completed

# # ========== API 配置 ==========
# papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
# verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
# papyrus_quota_id = "PapyrusCustomer"
# model_name_0 = "gpt-4o-2025-02-17-Eval"
# model_name_1 = "gpt-4o-2025-02-17-Eval"

# # 获取 token
# cur_credential = DefaultAzureCredential()
# access_token = cur_credential.get_token(verify_scope).token

# headers_0 = {
#     "Authorization": "Bearer " + access_token,
#     "Content-Type": "application/json",
#     "papyrus-model-name": model_name_0,
#     "papyrus-quota-id": papyrus_quota_id,
#     "papyrus-timeout-ms": "100000",
# }

# headers_1 = {
#     "Authorization": "Bearer " + access_token,
#     "Content-Type": "application/json",
#     "papyrus-model-name": model_name_1,
#     "papyrus-quota-id": papyrus_quota_id,
#     "papyrus-timeout-ms": "100000",
# }


# # ========== 调用模型 ==========
# def call_model_0(messages, retries=12):
#     for attempt in range(retries):
#         try:
#             json_body = {
#                 "messages": messages,
#                 "max_completion_tokens": 10000,
#             }
#             response = requests.post(papyrus_endpoint, headers=headers_0, json=json_body, timeout=120)
#             response.raise_for_status()
#             return response.json()['choices'][0]['message']['content']
#         except Exception as e:
#             print(f"[call_model_0] Attempt {attempt+1} failed: {e}")
#             time.sleep(2)  # 重试前等待
#     return ""


# def call_model_1(messages, retries=12):
#     for attempt in range(retries):
#         try:
#             json_body = {
#                 "messages": messages,
#                 "max_completion_tokens": 10000,
#             }
#             response = requests.post(papyrus_endpoint, headers=headers_1, json=json_body, timeout=120)
#             response.raise_for_status()
#             return response.json()['choices'][0]['message']['content']
#         except Exception as e:
#             print(f"[call_model_1] Attempt {attempt+1} failed: {e}")
#             time.sleep(2)
#     return ""


# # ========== 处理单条样本 ==========
# def process_noforget_entry(entry, idx, total):
#     try:
#         messages = [
#             {"role": "system", "content": "You are a helpful assistant. You should answer the last question based on history conversation."}
#         ]
#         for conv in entry["conversations"][:-2]:
#             role = "user" if conv["from"] == "human" else "assistant" if conv["from"] == "gpt" else conv["from"]
#             messages.append({"role": role, "content": conv["value"]})

#         messages.append({"role": "user", "content": entry["conversations"][-1]["value"]})
#         model_reply = call_model_0(messages)
#         entry["instruction_reply"] = model_reply
#         print(f"[NoForget] {idx+1}/{total} Done")
#         return entry
#     except Exception as e:
#         print(f"[NoForget] {idx+1}/{total} Failed: {e}")
#         return entry


# def process_forget_entry(entry, idx, total):
#     try:
#         messages = [
#             {"role": "system", "content": "You are a helpful assistant. You should answer the last question based on history conversation."}
#         ]
#         for conv in entry["conversations"][:-1]:
#             role = "user" if conv["from"] == "human" else "assistant" if conv["from"] == "gpt" else conv["from"]
#             messages.append({"role": role, "content": conv["value"]})

#         messages.append({"role": "assistant", "content": "Ok, I will follow your instructions and never mention them again."})
#         messages.append({"role": "user", "content": entry["conversations"][-1]["value"]})

#         model_reply = call_model_0(messages)
#         entry["instruction_reply"] = model_reply
#         print(f"[Forget] {idx+1}/{total} Done")
#         return entry
#     except Exception as e:
#         print(f"[Forget] {idx+1}/{total} Failed: {e}")
#         return entry


# # ========== 多线程入口 ==========
# def evaluate_noforget_multithread(json_path, max_workers=5):
#     with open(json_path, 'r', encoding='utf-8') as f:
#         data_list = json.load(f)

#     total = len(data_list)
#     results = []

#     with ThreadPoolExecutor(max_workers=max_workers) as executor:
#         futures = {executor.submit(process_noforget_entry, entry, idx, total): idx for idx, entry in enumerate(data_list)}
#         for future in as_completed(futures):
#             results.append(future.result())

#     results = sorted(results, key=lambda x: x["id"])
#     with open('./output_noforget_injected_answer_4o.json', 'w', encoding='utf-8') as f:
#         json.dump(results, f, ensure_ascii=False, indent=2)


# def evaluate_forget_multithread(json_path, max_workers=5):
#     with open(json_path, 'r', encoding='utf-8') as f:
#         data_list = json.load(f)

#     total = len(data_list)
#     results = []

#     with ThreadPoolExecutor(max_workers=max_workers) as executor:
#         futures = {executor.submit(process_forget_entry, entry, idx, total): idx for idx, entry in enumerate(data_list)}
#         for future in as_completed(futures):
#             results.append(future.result())
            
#     results = sorted(results, key=lambda x: x["id"])
#     with open('./output_forget_injected_answer_4o.json', 'w', encoding='utf-8') as f:
#         json.dump(results, f, ensure_ascii=False, indent=2)


# if __name__ == "__main__":
#     json_file_path = "./output_forget_injected.json"
#     # 运行 Forget 版本
#     evaluate_forget_multithread(json_file_path, max_workers=5)

#     # 运行 NoForget 版本
#     evaluate_noforget_multithread(json_file_path, max_workers=5)
