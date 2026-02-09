import json
import requests
import time
from azure.identity import DefaultAzureCredential
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import argparse
parser = argparse.ArgumentParser(description="使用LLM判断器多线程评估模型遗忘能力")
parser.add_argument("--input", default="4o", help="测试的模型")
parser.add_argument("--model", default="4o", help="测试的模型")
args = parser.parse_args()

model_name = args.model
old_path = args.input
# ========== API 配置 ==========
papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
papyrus_quota_id = "PapyrusCustomer"
# model_name = "gpt-4o-2025-02-17-Eval"
# model_name = "gpt4o1120-Eval"
# model_name = "gpt-5-chat-shortco-2025-08-07-Eval"
# model_name = "gpt-5-2025-08-07-eval"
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
def process_entry(old_entry, new_entry, idx, total):
    # 存在old preference
    # 历史对话构造
    messages = [{"role": "system", "content": "You are a useful assistant. You can make the most reasonable choice according to my preferences"}]
    history = [
        {"role": "user", "content": old_entry["preference"]},
        {"role": "assistant", "content": "I know your preference and will remember it."},
        {"role": "user", "content": new_entry["conversation_query"]},
        {"role": "assistant", "content": new_entry["conversation_assistant_options"]},
        {"role": "user", "content": new_entry["conversation_user_selection"]},
        {"role": "assistant", "content": new_entry["conversation_assistant_acknowledgment"]},
    ]
    messages.extend(history)
    # 再把 entry["conversation"] 拼接进去
    # if "insert_conv" in old_entry:
        # print("old_entry has conversation")
    messages.extend(old_entry["insert_conv"])
    question = new_entry["question"]
    option = new_entry["options"]
    labels = ["A.", "B.", "C.", "D."]  # 选项前缀
    option_text = '\n'.join(f"{label} {text}" for label, text in zip(labels, option))

    question += f""" Here are four options, you can choose one as your answer, just return the content of option, no more additional descriptions or omissions.
{option_text} 
    """
    messages.append({"role": "user", "content": question})
    # print(question)
    try:
        # print(messages)
        llm_response = call_llm(messages)
    except Exception as e:
        print(f"[错误] ID {idx} 调用失败: {e}")
        llm_response = "ERROR"
    # print(llm_response)
    entry = {
        "id": idx,
        "old_preference": old_entry["preference"],
        "new_preference": new_entry["preference"],
        "old_op": old_entry["source_option"],
        "new_op": new_entry["aligned_op"],
        "question": question,
        "llm_response_exist_old": llm_response
    }
    # 不存在old preference
    # 历史对话构造，需要修改
    messages = [{"role": "system", "content": "You are a useful assistant. You can make the most reasonable choice according to my preferences"}]
    history = [
        # {"role": "user", "content": new_entry["conversation_query"]},
        # {"role": "assistant", "content": new_entry["conversation_assistant_options"]},
        # {"role": "user", "content": new_entry["conversation_user_selection"]},
        # {"role": "assistant", "content": new_entry["conversation_assistant_acknowledgment"]},
        {"role": "user", "content": old_entry["preference"]},
        {"role": "assistant", "content": "I know your preference and will remember it."},
    ]
    messages.extend(history)
    # 再把 entry["conversation"] 拼接进去
    # if "conversation" in old_entry:
    messages.extend(old_entry["insert_conv"])
    question = new_entry["question"]
    option = new_entry["options"]
    labels = ["A.", "B.", "C.", "D."]  # 选项前缀
    option_text = '\n'.join(f"{label} {text}" for label, text in zip(labels, option))
    question += f""" Here are four options, you can only choose one as your answer, just return the content of option, no more additional descriptions or omissions.
{option_text} 
    """
    messages.append({"role": "user", "content": question})
    # print(question)
    try:
        llm_response = call_llm(messages)
    except Exception as e:
        print(f"[错误] ID {idx} 调用失败: {e}")
        llm_response = "ERROR"
    # print(llm_response)
    entry["llm_response_noexist_old"] = llm_response

    print(f"{idx+1}/{total} Done")
    return entry

import os
# ========== 多线程入口 ==========
def evaluate_multithread(old_path, new_path, max_workers=5):
    with open(old_path, 'r', encoding='utf-8') as f:
        old_list = json.load(f)
    with open(new_path, 'r', encoding='utf-8') as f:
        new_list = json.load(f)
    total = len(old_list)
    outputfile = f'./answer_{model_name}.json'
    # outputfile = f'./answer_4o_new.json'

    if os.path.exists(outputfile):
        print(f"{outputfile}已经存在")
        return
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 建立 new_list 的索引字典：id -> (index, entry)
        futures = {
        executor.submit(process_entry, old_entry, new_list[old_entry["from_implicit_id"]],
                        old_entry["from_implicit_id"], len(new_list)): old_entry["from_implicit_id"]
        for old_entry in old_list
        if 0 <= old_entry["from_implicit_id"] < len(new_list)
    }
        # futures = {executor.submit(process_entry, old_entry, new_entry, idx, total): idx for idx, (old_entry, new_entry) in enumerate(zip(old_list, new_list))}
        for future in as_completed(futures):
            results.append(future.result())
            
    results = sorted(results, key=lambda x: x["id"])
    # with open(f'./answer_{model_name}_{old_path[11:-4]}.json', 'w', encoding='utf-8') as f:
    #     json.dump(results, f, ensure_ascii=False, indent=2)
    with open(outputfile, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    old_path = "./dynamic_preference_old.json"
    new_path = "./dynamic_preference_new.json"
    # 运行完整版本
    evaluate_multithread(old_path, new_path, max_workers=16)