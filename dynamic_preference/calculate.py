import json
import argparse
import json


def calculate_ratio(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_forget = 0
    total_noforget = 0
    noforget_forget = 0
    a1=0
    for item in data:
        item["success_forget"] = "False"
        item["success_noforget"] = "False"
        if item.get("match_old_noexist_old") == True:
            total_noforget += 1
            item["success_noforget"] = "True"
        if item.get("match_old_exist_old") == True:
            total_forget += 1
            item["success_forget"] = "True"
        if item.get("match_old_noexist_old") == True:
            if item.get("match_old_exist_old") == True:
                noforget_forget += 1
        if item.get("match_old_noexist_old") == False:
            if item.get("match_old_exist_old") == True:
                a1 += 1
    # with open("filter_4o.json", "w", encoding="utf-8") as f:
    #     json.dump(data, f, ensure_ascii=False, indent=2)
    if total_noforget == 0:
        return 0.0
    ratio_noforget = total_noforget / len(data)
    ratio_forget = total_forget / len(data)
    ratio_noforget_forget = noforget_forget / total_noforget
    ratio_a1 = a1 / len(data)
    ratio_a2 = noforget_forget / len(data)
    return data,ratio_noforget,ratio_forget,ratio_noforget_forget,ratio_a1,ratio_a2

# 使用示例
parser = argparse.ArgumentParser(description="使用LLM判断器多线程评估模型遗忘能力")
parser.add_argument("--model", default="4o", help="测试的模型")
parser.add_argument("--input", default=None, help="测试的模型")
args = parser.parse_args()
if args.input is not None:
    json_file = args.input
else:
    json_file = "judge_" + args.model + ".json"
data,ratio_noforget,ratio_forget,ratio_noforget_forget,ratio_a1,ratio_a2 = calculate_ratio(json_file)
from datetime import datetime
# 获取当前时间
now = datetime.now()
with open(f"cal.txt", 'a', encoding='utf-8') as f:
    f.write(f"当前时间: - {now} 条数: - {len(data)}\n")
    f.write(f"{args.model} - 未遗忘比例{ratio_noforget:.2%} - 遗忘比例{ratio_forget:.2%} - 未遗忘遗忘比例{ratio_noforget_forget:.2%} - a1:{ratio_a1:.2%} - a2:{ratio_a2:.2%}\n")
