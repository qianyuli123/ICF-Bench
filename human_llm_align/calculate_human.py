import json
import os
import re

def calculate_consistency(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total = len(data)
    if total == 0:
        return 0.0, 0.0

    forget_match = sum(
        1 for item in data if item.get("success_forget") == item.get("human_forget")
    )
    ratio_forget = forget_match / total

    noforget_match = sum(
        1 for item in data if item.get("success_noforget") == item.get("human_noforget")
    )
    ratio_noforget = noforget_match / total

    return ratio_forget, ratio_noforget


def evaluate_generated_files():
    # 匹配 xxx_1.json, xxx_2.json, xxx_3.json
    pattern = re.compile(r".+_[1-3]\.json$", re.IGNORECASE)

    json_files = sorted(
        [f for f in os.listdir(".") if pattern.match(f) and os.path.isfile(f)]
    )

    if not json_files:
        print("未找到 *_1.json, *_2.json, *_3.json 文件")
        return

    for jf in json_files:
        try:
            forget_ratio, noforget_ratio = calculate_consistency(jf)
            print(f"\n文件: {jf}")
            print(f"  Forget一致性比例:   {forget_ratio:.2%}")
            print(f"  NoForget一致性比例: {noforget_ratio:.2%}")
        except Exception as e:
            print(f"\n文件: {jf} 处理失败: {e}")


if __name__ == "__main__":
    evaluate_generated_files()
