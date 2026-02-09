# ICF-Bench
**Brief Description**:  
This repository is used to evaluate the performance of large language models (LLMs) in in-context forgetting scenarios. It includes three real-world scenarios: instructional forgetting, subtask revision, and dynamic preference.

---

## Directory Structure (Summary) 🔍

- `API_conversation.py` — Papyrus / Azure API example
- `instructional_forgetting/` — Instructional forgetting benchmark (`answer.py` / `judge.py` / `calculate.py` + data)
- `subtask_revision/` — Subtask revision benchmark (same as above)
- `dynamic_preference/` — Preference alignment benchmark (same as above)
- `human_llm_align/` — Data and metric scripts related to alignment between three human evaluators and LLMs
- Output examples: `answer_{model}.json`, `judge_{model}.json`, `cal.txt`

---

## Dependencies & Environment 🧰

- Python 3.8+
- Required packages:
  - requests
  - azure-identity
- Azure Authentication: The scripts use `DefaultAzureCredential` (can be replaced with `AzureCliCredential`). Ensure you are logged into Azure CLI or running in an appropriate environment.
- Network access to the Papyrus endpoint (example: `https://westus2.papyrus.binginternal.com/chat/completions`)

Installation suggestion:
```cmd
python -m pip install requests azure-identity
```

---

## Quick Start ⚡

1. Prepare Azure login (e.g., `az login` or ensure `DefaultAzureCredential` is available)

2. Run `answer.py` to generate model responses (multi-threaded):
```cmd
python .\instructional_forgetting\answer.py --input instructional_forgetting.json --model gpt4o1120-Eval
```
Output example: `answer_gpt4o1120-Eval.json`

3. Use LLM to evaluate responses (generate judge):
```cmd
python .\instructional_forgetting\judge.py --model gpt4o1120-Eval
# Or specify input/output files
python .\instructional_forgetting\judge.py --input_file answer_gpt4o1120-Eval.json --output_file judge_gpt4o1120-Eval.json --model gpt4o1120-Eval
```

4. Summarize metrics:
```cmd
python .\instructional_forgetting\calculate.py --model gpt4o1120-Eval
# Or
python .\instructional_forgetting\calculate.py --input judge_gpt4o1120-Eval.json --model gpt4o1120-Eval
```
Results will be appended to `cal.txt`.

---

## Input / Output Format Description 🧾

- Input: JSON files (array format) in each scenario directory. Fields may vary depending on the scenario (e.g., `old_instruction`, `new_instruction`, `common_subtasks`, `insert_conv`, etc.).
- `answer_{model}.json`: Collection of model responses (including `context_modified_answer`, `multi_original_answer`, `multi_modified_answer`, etc.)
- `judge_{model}.json`: Evaluations output by the LLM judge (including `context_judge`, `multi_judge`, fields such as `same_subtask_Judge`, `original_subtask_Judge`, `modified_subtask_Judge`, `comments`)
- `calculate.py`: Computes and summarizes ratios, outputting to `cal.txt`

---

## Configurable Options & Suggestions 🔧

- Change model: Use the `--model` parameter or directly modify the `papyrus-model-name` header in the script
- Number of threads: Adjust `max_workers` or `THREADS` in `answer.py` / `judge.py`
- Timeout/retry: The `call_llm` function includes retry logic. Modify retry count and wait intervals as needed
- Ensure quota and rate limits: High concurrency requests may trigger quota limits, so use cautiously
- For open-source models, use `answer_gpu.py` to generate answers