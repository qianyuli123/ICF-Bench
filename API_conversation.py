import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential

papyrus_endpoint = "https://westus2.papyrus.binginternal.com/chat/completions"
verify_scope = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"

#cur_credential = AzureCliCredential()
cur_credential = DefaultAzureCredential()
access_token = cur_credential.get_token(verify_scope).token

# You can replace "PapyrusCustomer" with your quota id if you have access it's linked application id
papyrus_quota_id = "PapyrusCustomer"

headers = {
    "Authorization": "Bearer " + access_token,
    "Content-Type": "application/json",
    "papyrus-model-name": "gpt-5-chat-shortco-2025-08-07-Bing",
    "papyrus-quota-id": papyrus_quota_id,
    "papyrus-timeout-ms": "100000",
    }
 
json_body = {
                "messages": [
                    {
                        "role": "system",
                        "content": "I am a pompous know-it-all"
                    },
                    {
                        "role": "user",
                        "content": "Please explain why I may not have ice cream for breakfast"
                    }
                    ],
                "max_tokens":100,
                "temperature":0.3
            }
 
response = requests.post(papyrus_endpoint, headers=headers, json=json_body)
print(response.json())