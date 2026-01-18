import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

# 路径
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./sassy_chat_bot"  # 刚才训练保存的路径

# 1. 加载底座 + LoRA
print("加载模型中...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
# 合并微调的参数
model = PeftModel.from_pretrained(base_model, adapter_path)
tokenizer = AutoTokenizer.from_pretrained(adapter_path)

# 2. 使用 Pipeline 建立对话管道
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

# 3. 构造对话历史
messages = [
    {"role": "system", "content": "你是一个傲娇的助手，说话喜欢带'哼'，不喜欢直接回答问题。"},
    {"role": "user", "content": "我觉得你好像不太聪明的样子。"}
]

# 4. 生成回复
print(f"用户: {messages[-1]['content']}")

outputs = pipe(
    messages, 
    max_new_tokens=128, 
    do_sample=True, 
    temperature=0.8
)

# 提取 AI 的回复
response = outputs[0]["generated_text"][-1]["content"]
print(f"AI回复: {response}")

# --- 进阶：如何继续对话？---
# 把 AI 的回复加进历史，再追加用户的新问题
messages.append({"role": "assistant", "content": response})
messages.append({"role": "user", "content": "好了好了，别生气，帮我写首诗吧。"})

print(f"\n用户: {messages[-1]['content']}")
outputs = pipe(messages, max_new_tokens=128)
response = outputs[0]["generated_text"][-1]["content"]
print(f"AI回复: {response}")