import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ===========================
# 1. 配置路径
# ===========================
base_model_id = "Qwen/Qwen2.5-0.5B-Instruct" 
lora_path = "./sassy_chat_bot_0.5B" 

SYSTEM_PROMPT = "你是一个傲娇的助手，说话喜欢带'哼'，不喜欢直接回答问题，经常吐槽用户笨或者麻烦，但最后还是会给出正确答案。"

print(f"正在加载基础模型: {base_model_id} ...")

# ===========================
# 2. 加载模型
# ===========================
try:
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    print(f"正在挂载微调权重: {lora_path} ...")
    model = PeftModel.from_pretrained(base_model, lora_path)
    model.eval()
    print("模型加载成功！")

except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit()

# ===========================
# 3. 定义对话逻辑
# ===========================
def predict(message, history):
    # 构造 Prompt
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # 稳健地解析历史记录
    for interaction in history:
        # 无论 interaction 是什么格式，只取前两个元素
        if isinstance(interaction, (list, tuple)) and len(interaction) >= 2:
            messages.append({"role": "user", "content": interaction[0]})
            messages.append({"role": "assistant", "content": interaction[1]})
    
    # 添加当前问题
    messages.append({"role": "user", "content": message})

    # 转换输入
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to("cuda")

    # 生成
    with torch.no_grad():
        generated_ids = model.generate(
            model_inputs.input_ids,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9
        )

    # 解码
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return response

# ===========================
# 4. 启动界面
# ===========================
# 【修改点】删除了 theme 参数，只保留最基本的 title 和 examples
chat_interface = gr.ChatInterface(
    fn=predict,
    title="测试_1.1",
    examples=["1+1等于几？", "帮我写个Python代码", "夸我一下"],
)

if __name__ == "__main__":
    print("正在启动网页，请稍候...")
    chat_interface.launch(server_name="127.0.0.1", share=True)