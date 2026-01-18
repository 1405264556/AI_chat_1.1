import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import os

# ===========================
# 1. 基础配置
# ===========================
# 改用 0.5B 模型，这是 4GB 显卡的最佳拍档
model_id = "Qwen/Qwen2.5-0.5B-Instruct" 
output_dir = "./sassy_chat_bot_0.5B"

# 解决 Windows 并发死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ===========================
# 2. 加载模型 (原生 FP16，不量化)
# ===========================
print(f"⬇️ 正在自动下载/加载 {model_id} ...")
# 注意：这里去掉了 BitsAndBytesConfig，直接用 float16 加载
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,  # 半精度加载，显存占用约 1GB
    device_map="auto",
    trust_remote_code=True
)

# 开启梯度检查点 (省显存黑科技)
model.gradient_checkpointing_enable() 
model.enable_input_require_grads()

# ===========================
# 3. 加载分词器
# ===========================
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ===========================
# 4. 配置 LoRA
# ===========================
print("⚙️ 正在配置 LoRA...")
peft_config = LoraConfig(
    r=16,              
    lora_alpha=32, 
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"] # 0.5B 比较小，可以多微调几个层
)
model = get_peft_model(model, peft_config)
# 打印一下参数量，你会发现它非常轻量
model.print_trainable_parameters()

# ===========================
# 5. 数据处理
# ===========================
print("🧹 正在处理数据...")
# 确保你目录下有 chat_data_400.json
dataset = load_dataset("json", data_files="my_custom_data.json", split="train")

def process_func(example):
    text = tokenizer.apply_chat_template(
        example["messages"], 
        tokenize=False, 
        add_generation_prompt=False
    )
    tokenized = tokenizer(
        text, 
        truncation=True, 
        max_length=256, 
        padding="max_length"
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset.map(process_func, remove_columns=dataset.column_names)

# ===========================
# 6. 训练参数 (专为 0.5B + Windows 优化)
# ===========================
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=4,   # 0.5B 显存占用小，Batch Size 可以开大一点到 4
    gradient_accumulation_steps=4,   
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    fp16=True,                       # 开启混合精度
    optim="adamw_torch",             # 使用最稳定的优化器
    save_strategy="no",              # 演示目的，暂不保存中间检查点，跑完再保存
    dataloader_num_workers=0,        # 必须为0
    report_to="none"
)

# ===========================
# 7. 开始训练
# ===========================
print("🚀 开始训练 (这次一定能跑)...")
trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

trainer.train()

# ===========================
# 8. 保存
# ===========================
print(f"💾 训练完成！保存至 {output_dir}")
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)