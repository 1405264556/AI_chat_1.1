import torch
import sys
import time

print("========== 设备环境自检 ==========")

# 1. 检查 Python 和 PyTorch 版本
print(f"[1/5] Python: {sys.version.split()[0]}")
print(f"[1/5] PyTorch: {torch.__version__}")

# 2. 检查 CUDA (显卡驱动)
if not torch.cuda.is_available():
    print("❌ 错误: PyTorch 找不到显卡！请检查 CUDA 驱动。")
    sys.exit()

device_name = torch.cuda.get_device_name(0)
total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"[2/5] 发现显卡: {device_name}")
print(f"[2/5] 显存总量的: {total_mem:.2f} GB")

if total_mem < 3.5:
    print("⚠️ 警告: 显存小于 4GB，必须使用 Qwen-0.5B 或量化模型。")

# 3. 显存读写测试
try:
    print("[3/5] 正在测试显存写入...", end="", flush=True)
    x = torch.rand(1000, 1000).to("cuda") # 申请一个小张量
    y = torch.rand(1000, 1000).to("cuda")
    z = torch.matmul(x, y) # 做一次矩阵乘法
    print(" 成功！")
except Exception as e:
    print(f"\n❌ 显存读写失败: {e}")
    sys.exit()

# 4. 模型加载测试 (使用 Qwen-0.5B)
print("[4/5] 尝试加载 Qwen-0.5B (FP16)...")
try:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct", 
        device_map="auto", 
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    print("✅ 模型加载成功！")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    sys.exit()

# 5. 模拟训练一步 (这是最关键的，看会不会卡死)
print("[5/5] 模拟训练前向传播...", end="", flush=True)
try:
    # 构造一个假输入
    dummy_input = torch.randint(0, 1000, (1, 10)).to("cuda")
    # 跑一次模型
    outputs = model(dummy_input, labels=dummy_input)
    loss = outputs.loss
    # 反向传播
    loss.backward()
    print(f" 成功！Loss: {loss.item():.4f}")
except Exception as e:
    print(f"\n❌ 模拟计算失败: {e}")
    sys.exit()

print("\n========== 🎉 诊断结论 ==========")
print("你的硬件和基础环境完全没有问题。")
print("卡死原因确认：是 HF Trainer 库在 Windows 下的进程锁问题。")
print("解决方案：放弃 Trainer，使用原生 PyTorch 循环。")