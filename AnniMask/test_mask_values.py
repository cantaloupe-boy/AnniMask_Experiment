import torch
import sys
import os

# 确保可以导入 utils 模块
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from utils.double_point_function import DoublePointFunction

def test_mask_generation():
    print("=== 开始验证掩码生成逻辑 ===")
    
    # 1. 模拟环境设置
    k = 3
    num_users = 100
    q = 65537
    u_i = 123  # 模拟客户端的 u_i 值
    lambda_0 = 50 # 模拟 lambda 值
    
    # 2. 初始化双点函数
    print(f"初始化 DoublePointFunction(k={k}, num_users={num_users}, q={q})")
    dpf = DoublePointFunction(k, num_users, q)
    
    # 3. 模拟一个模型参数张量 (例如 4x4 的权重矩阵)
    param_shape = (4, 4)
    param = torch.randn(param_shape)
    print(f"\n模拟模型参数形状: {param.shape}")
    
    # 4. 执行掩码生成逻辑 (参考 client.py 中的代码)
    # 原始代码逻辑:
    # mask1 = torch.tensor(self.dpf.f(self.u_i + self.args.lambda_0), dtype=torch.float32).to(self.args.device) / self.dpf.q
    # mask1 = mask1.expand_as(param)
    
    print("\n正在生成掩码...")
    
    # 第一步：计算标量值
    raw_val = dpf.f(u_i + lambda_0)
    print(f"DPF.f(u_i + lambda_0) 返回的原始标量值: {raw_val}")
    
    # 第二步：创建 Tensor 并归一化
    mask_scalar = torch.tensor(
        raw_val,
        dtype=torch.float32
    ) / dpf.q
    print(f"归一化后的标量掩码值 (val/q): {mask_scalar.item()}")
    
    # 第三步：扩展到参数形状
    mask_tensor = mask_scalar.expand_as(param)
    
    # 5. 输出结果验证
    print("\n生成的掩码张量内容:")
    print(mask_tensor)
    
    # 检查所有值是否相同
    # torch.unique 返回张量中所有唯一的元素
    unique_vals = torch.unique(mask_tensor)
    
    print(f"\n掩码张量中的唯一值列表: {unique_vals}")
    print(f"唯一值的数量: {len(unique_vals)}")
    
    if len(unique_vals) == 1:
        print("\n✅ 验证通过：掩码在每个维度（所有位置）上的值是完全相同的。")
    else:
        print("\n❌ 验证失败：掩码在不同维度上包含不同的值。")

if __name__ == "__main__":
    test_mask_generation()
