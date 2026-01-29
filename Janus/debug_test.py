#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
调试测试脚本：定位SHC验证失败问题
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

def debug_shc_verification():
    """调试SHC验证过程"""
    print("开始调试SHC验证过程...")
    
    from utils.janus_core import JanusCore
    
    # 创建一个小的测试向量
    test_vector = [1, 2, 3, 4, 5]
    r_blind = 12345  # 致盲因子
    print(f"测试向量: {test_vector}")
    print(f"致盲因子: {r_blind}")
    
    # 1. 计算带致盲的完整承诺 C = g^x * h^r
    full_commitment, blinder = JanusCore.vector_commit(test_vector, r_blind, use_quantization=False)
    print(f"完整承诺: {full_commitment}")
    print(f"盲化部分: {blinder}")
    
    # 2. 手动计算消息部分 g^x (即 r=0 的承诺)
    message_commitment, _ = JanusCore.vector_commit(test_vector, 0, use_quantization=False)
    print(f"消息部分承诺 (r=0): {message_commitment}")
    
    # 3. 验证 C = g^x * h^r
    computed_full = (message_commitment * blinder) % JanusCore.MOD_P
    print(f"验证 C = g^x * h^r: {computed_full == full_commitment}")
    
    # 4. 测试SHC验证过程
    # C_m = C_total / C_r = (g^x * h^r) / h^r = g^x
    C_r_inv = JanusCore.mod_inverse(blinder, JanusCore.MOD_P)
    computed_message = (full_commitment * C_r_inv) % JanusCore.MOD_P
    print(f"通过分离计算的消息部分: {computed_message}")
    print(f"直接计算的消息部分: {message_commitment}")
    print(f"分离验证是否正确: {computed_message == message_commitment}")
    
    # 5. 使用SHC验证函数
    result = JanusCore.shc_verify(full_commitment, blinder, test_vector, use_quantization=False)
    print(f"SHC验证结果: {result}")
    
    print("调试完成！")

def debug_large_vector():
    """调试大向量的情况"""
    print("\n开始调试大向量情况...")
    
    from utils.janus_core import JanusCore
    
    # 创建一个稍大的测试向量
    test_vector = [i % 10 for i in range(100)]  # 100个元素
    r_blind = 123456789
    print(f"大向量大小: {len(test_vector)}")
    
    # 计算承诺
    full_commitment, blinder = JanusCore.vector_commit(test_vector, r_blind, use_quantization=False)
    print(f"完整承诺计算完成")
    
    # 直接计算消息部分承诺
    message_commitment, _ = JanusCore.vector_commit(test_vector, 0, use_quantization=False)
    print(f"消息部分承诺计算完成")
    
    # 分离验证
    C_r_inv = JanusCore.mod_inverse(blinder, JanusCore.MOD_P)
    computed_message = (full_commitment * C_r_inv) % JanusCore.MOD_P
    
    print(f"分离验证是否正确: {computed_message == message_commitment}")
    print(f"SHC验证结果: {JanusCore.shc_verify(full_commitment, blinder, test_vector, use_quantization=False)}")
    
    print("大向量调试完成！")

if __name__ == "__main__":
    print("开始调试测试...\n")
    
    try:
        debug_shc_verification()
        debug_large_vector()
        
        print("\n🎉 调试测试完成！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()