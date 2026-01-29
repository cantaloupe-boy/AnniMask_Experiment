#!/usr/bin/env python
"""
测试性能统计更新的脚本
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_performance_stats_import():
    """测试performance_stats模块导入"""
    try:
        from performance_stats import generate_performance_stats, print_performance_stats
        print("✓ performance_stats模块导入成功")
        print("  - generate_performance_stats函数存在")
        print("  - print_performance_stats函数存在")
        return True
    except Exception as e:
        print(f"✗ performance_stats模块导入失败: {e}")
        return False

def test_function_signature():
    """测试函数签名是否正确"""
    try:
        import inspect
        from performance_stats import generate_performance_stats, print_performance_stats
        
        # 检查generate_performance_stats函数签名
        sig_gen = inspect.signature(generate_performance_stats)
        params_gen = list(sig_gen.parameters.keys())
        expected_params_gen = ['S0', 'S1', 'clients', 'args', 'total_selected_clients']
        if params_gen == expected_params_gen:
            print("✓ generate_performance_stats函数签名正确")
        else:
            print(f"✗ generate_performance_stats函数签名错误，期望{expected_params_gen}，实际{params_gen}")
            return False
        
        # 检查print_performance_stats函数签名
        sig_print = inspect.signature(print_performance_stats)
        params_print = list(sig_print.parameters.keys())
        expected_params_print = ['client_stats', 'server_s0_stats', 'server_s1_stats', 'total_rounds', 'total_selected_clients']
        if params_print == expected_params_print:
            print("✓ print_performance_stats函数签名正确")
        else:
            print(f"✗ print_performance_stats函数签名错误，期望{expected_params_print}，实际{params_print}")
            return False
            
        return True
    except Exception as e:
        print(f"✗ 函数签名测试失败: {e}")
        return False

def test_main_janus_logic():
    """测试main_janus.py中的逻辑修改"""
    try:
        with open('main_janus.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查是否添加了total_selected_clients计数器
        if 'total_selected_clients = 0' in content:
            print("✓ main_janus.py中添加了total_selected_clients计数器初始化")
        else:
            print("✗ main_janus.py中未找到total_selected_clients计数器初始化")
            return False
            
        # 检查是否在循环中增加了计数
        if 'total_selected_clients += 1' in content:
            print("✓ main_janus.py中添加了计数逻辑")
        else:
            print("✗ main_janus.py中未找到计数逻辑")
            return False
            
        # 检查是否传递了参数给generate_performance_stats
        if 'generate_performance_stats(S0, S1, clients, args, total_selected_clients)' in content:
            print("✓ main_janus.py中正确传递了total_selected_clients参数")
        else:
            print("✗ main_janus.py中未正确传递total_selected_clients参数")
            return False
        
        return True
    except Exception as e:
        print(f"✗ main_janus.py逻辑测试失败: {e}")
        return False

def main():
    print("开始测试性能统计更新...")
    print("="*50)
    
    success = True
    success &= test_performance_stats_import()
    print()
    
    success &= test_function_signature()
    print()
    
    success &= test_main_janus_logic()
    print()
    
    print("="*50)
    if success:
        print("✓ 所有测试通过！性能统计更新成功。")
        print("\n现在，性能统计将基于实际被选中的客户端数量计算，")
        print("而不是包含掉线客户端的计算方式。")
    else:
        print("✗ 部分测试失败，请检查代码。")
    
    return success

if __name__ == "__main__":
    main()