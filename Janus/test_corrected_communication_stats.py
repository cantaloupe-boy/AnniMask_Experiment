"""
测试修正后的通信开销统计功能
"""

import sys
import pickle
import random
from utils.janus_core import JanusCore

def test_communication_stats_calculation():
    print("开始测试修正后的通信开销统计功能...")
    
    # 生成一些测试数据
    print("生成测试数据...")
    vector_data = [random.randint(-1000, 1000) for _ in range(100)]  # 100个随机整数
    scalar_data = random.randint(1, 1000000)  # 一个随机整数
    tuple_data = (random.randint(1, 1000000), random.randint(1, 1000000))  # 一个包含两个整数的元组
    
    # 模拟加密操作
    print("模拟ElGamal加密操作...")
    s1_pk = 2  # 使用固定的公钥
    encrypted_data = JanusCore.encrypt(s1_pk, 12345)  # 加密一个整数
    
    print(f"加密后的数据: {encrypted_data}")  # 应该是一个元组(c1, c2)
    
    # 使用原始sys.getsizeof方法计算
    print("\n--- 使用原始方法 (sys.getsizeof) ---")
    original_vector_size = sys.getsizeof(vector_data)
    original_scalar_size = sys.getsizeof(scalar_data)
    original_tuple_size = sys.getsizeof(tuple_data)
    original_encrypted_size = sys.getsizeof(encrypted_data)
    
    print(f"原始向量数据大小: {original_vector_size} 字节")
    print(f"原始标量数据大小: {original_scalar_size} 字节")
    print(f"原始元组数据大小: {original_tuple_size} 字节")
    print(f"原始加密数据大小: {original_encrypted_size} 字节")
    
    # 使用修正后的pickle序列化方法计算
    print("\n--- 使用修正方法 (sys.getsizeof + pickle.dumps) ---")
    pickled_vector_size = sys.getsizeof(pickle.dumps(vector_data))
    pickled_scalar_size = sys.getsizeof(pickle.dumps(scalar_data))
    pickled_tuple_size = sys.getsizeof(pickle.dumps(tuple_data))
    pickled_encrypted_size = sys.getsizeof(pickle.dumps(encrypted_data))
    
    print(f"序列化后向量数据大小: {pickled_vector_size} 字节")
    print(f"序列化后标量数据大小: {pickled_scalar_size} 字节")
    print(f"序列化后元组数据大小: {pickled_tuple_size} 字节")
    print(f"序列化后加密数据大小: {pickled_encrypted_size} 字节")
    
    # 显示差异
    print("\n--- 数据大小差异 ---")
    print(f"向量数据大小差异: {pickled_vector_size - original_vector_size} 字节")
    print(f"标量数据大小差异: {pickled_scalar_size - original_scalar_size} 字节")
    print(f"元组数据大小差异: {pickled_tuple_size - original_tuple_size} 字节")
    print(f"加密数据大小差异: {pickled_encrypted_size - original_encrypted_size} 字节")
    
    # 特别关注加密数据的大小，因为它解释了之前观察到的小数据量
    print(f"\n加密数据详情:")
    print(f"  sys.getsizeof(encrypted_data): {sys.getsizeof(encrypted_data)} 字节 (仅对象头)")
    print(f"  sys.getsizeof(pickle.dumps(encrypted_data)): {sys.getsizeof(pickle.dumps(encrypted_data))} 字节 (实际传输大小)")
    print(f"  加密数据类型: {type(encrypted_data)}")
    print(f"  加密数据内容: {encrypted_data}")
    print(f"  加密数据长度: {len(encrypted_data) if hasattr(encrypted_data, '__len__') else 'N/A'}")
    
    print("\n通信开销统计功能测试完成！")

if __name__ == "__main__":
    test_communication_stats_calculation()