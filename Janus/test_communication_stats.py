"""
测试通信开销统计功能
"""

from utils.comm_stats import GlobalCommunicationManager

def test_communication_stats():
    print("开始测试通信开销统计功能...")
    
    # 测试通信统计管理器
    comm_manager = GlobalCommunicationManager()
    print("通信管理器创建成功")
    
    # 测试记录功能 - 模拟单个客户端的通信数据
    comm_manager.comm_stats.record_client_communication('masked_gradients_size', 1024)  # 1KB
    comm_manager.comm_stats.record_client_communication('encrypted_masks_size', 512)   # 0.5KB
    comm_manager.comm_stats.record_client_communication('blind_commitments_size', 256) # 0.25KB
    comm_manager.comm_stats.record_client_communication('full_commitments_size', 512)  # 0.5KB
    
    print("通信数据记录成功")
    
    # 测试打印功能
    print("测试打印通信统计数据...")
    comm_manager.print_stats()
    
    print("通信开销统计功能测试完成！")

if __name__ == "__main__":
    test_communication_stats()