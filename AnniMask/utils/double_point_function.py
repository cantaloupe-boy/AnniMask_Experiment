import numpy as np


class DoublePointFunction:
    def __init__(self, k, num_users, q=65537):
        """
        优化后的双点函数实现
        :param k: 安全参数/梯度维度
        :param num_users: 客户端数量
        :param q: 素域大小(默认65537)
        """
        self.k = k
        self.q = q
        self.n_max = num_users  # 索引域大小
        self.coeffs = np.random.randint(0, q, size=k, dtype=np.int64)  # 使用int64防止溢出

    def F(self, x):
        """返回Python原生float类型"""
        x = int(x) % self.n_max
        result = 0
        x_pow = 1  # x^0
        for j in range(self.k):
            term = self.coeffs[j] * x_pow
            result = (result + term) % self.q
            x_pow = (x_pow * x) % self.q
        return float(result)  # 确保返回Python float

    def f(self, u):
        """返回[0,1)范围内的浮点数"""
        return float(self.F(u)) / self.q  # 归一化到[0,1)区间

    def verify_lemma_full_domain(self, lambda_val):
        """引理验证(全索引域)"""
        total = np.zeros(self.k, dtype=np.int64)
        for u in range(self.n_max):
            diff = (self.f(u) - self.f((u + lambda_val) % self.n_max)) % self.q
            total = (total + diff) % self.q
        return total


# 示例用法
if __name__ == "__main__":
    # 参数设置（与图片定义一致）
    k = 3  # 安全参数，多项式次数为k-1
    q = 17  # 素域大小（建议选择足够大的素数）
    n_max = 10  # 索引域大小


    # 创建双点函数实例
    dpf = DoublePointFunction(k,10)

    print(f"多项式F(X)系数: {dpf.coeffs}")
    print(f"F(X) = {' + '.join(f'{dpf.coeffs[j]}*X^{j}' for j in range(k))}")

    # 测试f(u)计算
    u = 3
    print(f"\nf({u}) = {dpf.f(u)}")

    # 验证引理（使用整个索引域）
    lambda_val = 2  # 非零移位
    result = dpf.verify_lemma_full_domain(lambda_val)
    print(f"\n验证引理结果（使用整个索引域U）: {result} (应为全0)")

    # 修改边界情况验证部分应改为：
    print("\n边界情况验证:")
    for lambda_val in [1, n_max // 2, n_max - 1]:  # 测试不同的非零λ值
        result = dpf.verify_lemma_full_domain(lambda_val)
        print(f"λ={lambda_val}: {result} (应为全0)")

    # 特别验证λ=0的情况（不属于引理范围）
    lambda_val = 0
    result = dpf.verify_lemma_full_domain(lambda_val)
    print(f"\n特别注意：λ=0时的结果（不属于引理范围）: {result}")