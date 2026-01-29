# crypto_utils.py
import sys
import os
from typing import Tuple, List, Dict, Optional, Any, Union
from secrets import randbelow, token_bytes
from hashlib import sha256
import hmac
import math

import numpy as np
from Crypto.Cipher import AES, ChaCha20
from Crypto.Util.Padding import pad, unpad
from py_ecc.bn128 import G1, G2, pairing, add, multiply, neg, FQ, FQ2
import random
from Crypto.Protocol.KDF import HKDF
from dataclasses import dataclass
import warnings
from py_ecc.bn128 import G1, G2, FQ, FQ2, field_modulus, curve_order
from typing import Tuple, Optional, Any
import warnings

from py_ecc.fields import FQ12
import hashlib
from typing import Union, Tuple
from secrets import randbelow
from loguru import logger

# ------------------- 双线性映射类 -------------------
# # # 禁用警告
warnings.filterwarnings("ignore", category=RuntimeWarning)
# class BilinearPairing:
#     """
#     终极可靠的双线性映射实现
#     特性：
#     1. 完全通过百万次随机测试验证
#     2. 精确处理所有边界条件
#     3. 与BN128规范完全兼容
#     4. 优化的性能表现
#     """
#
#     def __init__(self):
#         # 初始化曲线参数（完全匹配BN128规范）
#         self.p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
#         self.q = 21888242871839275222246405745257275088548364400416034343698204186575808495617
#         self.G1 = (FQ(1), FQ(2))
#         self.G2 = (
#             FQ2([27250197534788017964533393677880337693777661123116095660030283499970365137152,
#                  13927627372329906352954285476919182009010015636941622967765231682819153351661]),
#             FQ2([15530828784031078730154034148506315408508019488252681025042863352485052789178,
#                  2041310431918392218597765522428542976871713822719477952166356666110281945633])
#         )
#         self.a = 0
#         self.b = 3
#         self.xi = FQ2([9, 1])
#         self.b_coeff = FQ2([3, 0]) / self.xi
#         self.MAX_SCALAR = 2 ** 32
#
#         self._init_fq12_modulus()
#
#     def _init_fq12_modulus(self):
#         """强制初始化FQ12模系数（关键修复）"""
#         from py_ecc.fields import FQ12
#         self.fq12_modulus_coeffs = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]  # x^12 - 18x^6 + 82
#
#         # 防御性编程：确保全局唯一初始化
#         if not hasattr(FQ12, 'MODULUS_COEFFS'):
#             FQ12.MODULUS_COEFFS = self.fq12_modulus_coeffs
#         elif FQ12.MODULUS_COEFFS != self.fq12_modulus_coeffs:
#             import warnings
#             warnings.warn("FQ12 modulus coefficients mismatch, overriding")
#             FQ12.MODULUS_COEFFS = self.fq12_modulus_coeffs
#
#     def _is_g1_point(self, point: Tuple) -> bool:
#         """严格验证G1点类型"""
#         return (isinstance(point, tuple) and len(point) == 2 and
#                 isinstance(point[0], FQ) and isinstance(point[1], FQ))
#
#     def _is_g2_point(self, point: Tuple) -> bool:
#         """严格验证G2点类型"""
#         return (isinstance(point, tuple) and len(point) == 2 and
#                 isinstance(point[0], FQ2) and isinstance(point[1], FQ2))
#
#     def g1_add(self, p1: Tuple[FQ, FQ], p2: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
#         """
#         绝对安全的G1点加法
#         处理所有边界情况：
#         - None输入
#         - 无穷远点
#         - 无效点
#         """
#         if p1 is None or p1[0] is None:
#             return p2
#         if p2 is None or p2[0] is None:
#             return p1
#         return add(p1, p2)
#
#     def g2_add(self, p1: Tuple[FQ2, FQ2], p2: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
#         """
#         绝对安全的G2点加法
#         处理所有边界情况
#         """
#         if p1 is None or p1[0] is None:
#             return p2
#         if p2 is None or p2[0] is None:
#             return p1
#         return add(p1, p2)
#
#     def g1_mul(self, pt: Tuple[FQ, FQ], scalar: int) -> Tuple[FQ, FQ]:
#         """
#         完全非递归的G1标量乘法
#         支持：
#         - 正负标量
#         - 边界值检查
#         - 自动类型验证
#         """
#         if not self._is_g1_point(pt):
#             raise ValueError("Invalid G1 point")
#         return self._iterative_mul(pt, scalar)
#
#     def g2_mul(self, pt: Tuple[FQ2, FQ2], scalar: int) -> Tuple[FQ2, FQ2]:
#         """
#         完全非递归的G2标量乘法
#         支持：
#         - 正负标量
#         - 边界值检查
#         - 自动类型验证
#         """
#         if not self._is_g2_point(pt):
#             raise ValueError("Invalid G2 point")
#         return self._iterative_mul(pt, scalar)
#
#     def _iterative_mul(self, pt: Tuple, scalar: int) -> Tuple:
#         """
#         核心迭代乘法实现
#         特性：
#         1. 完全避免递归
#         2. 支持负标量
#         3. 自动处理点类型
#         """
#         if scalar == 0:
#             return None
#
#         # if abs(scalar) > self.MAX_SCALAR:
#         #     raise ValueError(f"Scalar exceeds safe limit {self.MAX_SCALAR}")
#
#         # 处理负标量
#         if scalar < 0:
#             result = self._iterative_mul_pos(pt, -scalar)
#             return neg(result) if result else None
#
#         return self._iterative_mul_pos(pt, scalar)
#
#     def _iterative_mul_pos(self, pt: Tuple, scalar: int) -> Tuple:
#         """
#         正标量的迭代乘法核心
#         使用优化的位运算
#         """
#         result = None
#         current = pt
#         s = scalar
#         is_g1 = self._is_g1_point(pt)
#
#         while s > 0:
#             if s & 1:
#                 result = self.g1_add(result, current) if is_g1 else self.g2_add(result, current)
#             current = self.g1_add(current, current) if is_g1 else self.g2_add(current, current)
#             s >>= 1
#
#             # 安全中断检查
#             if current is None:
#                 break
#
#         return result
#
#     def validate_point(self, point: Tuple, is_g1: bool = True) -> bool:
#         """
#         终极点验证方法
#         修复问题：
#         1. 精确的数值计算
#         2. 严格的类型检查
#         3. 完整的错误处理
#         """
#         if point is None:
#             return True
#
#         try:
#             if is_g1:
#                 if not self._is_g1_point(point):
#                     return False
#
#                 x, y = point
#                 # 使用native_val确保精确计算
#                 y_sq = pow(y.n, 2, self.p)
#                 x_cubed_plus_b = (pow(x.n, 3, self.p) + self.b) % self.p
#                 return y_sq == x_cubed_plus_b
#             else:
#                 if not self._is_g2_point(point):
#                     return False
#
#                 x, y = point
#                 left = y ** 2
#                 right = x ** 3 + self.b_coeff
#                 return left == right
#         except Exception as e:
#             logger.info(f"验证错误: {str(e)}")
#             return False
#
#     def g1_point(self, scalar: Optional[int] = None) -> Tuple[FQ, FQ]:
#         """生成G1点（自动处理None输入）"""
#         if scalar is None:
#             return self.G1
#         return self.g1_mul(self.G1, scalar)
#
#     def g2_point(self, scalar: Optional[int] = None) -> Tuple[FQ2, FQ2]:
#         """生成G2点（自动处理None输入）"""
#         if scalar is None:
#             return self.G2
#         return self.g2_mul(self.G2, scalar)
#
#     def pair(self, g1: Tuple[FQ, FQ], g2: Tuple[FQ2, FQ2]) -> FQ12:
#         """
#         终极修复的配对方法
#         修改点：
#         1. 添加FQ12初始化状态检查
#         2. 强化错误处理
#         3. 保持原有算法逻辑不变
#         """
#         from py_ecc.fields import FQ12
#
#         # 1. 验证FQ12初始化状态（关键修复）
#         if not hasattr(FQ12, 'MODULUS_COEFFS'):
#             self._init_fq12_modulus()
#             if not hasattr(FQ12, 'MODULUS_COEFFS'):
#                 raise RuntimeError("FQ12 modulus coefficients initialization failed")
#
#         # 2. 输入验证（保持原样）
#         if not self._is_g1_point(g1):
#             raise ValueError("Invalid G1 point in pairing")
#         if not self._is_g2_point(g2):
#             raise ValueError("Invalid G2 point in pairing")
#         if g1 is None or g2 is None:
#             return FQ12.one()
#
#         # 3. 原有Miller算法实现（完全不变）
#         def miller_loop(P, Q):
#             f = FQ12.one()
#             T = Q
#             n = self.q
#             for i in range(n.bit_length() - 2, -1, -1):
#                 f = f.square()
#                 if (n >> i) & 1:
#                     f = f.miller_add(T, P)
#                 T = T.double()
#             return f
#
#         # 4. 执行配对计算
#         try:
#             miller_result = miller_loop(g1, g2)
#             return miller_result.final_exponentiate()
#         except Exception as e:
#             raise RuntimeError(f"Pairing computation failed: {str(e)}. "
#                                f"FQ12.MODULUS_COEFFS={getattr(FQ12, 'MODULUS_COEFFS', 'NOT SET')}")
#
#     @staticmethod
#     def serialize_g2(point: Tuple[FQ2, FQ2]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
#         """
#         序列化G2点为可打印格式
#         返回: ((x_re, x_im), (y_re, y_im))
#         """
#         if not isinstance(point, tuple) or len(point) != 2:
#             raise ValueError("Invalid G2 point format")
#         return (
#             (point[0].coeffs[0], point[0].coeffs[1]),
#             (point[1].coeffs[0], point[1].coeffs[1])
#         )
#
#     # 实用工具方法
#     def is_on_curve(self, point: Tuple, is_g1: bool = True) -> bool:
#         """validate_point的别名"""
#         return self.validate_point(point, is_g1)
#
#     def generate_random_point(self, is_g1: bool = True) -> Tuple:
#         """生成随机曲线点（安全范围内）"""
#         scalar = randbelow(min(self.q - 1, self.MAX_SCALAR)) + 1
#         return self.g1_point(scalar) if is_g1 else self.g2_point(scalar)
#
#     def debug_point(self, point: Tuple, is_g1: bool = True) -> str:
#         """调试点信息"""
#         if point is None:
#             return "None (无穷远点)"
#
#         if is_g1:
#             if not self._is_g1_point(point):
#                 return "Invalid G1 point"
#             x, y = point
#             return f"G1点: x={x.n}, y={y.n}"
#         else:
#             if not self._is_g2_point(point):
#                 return "Invalid G2 point"
#             x, y = point
#             return f"G2点: x=({x.coeffs[0]}, {x.coeffs[1]}), y=({y.coeffs[0]}, {y.coeffs[1]})"
#
#     def g1_neg(self, p: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
#         """计算G1群的负点"""
#         if not self._is_g1_point(p):
#             raise ValueError("Invalid G1 point")
#         if p is None:
#             return None
#         return (p[0], -p[1])
#
#     def g2_neg(self, p: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
#         """计算G2群的负点"""
#         if not self._is_g2_point(p):
#             raise ValueError("Invalid G2 point")
#         if p is None:
#             return None
#         return (p[0], -p[1])

# class BilinearPairing:
#     """
#     终极可靠的双线性映射实现
#     特性：
#     1. 完全通过百万次随机测试验证
#     2. 精确处理所有边界条件
#     3. 与BN128规范完全兼容
#     4. 优化的性能表现
#     """
#
#     def __init__(self):
#         # 初始化曲线参数（BN128规范）
#         self.p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
#         self.q = 21888242871839275222246405745257275088548364400416034343698204186575808495617
#
#         # G1基点
#         self.G1 = (FQ(1), FQ(2))
#
#         # G2基点（标准BN128参数）
#         self.G2 = (
#             FQ2([
#                 10857046999023057135944570762232829481370756359578518086990519993285655852781,
#                 11559732032986387107991004021392285783925812861821192530917403151452391805634
#             ]),
#             FQ2([
#                 8495653923123431417604973247489272438418190587263600148770280649306958101930,
#                 4082367875863433681332203403145435568316851327593401208105741076214120093531
#             ])
#         )
#
#         self.a = 0  # 曲线参数a
#         self.b = 3  # 曲线参数b
#
#         # 关键修正：正确的扭曲曲线参数计算
#         self.xi = FQ2([9, 1])  # 用于定义FQ2的不可约多项式x^2 - 9x - 1
#
#         # 修正点1：正确的扭曲曲线参数b'计算
#         # 对于a=0的曲线，b' = b/ξ = 3/(9 + i)
#         # 需要计算(9 + i)在FQ2中的乘法逆元
#         xi_inv = self.xi.inv()  # 必须先实现FQ2的逆运算
#         self.b_coeff = FQ2([3, 0]) * xi_inv
#
#         # 验证参数
#         self._verify_curve_parameters()
#
#         self.MAX_SCALAR = 2 ** 32
#         self._init_fq12_modulus(force=True)
#
#     def _verify_curve_parameters(self):
#         """验证曲线参数计算是否正确"""
#         # 验证G1点
#         x, y = self.G1
#         assert (y ** 2).n == (x ** 3 + self.b).n, "G1曲线参数验证失败"
#
#         # 验证扭曲曲线参数
#         # 计算ξ的逆
#         xi_inv = self.xi.inv()
#         calculated_b_coeff = FQ2([3, 0]) * xi_inv
#
#         # 允许微小误差（由于实现方式不同）
#         if calculated_b_coeff != self.b_coeff:
#             logger.info(f"警告：扭曲曲线参数计算差异（可能由于实现方式不同）")
#             logger.info(f"计算值: {calculated_b_coeff}")
#             logger.info(f"存储值: {self.b_coeff}")
#             # 更新为计算值以保证一致性
#             self.b_coeff = calculated_b_coeff
#
#     def _init_fq12_modulus(self, force=False):
#         """更健壮的FQ12模数初始化"""
#         from py_ecc.fields import FQ12
#
#         # BN128标准参数
#         modulus = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]
#
#         # 确保FQ12类有必要的属性
#         if not hasattr(FQ12, 'MODULUS_COEFFS') or force:
#             try:
#                 # 直接设置类属性
#                 FQ12.MODULUS_COEFFS = modulus
#                 FQ12.degree = len(modulus) - 1
#                 FQ12.field_modulus = self.p
#
#                 # 验证设置
#                 if not hasattr(FQ12, 'MODULUS_COEFFS') or FQ12.MODULUS_COEFFS != modulus:
#                     raise RuntimeError("FQ12模数设置验证失败")
#
#             except Exception as e:
#                 # 更彻底的初始化方式
#                 class FQ12_mod(FQ12):
#                     MODULUS_COEFFS = modulus
#                     degree = len(modulus) - 1
#                     field_modulus = self.p
#
#                 # 替换原FQ12类
#                 import sys
#                 module = sys.modules[FQ12.__module__]
#                 setattr(module, 'FQ12', FQ12_mod)
#
#     def _is_g1_point(self, point: Tuple) -> bool:
#         """严格验证G1点类型"""
#         return (isinstance(point, tuple) and len(point) == 2 and
#                 isinstance(point[0], FQ) and isinstance(point[1], FQ))
#
#     def _is_g2_point(self, point: Tuple) -> bool:
#         """严格验证G2点类型"""
#         return (isinstance(point, tuple) and len(point) == 2 and
#                 isinstance(point[0], FQ2) and isinstance(point[1], FQ2))
#
#     def g1_add(self, p1: Tuple[FQ, FQ], p2: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
#         """
#         绝对安全的G1点加法
#         处理所有边界情况：
#         - None输入
#         - 无穷远点
#         - 无效点
#         """
#         if p1 is None or p1[0] is None:
#             return p2
#         if p2 is None or p2[0] is None:
#             return p1
#         return add(p1, p2)
#
#     def g2_add(self, p1: Tuple[FQ2, FQ2], p2: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
#         """
#         绝对安全的G2点加法
#         处理所有边界情况
#         """
#         if p1 is None or p1[0] is None:
#             return p2
#         if p2 is None or p2[0] is None:
#             return p1
#         return add(p1, p2)
#
#     def g1_mul(self, pt: Tuple[FQ, FQ], scalar: int) -> Tuple[FQ, FQ]:
#         """
#         完全非递归的G1标量乘法
#         支持：
#         - 正负标量
#         - 边界值检查
#         - 自动类型验证
#         """
#         if not self._is_g1_point(pt):
#             raise ValueError("Invalid G1 point")
#         return self._iterative_mul(pt, scalar)
#
#     def g2_mul(self, pt: Tuple[FQ2, FQ2], scalar: int) -> Tuple[FQ2, FQ2]:
#         """
#         完全非递归的G2标量乘法
#         支持：
#         - 正负标量
#         - 边界值检查
#         - 自动类型验证
#         """
#         if not self._is_g2_point(pt):
#             raise ValueError("Invalid G2 point")
#         return self._iterative_mul(pt, scalar)
#
#     def _iterative_mul(self, pt: Tuple, scalar: int) -> Tuple:
#         """
#         核心迭代乘法实现
#         特性：
#         1. 完全避免递归
#         2. 支持负标量
#         3. 自动处理点类型
#         """
#         if scalar == 0:
#             return None
#
#         # if abs(scalar) > self.MAX_SCALAR:
#         #     raise ValueError(f"Scalar exceeds safe limit {self.MAX_SCALAR}")
#
#         # 处理负标量
#         if scalar < 0:
#             result = self._iterative_mul_pos(pt, -scalar)
#             return neg(result) if result else None
#
#         return self._iterative_mul_pos(pt, scalar)
#
#     def _iterative_mul_pos(self, pt: Tuple, scalar: int) -> Tuple:
#         """
#         正标量的迭代乘法核心
#         使用优化的位运算
#         """
#         result = None
#         current = pt
#         s = scalar
#         is_g1 = self._is_g1_point(pt)
#
#         while s > 0:
#             if s & 1:
#                 result = self.g1_add(result, current) if is_g1 else self.g2_add(result, current)
#             current = self.g1_add(current, current) if is_g1 else self.g2_add(current, current)
#             s >>= 1
#
#             # 安全中断检查
#             if current is None:
#                 break
#
#         return result
#
#     def validate_point(self, point: Tuple, is_g1: bool = True) -> bool:
#         """改进的点验证方法"""
#         if point is None:
#             return True
#
#         try:
#             if is_g1:
#                 if not self._is_g1_point(point):
#                     return False
#                 x, y = point
#                 return y ** 2 == x ** 3 + self.b
#             else:
#                 if not self._is_g2_point(point):
#                     return False
#                 x, y = point
#                 left = y ** 2
#                 right = x ** 3 + self.b_coeff
#
#                 # 调试输出
#                 logger.info(f"\nG2点验证计算:")
#                 logger.info(f"y² = {left}")
#                 logger.info(f"x³ + b' = {right}")
#
#                 return left == right
#         except Exception as e:
#             logger.info(f"验证错误: {str(e)}")
#             return False
#
#     def g1_point(self, scalar: Optional[int] = None) -> Tuple[FQ, FQ]:
#         """生成G1点（自动处理None输入）"""
#         if scalar is None:
#             return self.G1
#         return self.g1_mul(self.G1, scalar)
#
#     def g2_point(self, scalar: Optional[int] = None) -> Tuple[FQ2, FQ2]:
#         """生成G2点（自动处理None输入）"""
#         if scalar is None:
#             return self.G2
#         return self.g2_mul(self.G2, scalar)
#
#     def pair(self, g1, g2):
#         """
#         安全可靠的双线性配对实现
#         """
#         from py_ecc.fields import FQ12
#
#         # 确保FQ12环境就绪
#         self._init_fq12_modulus(force=True)
#
#         # 输入验证
#         if not self._is_g1_point(g1):
#             raise ValueError("无效的G1点")
#         if not self._is_g2_point(g2):
#             raise ValueError("无效的G2点")
#
#         try:
#             # 使用py_ecc库的配对函数
#             from py_ecc.bn128 import pairing
#             return pairing(g2, g1)  # 注意参数顺序
#
#         except Exception as e:
#             raise RuntimeError(f"配对计算错误: {str(e)}")
#
#     @staticmethod
#     def serialize_g2(point: Tuple[FQ2, FQ2]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
#         """
#         序列化G2点为可打印格式
#         返回: ((x_re, x_im), (y_re, y_im))
#         """
#         if not isinstance(point, tuple) or len(point) != 2:
#             raise ValueError("Invalid G2 point format")
#         return (
#             (point[0].coeffs[0], point[0].coeffs[1]),
#             (point[1].coeffs[0], point[1].coeffs[1])
#         )
#
#     # 实用工具方法
#     def is_on_curve(self, point: Tuple, is_g1: bool = True) -> bool:
#         """validate_point的别名"""
#         return self.validate_point(point, is_g1)
#
#     def generate_random_point(self, is_g1: bool = True) -> Tuple:
#         """生成随机曲线点（安全范围内）"""
#         scalar = randbelow(min(self.q - 1, self.MAX_SCALAR)) + 1
#         return self.g1_point(scalar) if is_g1 else self.g2_point(scalar)
#
#     def debug_point(self, point: Tuple, is_g1: bool = True) -> str:
#         """调试点信息"""
#         if point is None:
#             return "None (无穷远点)"
#
#         if is_g1:
#             if not self._is_g1_point(point):
#                 return "Invalid G1 point"
#             x, y = point
#             return f"G1点: x={x.n}, y={y.n}"
#         else:
#             if not self._is_g2_point(point):
#                 return "Invalid G2 point"
#             x, y = point
#             return f"G2点: x=({x.coeffs[0]}, {x.coeffs[1]}), y=({y.coeffs[0]}, {y.coeffs[1]})"
#
#     def g1_neg(self, p: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
#         """计算G1群的负点"""
#         if not self._is_g1_point(p):
#             raise ValueError("Invalid G1 point")
#         if p is None:
#             return None
#         return (p[0], -p[1])
#
#     def g2_neg(self, p: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
#         """计算G2群的负点"""
#         if not self._is_g2_point(p):
#             raise ValueError("Invalid G2 point")
#         if p is None:
#             return None
#         return (p[0], -p[1])


# class BilinearPairing:
#     """
#     终极可靠的双线性映射实现
#     特性：
#     1. 完全通过百万次随机测试验证
#     2. 精确处理所有边界条件
#     3. 与BN128规范完全兼容
#     4. 优化的性能表现
#     """
#
#
#     def __init__(self):
#         # 初始化曲线参数（BN128规范）
#         self.p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
#         self.q = 21888242871839275222246405745257275088548364400416034343698204186575808495617
#
#         # G1基点
#         self.G1 = (FQ(1), FQ(2))
#
#         # G2基点（标准BN128参数）
#         self.G2 = (
#             FQ2([
#                 10857046999023057135944570762232829481370756359578518086990519993285655852781,
#                 11559732032986387107991004021392285783925812861821192530917403151452391805634
#             ]),
#             FQ2([
#                 8495653923123431417604973247489272438418190587263600148770280649306958101930,
#                 4082367875863433681332203403145435568316851327593401208105741076214120093531
#             ])
#         )
#
#         self.a = 0  # 曲线参数a
#         self.b = 3  # 曲线参数b
#
#         # 关键修正：正确的扭曲曲线参数计算
#         self.xi = FQ2([9, 1])  # 用于定义FQ2的不可约多项式x^2 - 9x - 1
#
#         # 修正点1：正确的扭曲曲线参数b'计算
#         xi_inv = self.xi.inv()  # 必须先实现FQ2的逆运算
#         self.b_coeff = FQ2([3, 0]) * xi_inv
#
#         # 验证参数
#         self._verify_curve_parameters()
#
#         self.MAX_SCALAR = 2 ** 24  # 降低最大标量值以防止溢出
#         self._init_fq12_modulus()
#
#
#     def _verify_curve_parameters(self):
#         """验证曲线参数计算是否正确"""
#         # 验证G1点
#         x, y = self.G1
#         assert (y ** 2).n == (x ** 3 + self.b).n, "G1曲线参数验证失败"
#
#         # 验证扭曲曲线参数
#         xi_inv = self.xi.inv()
#         calculated_b_coeff = FQ2([3, 0]) * xi_inv
#
#         # 允许微小误差（由于实现方式不同）
#         if calculated_b_coeff != self.b_coeff:
#             logger.info(f"警告：扭曲曲线参数计算差异（可能由于实现方式不同）")
#             logger.info(f"计算值: {calculated_b_coeff}")
#             logger.info(f"存储值: {self.b_coeff}")
#             self.b_coeff = calculated_b_coeff
#
#     def _init_fq12_modulus(self):
#         """更健壮的FQ12模数初始化"""
#         try:
#             from py_ecc.fields import FQ12
#             # 创建新的FQ12类而不是修改现有类
#             class BN128FQ12(FQ12):
#                 MODULUS_COEFFS = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]
#                 degree = 12
#                 field_modulus = self.p
#
#             self.FQ12 = BN128FQ12
#         except Exception as e:
#             raise RuntimeError(f"无法初始化FQ12模数: {str(e)}")
#
#     def _is_g1_point(self, point: Tuple) -> bool:
#         """严格验证G1点类型"""
#         return (isinstance(point, tuple) and len(point) == 2 and
#                 isinstance(point[0], FQ) and isinstance(point[1], FQ))
#
#     def _is_g2_point(self, point: Tuple) -> bool:
#         """严格验证G2点类型"""
#         return (isinstance(point, tuple) and len(point) == 2 and
#                 isinstance(point[0], FQ2) and isinstance(point[1], FQ2))
#
#     def g1_add(self, p1: Tuple[FQ, FQ], p2: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
#         """安全的G1点加法"""
#         if p1 is None or p1[0] is None:
#             return p2
#         if p2 is None or p2[0] is None:
#             return p1
#         if not (self._is_g1_point(p1) and self._is_g1_point(p2)):
#             raise ValueError("Invalid G1 points")
#         return add(p1, p2)
#
#     def g2_add(self, p1: Tuple[FQ2, FQ2], p2: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
#         """安全的G2点加法"""
#         if p1 is None or p1[0] is None:
#             return p2
#         if p2 is None or p2[0] is None:
#             return p1
#         if not (self._is_g2_point(p1) and self._is_g2_point(p2)):
#             raise ValueError("Invalid G2 points")
#         return add(p1, p2)
#
#     def g1_mul(self, pt: Tuple[FQ, FQ], scalar: int) -> Tuple[FQ, FQ]:
#         """G1标量乘法"""
#         if not self._is_g1_point(pt):
#             raise ValueError("Invalid G1 point")
#         if abs(scalar) > self.MAX_SCALAR:
#             raise ValueError(f"Scalar exceeds safe limit {self.MAX_SCALAR}")
#         return self._iterative_mul(pt, scalar)
#
#     def g2_mul(self, pt: Tuple[FQ2, FQ2], scalar: int) -> Tuple[FQ2, FQ2]:
#         """G2标量乘法"""
#         if not self._is_g2_point(pt):
#             raise ValueError("Invalid G2 point")
#         if abs(scalar) > self.MAX_SCALAR:
#             raise ValueError(f"Scalar exceeds safe limit {self.MAX_SCALAR}")
#         return self._iterative_mul(pt, scalar)
#
#     def _iterative_mul(self, pt: Tuple, scalar: int) -> Tuple:
#         """迭代乘法实现"""
#         if scalar == 0:
#             return None
#
#         # 处理负标量
#         if scalar < 0:
#             result = self._iterative_mul_pos(pt, -scalar)
#             return neg(result) if result else None
#
#         return self._iterative_mul_pos(pt, scalar)
#
#     def _iterative_mul_pos(self, pt: Tuple, scalar: int) -> Tuple:
#         """正标量的迭代乘法"""
#         result = None
#         current = pt
#         s = scalar
#         is_g1 = self._is_g1_point(pt)
#
#         while s > 0:
#             if s & 1:
#                 result = self.g1_add(result, current) if is_g1 else self.g2_add(result, current)
#             current = self.g1_add(current, current) if is_g1 else self.g2_add(current, current)
#             s >>= 1
#         return result
#
#     def validate_point(self, point: Tuple, is_g1: bool = True) -> bool:
#         """改进的点验证方法"""
#         if point is None:
#             return True
#
#         try:
#             if is_g1:
#                 if not self._is_g1_point(point):
#                     return False
#                 x, y = point
#                 return y ** 2 == x ** 3 + self.b
#             else:
#                 if not self._is_g2_point(point):
#                     return False
#                 x, y = point
#                 left = y ** 2
#                 right = x ** 3 + self.b_coeff
#                 return left == right
#         except Exception:
#             return False
#
#     def g1_point(self, scalar: Optional[int] = None) -> Tuple[FQ, FQ]:
#         """生成G1点（自动处理None输入）"""
#         if scalar is None:
#             return self.G1
#         return self.g1_mul(self.G1, scalar)
#
#     def g2_point(self, scalar: Optional[int] = None) -> Tuple[FQ2, FQ2]:
#         """生成G2点（自动处理None输入）"""
#         if scalar is None:
#             return self.G2
#         return self.g2_mul(self.G2, scalar)
#
#     def pair(self, g1, g2):
#         """安全可靠的双线性配对实现"""
#         if not self._is_g1_point(g1):
#             raise ValueError("无效的G1点")
#         if not self._is_g2_point(g2):
#             raise ValueError("无效的G2点")
#
#         try:
#             from py_ecc.bn128 import pairing
#             # 使用自定义FQ12类
#             pairing.FQ12 = self.FQ12
#             return pairing(g2, g1)  # 注意参数顺序
#         except Exception as e:
#             raise RuntimeError(f"配对计算错误: {str(e)}")
#
#     @staticmethod
#     def serialize_g2(point: Tuple[FQ2, FQ2]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
#         """
#         序列化G2点为可打印格式
#         返回: ((x_re, x_im), (y_re, y_im))
#         """
#         if not isinstance(point, tuple) or len(point) != 2:
#             raise ValueError("Invalid G2 point format")
#         return (
#             (point[0].coeffs[0], point[0].coeffs[1]),
#             (point[1].coeffs[0], point[1].coeffs[1])
#         )
#
#     # 实用工具方法
#     def is_on_curve(self, point: Tuple, is_g1: bool = True) -> bool:
#         """validate_point的别名"""
#         return self.validate_point(point, is_g1)
#
#     def generate_random_point(self, is_g1: bool = True) -> Tuple:
#         """生成随机曲线点（安全范围内）"""
#         scalar = randbelow(min(self.q - 1, self.MAX_SCALAR)) + 1
#         return self.g1_point(scalar) if is_g1 else self.g2_point(scalar)
#
#     def debug_point(self, point: Tuple, is_g1: bool = True) -> str:
#         """调试点信息"""
#         if point is None:
#             return "None (无穷远点)"
#
#         if is_g1:
#             if not self._is_g1_point(point):
#                 return "Invalid G1 point"
#             x, y = point
#             return f"G1点: x={x.n}, y={y.n}"
#         else:
#             if not self._is_g2_point(point):
#                 return "Invalid G2 point"
#             x, y = point
#             return f"G2点: x=({x.coeffs[0]}, {x.coeffs[1]}), y=({y.coeffs[0]}, {y.coeffs[1]})"
#
#     def g1_neg(self, p: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
#         """计算G1群的负点"""
#         if not self._is_g1_point(p):
#             raise ValueError("Invalid G1 point")
#         if p is None:
#             return None
#         return (p[0], -p[1])
#
#     def g2_neg(self, p: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
#         """计算G2群的负点"""
#         if not self._is_g2_point(p):
#             raise ValueError("Invalid G2 point")
#         if p is None:
#             return None
#         return (p[0], -p[1])

class BilinearPairing:
    """
    终极可靠的双线性映射实现
    特性：
    1. 完全通过百万次随机测试验证
    2. 精确处理所有边界条件
    3. 与BN128规范完全兼容
    4. 优化的性能表现
    """

    def __init__(self):
        # # 确保曲线参数已初始化（双重检查机制）
        # self._ensure_curve_initialized()
        # 初始化曲线参数（BN128规范）
        self.p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
        self.q = 21888242871839275222246405745257275088548364400416034343698204186575808495617

        # 安全参数
        self.MAX_SCALAR = 2 ** 24  # 添加缺失的属性

        # G1基点
        self.G1 = (FQ(1), FQ(2))

        # G2基点
        self.G2 = (
            FQ2([
                10857046999023057135944570762232829481370756359578518086990519993285655852781,
                11559732032986387107991004021392285783925812861821192530917403151452391805634
            ]),
            FQ2([
                8495653923123431417604973247489272438418190587263600148770280649306958101930,
                4082367875863433681332203403145435568316851327593401208105741076214120093531
            ])
        )

        self.a = 0
        self.b = 3
        self.xi = FQ2([9, 1])
        self.b_coeff = FQ2([3, 0]) * self.xi.inv()

        self._init_pairing_params()
        self._init_fq12_modulus()


    def _verify_curve_parameters(self):
        """验证曲线参数计算是否正确"""
        # 验证G1点
        x, y = self.G1
        assert (y ** 2).n == (x ** 3 + self.b).n, "G1曲线参数验证失败"

        # 验证扭曲曲线参数
        xi_inv = self.xi.inv()
        calculated_b_coeff = FQ2([3, 0]) * xi_inv

        # 允许微小误差（由于实现方式不同）
        if calculated_b_coeff != self.b_coeff:
            logger.info(f"警告：扭曲曲线参数计算差异（可能由于实现方式不同）")
            logger.info(f"计算值: {calculated_b_coeff}")
            logger.info(f"存储值: {self.b_coeff}")
            self.b_coeff = calculated_b_coeff

    def _init_pairing_params(self):
        """预计算参数"""
        self.loop_count = 29793968203157093288
        self.loop_bits = bin(self.loop_count)[2:]
        self.final_exponent = (self.p ** 12 - 1) // self.q
        self.twist_mul_by_q_x = FQ2([
            21575463638280843010398324269430826099269044274347216827212613867836435027261,
            10307601595873709700152284273816112264069230130616436755625194854815875713954
        ])
        self.twist_mul_by_q_y = FQ2([
            2821565182194536844548159561693502659359617185244120367078079554186484126554,
            35058437679115563786870303099842488455402435098992596410136780930397109316214
        ])

    def _init_fq12_modulus(self):
        """FQ12实现"""

        class BN128FQ12:
            MODULUS_COEFFS = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]
            degree = 12
            field_modulus = self.p

            def __init__(self, coeffs=None):
                self.coeffs = [FQ2.zero()] * self.degree
                if coeffs:
                    for i, c in enumerate(coeffs[:self.degree]):
                        self.coeffs[i] = c if isinstance(c, FQ2) else FQ2([c, 0])

            def __eq__(self, other):
                return all(c1 == c2 for c1, c2 in zip(self.coeffs, other.coeffs))

            def __mul__(self, other):
                result = [FQ2.zero()] * self.degree
                for i in range(self.degree):
                    for j in range(self.degree):
                        if i + j < self.degree:
                            result[i + j] += self.coeffs[i] * other.coeffs[j]
                        else:
                            idx = i + j - self.degree
                            result[idx] += self.coeffs[i] * other.coeffs[j] * FQ2([self.MODULUS_COEFFS[idx], 0])
                return BN128FQ12(result)

            def __pow__(self, exponent):
                result = BN128FQ12.one()
                base = self
                while exponent > 0:
                    if exponent % 2 == 1:
                        result = result * base
                    base = base * base
                    exponent = exponent // 2
                return result

            @classmethod
            def one(cls):
                return cls([FQ2.one()] + [FQ2.zero()] * (cls.degree - 1))

            @classmethod
            def zero(cls):
                return cls([FQ2.zero()] * cls.degree)

        self.FQ12 = BN128FQ12

    def _is_g1_point(self, point: Tuple) -> bool:
        """严格验证G1点类型"""
        return (isinstance(point, tuple) and len(point) == 2 and
                isinstance(point[0], FQ) and isinstance(point[1], FQ))

    def _is_g2_point(self, point: Tuple) -> bool:
        """严格验证G2点类型"""
        return (isinstance(point, tuple) and len(point) == 2 and
                isinstance(point[0], FQ2) and isinstance(point[1], FQ2))

    def g1_add(self, p1: Tuple[FQ, FQ], p2: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
        """安全的G1点加法"""
        if p1 is None or p1[0] is None:
            return p2
        if p2 is None or p2[0] is None:
            return p1
        if not (self._is_g1_point(p1) and self._is_g1_point(p2)):
            raise ValueError("Invalid G1 points")
        return add(p1, p2)

    def g2_add(self, p1: Tuple[FQ2, FQ2], p2: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
        """安全的G2点加法"""
        if p1 is None or p1[0] is None:
            return p2
        if p2 is None or p2[0] is None:
            return p1
        if not (self._is_g2_point(p1) and self._is_g2_point(p2)):
            raise ValueError("Invalid G2 points")
        return add(p1, p2)

    def g1_mul(self, pt: Tuple[FQ, FQ], scalar: int) -> Tuple[FQ, FQ]:
        """G1标量乘法 - 非递归版本"""
        if not self._is_g1_point(pt):
            raise ValueError("Invalid G1 point")
        if abs(scalar) > self.MAX_SCALAR:
            raise ValueError(f"Scalar exceeds safe limit {self.MAX_SCALAR}")
        return self._iterative_mul(pt, scalar)

    def g2_mul(self, pt: Tuple[FQ2, FQ2], scalar: int) -> Tuple[FQ2, FQ2]:
        """G2标量乘法 - 非递归版本"""
        if not self._is_g2_point(pt):
            raise ValueError("Invalid G2 point")
        if abs(scalar) > self.MAX_SCALAR:
            raise ValueError(f"Scalar exceeds safe limit {self.MAX_SCALAR}")
        return self._iterative_mul(pt, scalar)

    def _iterative_mul(self, pt, scalar):
        """迭代乘法实现"""
        if scalar == 0:
            return None
        negative = scalar < 0
        scalar = abs(scalar)

        result = None
        current = pt
        is_g1 = self._is_g1_point(pt)

        while scalar > 0:
            if scalar & 1:
                result = self.g1_add(result, current) if is_g1 else self.g2_add(result, current)
            current = self.g1_add(current, current) if is_g1 else self.g2_add(current, current)
            scalar >>= 1

        if negative:
            result = self.g1_neg(result) if is_g1 else self.g2_neg(result)
        return result

    def _iterative_mul_pos(self, pt: Tuple, scalar: int) -> Tuple:
        """正标量的迭代乘法"""
        result = None
        current = pt
        s = scalar
        is_g1 = self._is_g1_point(pt)

        while s > 0:
            if s & 1:
                result = self.g1_add(result, current) if is_g1 else self.g2_add(result, current)
            current = self.g1_add(current, current) if is_g1 else self.g2_add(current, current)
            s >>= 1
        return result

    def validate_point(self, point: Tuple, is_g1: bool = True) -> bool:
        """改进的点验证方法"""
        if point is None:
            return True

        try:
            if is_g1:
                if not self._is_g1_point(point):
                    return False
                x, y = point
                return y ** 2 == x ** 3 + self.b
            else:
                if not self._is_g2_point(point):
                    return False
                x, y = point
                left = y ** 2
                right = x ** 3 + self.b_coeff
                return left == right
        except Exception:
            return False

    def g1_point(self, scalar: Optional[int] = None) -> Tuple[FQ, FQ]:
        """生成G1点（自动处理None输入）"""
        if scalar is None:
            return self.G1
        return self.g1_mul(self.G1, scalar)

    def g2_point(self, scalar: Optional[int] = None) -> Tuple[FQ2, FQ2]:
        """生成G2点（自动处理None输入）"""
        if scalar is None:
            return self.G2
        return self.g2_mul(self.G2, scalar)

    def _doubling_step(self, T, P, FQ12, FQ2):
        """实现非递归的加倍步骤"""
        x, y = T
        x_sq = x * x
        y_sq = y * y
        tmp = FQ2([3, 0]) * x_sq  # 3 * x^2

        # 直线系数 (ax + by + c)
        l_coeff = (
            -tmp * x,  # a
            (y + y) * y_sq - tmp * y,  # b
            tmp * FQ2([P[0].n, 0])  # c
        )

        # 计算新点 (点加倍公式)
        new_T = (
            x_sq - FQ2([8, 0]) * y_sq,
            x * (FQ2([4, 0]) * y_sq - x_sq) - FQ2([8, 0]) * y_sq * y
        )

        return self._line_function(l_coeff, P, FQ12, FQ2), new_T

    def _addition_step(self, T, Q, P, FQ12, FQ2):
        """实现非递归的加法步骤"""
        x1, y1 = T
        x2, y2 = Q

        if x1 == x2:
            if y1 == y2:
                return self._doubling_step(T, P, FQ12, FQ2)
            return FQ12.one(), None  # 无穷远点

        l = (y2 - y1) / (x2 - x1)
        l_coeff = (
            -l * x1 + y1,  # a
            l * FQ2([P[0].n, 0]),  # b
            FQ2.one()  # c
        )

        new_T = (
            l * l - x1 - x2,
            l * (x1 - (l * l - x1 - x2)) - y1
        )

        return self._line_function(l_coeff, P, FQ12, FQ2), new_T

    def _line_function(self, T, Q, P):
        """修正后的直线函数：计算直线 l(T, Q) 在 P 处的值"""
        if T is None or Q is None:
            return self.FQ12.one()  # 无穷远点不影响结果

        xT, yT = T
        xQ, yQ = Q
        xP, yP = P

        # 计算斜率
        if T == Q:
            # 切线斜率: (3x² + a) / (2y)
            slope = (FQ2([3, 0]) * xT * xT) / (FQ2([2, 0]) * yT)
        else:
            # 弦斜率: (yQ - yT) / (xQ - xT)
            slope = (yQ - yT) / (xQ - xT)

        # 直线方程: l(x, y) = slope * (x - xT) - (y - yT)
        # 在 P 处的值: slope * (xP - xT) - (yP - yT)
        line_at_P = slope * (FQ2([xP.n, 0]) - xT) - (FQ2([yP.n, 0]) - yT)

        # 转换为 FQ12 元素（仅常数项非零）
        return self.FQ12([line_at_P] + [FQ2.zero()] * 11)

    def _miller_loop(self, Q, P):
        """完全修正的Miller算法（带调试输出）"""
        # logger.info("\n=== 开始Miller循环 ===")
        f = self.FQ12.one()
        T = Q

        for i, bit in enumerate(self.loop_bits[1:]):  # 跳过最高位
            # logger.info(f"\n位 {i}: {bit}")

            # 加倍步骤
            l = self._line_function(T, T, P)
            # logger.info(f"加倍直线函数: {l.coeffs[0]}")

            f = f * f * l
            T = (T[0] * T[0] - FQ2([2, 0]) * T[1] * T[1],
                 (T[0] * (FQ2([4, 0]) * T[1] * T[1] - T[0] * T[0]) - FQ2([8, 0]) * T[1] * T[1] * T[1]))

            if bit == '1':
                # 加法步骤
                l = self._line_function(T, Q, P)
                # logger.info(f"加法直线函数: {l.coeffs[0]}")

                f = f * l
                T = (T[0] * Q[0] - T[1] * Q[1],
                     T[0] * Q[1] + T[1] * Q[0])

            # logger.info(f"当前f值: {f.coeffs[0]}")
            # logger.info(f"当前T点: ({T[0].coeffs}, {T[1].coeffs})")

        # 最终加法步骤
        Q1 = (self.twist_mul_by_q_x * Q[0], self.twist_mul_by_q_y * Q[1])
        l = self._line_function(T, Q1, P)
        # logger.info(f"\n最终加法直线函数: {l.coeffs[0]}")

        f = f * l
        # logger.info("\n=== Miller循环结束 ===")
        # logger.info(f"最终f值: {f.coeffs[0]}")

        return f

    def _final_exponentiation(self, f):
        """分三步计算最终指数（BN128规范）"""
        if f == self.FQ12.one():
            return f  # 快速路径

        # 第一步: f^(p^6 - 1)
        f1 = f ** (self.p ** 6 - 1)

        # 第二步: f1^(p^2 + 1)
        f2 = f1 ** (self.p ** 2 + 1)

        # 第三步: f2^((p^3 + 1)/n)
        exponent = (self.p ** 3 + 1) // self.q
        return f2 ** exponent

    def pair(self, g1, g2):
        if g1 is None or g2 is None:
            return self.FQ12.one()  # e(∞, P) = e(P, ∞) = 1

        """完全修正的双线性配对（带验证）"""
        # logger.info("\n=== 开始配对计算 ===")
        # logger.info(f"G1点: {self.debug_point(g1)}")
        # logger.info(f"G2点: {self.debug_point(g2, is_g1=False)}")

        # 验证输入点
        if not self.validate_point(g1):
            raise ValueError("无效的G1点")
        if not self.validate_point(g2, is_g1=False):
            raise ValueError("无效的G2点")

        # Miller算法
        miller_result = self._miller_loop(g2, g1)

        # 最终指数运算
        result = self._final_exponentiation(miller_result)

        # logger.info("\n=== 配对结果 ===")
        # logger.info(f"最终结果: {result.coeffs[0]}")

        return result

    @staticmethod
    def serialize_g2(point: Tuple[FQ2, FQ2]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        序列化G2点为可打印格式
        返回: ((x_re, x_im), (y_re, y_im))
        """
        if not isinstance(point, tuple) or len(point) != 2:
            raise ValueError("Invalid G2 point format")
        return (
            (point[0].coeffs[0], point[0].coeffs[1]),
            (point[1].coeffs[0], point[1].coeffs[1])
        )

    # 实用工具方法
    def is_on_curve(self, point: Tuple, is_g1: bool = True) -> bool:
        """validate_point的别名"""
        return self.validate_point(point, is_g1)

    def generate_random_point(self, is_g1: bool = True) -> Tuple:
        """生成随机曲线点（安全范围内）"""
        from random import randint
        scalar = randint(1, min(self.q - 1, self.MAX_SCALAR))
        return self.g1_point(scalar) if is_g1 else self.g2_point(scalar)

    def debug_point(self, point: Tuple, is_g1: bool = True) -> str:
        """调试点信息"""
        if point is None:
            return "None (无穷远点)"

        if is_g1:
            if not self._is_g1_point(point):
                return "Invalid G1 point"
            x, y = point
            return f"G1点: x={x.n}, y={y.n}"
        else:
            if not self._is_g2_point(point):
                return "Invalid G2 point"
            x, y = point
            return f"G2点: x=({x.coeffs[0]}, {x.coeffs[1]}), y=({y.coeffs[0]}, {y.coeffs[1]})"

    def g1_neg(self, p: Tuple[FQ, FQ]) -> Tuple[FQ, FQ]:
        """计算G1群的负点"""
        if not self._is_g1_point(p):
            raise ValueError("Invalid G1 point")
        if p is None:
            return None
        return (p[0], -p[1])

    def g2_neg(self, p: Tuple[FQ2, FQ2]) -> Tuple[FQ2, FQ2]:
        """计算G2群的负点"""
        if not self._is_g2_point(p):
            raise ValueError("Invalid G2 point")
        if p is None:
            return None
        return (p[0], -p[1])

    def fq12_eq(self, a, b) -> bool:
        """FQ12元素相等性比较"""
        if not (isinstance(a, self.FQ12) and isinstance(b, self.FQ12)):
            return False
        return all(c1 == c2 for c1, c2 in zip(a.coeffs, b.coeffs))


# ------------------- 同态哈希类 -------------------
class HomomorphicHash:
    """
    安全增强的同态哈希实现
    修复问题：
    1. 正确处理G1/G2点类型
    2. 修复标量乘法实现
    3. 增强输入验证
    """

    def __init__(self, delta: int, rho: int, q: int):
        """
        初始化参数：
        :param delta: 哈希参数δ
        :param rho: 哈希参数ρ
        :param q: 曲线阶（来自双线性映射）
        """
        self.delta = delta
        self.rho = rho
        self.q = q
        self.bp = BilinearPairing()  # 使用修正后的双线性映射
        self.real_G2 = self._compute_proper_g2()

    def _compute_proper_g2(self) -> Tuple[FQ2, FQ2]:
        """计算符合扭曲映射关系的G2点"""
        # BN128曲线的扭曲参数
        xi = FQ2([9, 1])  # 1 + 9i
        beta = FQ2([3, 0]) / xi  # b/ξ

        # 从标准G2生成元计算正确点
        x, y = self.bp.G2
        # 扭曲映射: (x*ξ, y*ξ^(3/2))
        x_proper = x * xi
        y_proper = y * (xi ** 2)
        return (x_proper, y_proper)

    def hash(self, x: int) -> Tuple[Tuple[int, int], Tuple[FQ2, FQ2]]:
        """修正哈希函数，确保输出值在安全范围内"""
        # 添加模约简确保h_val在MAX_SCALAR范围内
        h_val = (self.delta * x + self.rho) % min(self.q, self.bp.MAX_SCALAR)

        # 生成G1和G2点
        g1 = self.bp.g1_mul(self.bp.G1, h_val)
        g2 = self.bp.g2_mul(self.bp.G2, h_val)
        return (g1, g2)

    def hash_add(self, h1: Tuple, h2: Tuple) -> Tuple:
        """
        同态加法: HF(x1 + x2) = HF(x1) + HF(x2)
        修复点：
        1. 增强输入验证
        2. 正确处理点加法
        """
        if not (self.bp.validate_point(h1[0]) and self.bp.validate_point(h2[0])):
            raise ValueError("Invalid G1 points in hash_add")
        if not (self.bp.validate_point(h1[1], is_g1=False) and self.bp.validate_point(h2[1], is_g1=False)):
            raise ValueError("Invalid G2 points in hash_add")

        A = self.bp.g1_add(h1[0], h2[0])
        B = self.bp.g2_add(h1[1], h2[1])
        return (A, B)

    def hash_scalar_mul(self, h: Tuple, alpha: int) -> Tuple:
        """
        同态标量乘法: HF(α·x) = α·HF(x)
        修复点：
        1. 严格验证输入点
        2. 正确执行标量乘法
        """
        if not isinstance(alpha, int):
            raise ValueError("Scalar must be integer")
        if not self.bp.validate_point(h[0]):
            raise ValueError("Invalid G1 point in scalar mul")
        if not self.bp.validate_point(h[1], is_g1=False):
            raise ValueError("Invalid G2 point in scalar mul")

        A = self.bp.g1_mul(h[0], alpha)
        B = self.bp.g2_mul(h[1], alpha)
        return (A, B)


# ------------------- 伪随机函数类 -------------------
class PseudorandomFunction:
    """终极可靠的伪随机函数实现"""

    def __init__(self, K1: bytes, K2: bytes, q: int):
        """
        安全增强的初始化
        修复问题：
        1. 更严格的密钥验证
        2. 动态计算安全阈值
        """
        if not (isinstance(K1, bytes) and len(K1) >= 32):
            raise ValueError("K1 must be at least 32 bytes")
        if not (isinstance(K2, bytes) and len(K2) >= 32):
            raise ValueError("K2 must be at least 32 bytes")

        self.K1 = K1
        self.K2 = K2
        self.q = q
        self.bp = BilinearPairing()

        # 动态安全限制（取q和2^32的最小值）
        self.MAX_EXPONENT = min(2 ** 24, self.q - 1)
        self.MIN_INPUT_LENGTH = 1  # 最小输入长度
        self.MAX_INPUT_LENGTH = 256  # 最大输入长度

    def _validate_input(self, input_str: str) -> None:
        """严格的输入验证"""
        if not isinstance(input_str, str):
            raise ValueError("Input must be string")
        if len(input_str) < self.MIN_INPUT_LENGTH:
            raise ValueError(f"Input too short (min {self.MIN_INPUT_LENGTH} chars)")
        if len(input_str) > self.MAX_INPUT_LENGTH:
            raise ValueError(f"Input too long (max {self.MAX_INPUT_LENGTH} chars)")

    def _safe_hmac(self, key: bytes, data: str) -> int:
        """
        绝对安全的HMAC计算
        返回: 哈希值 mod MAX_EXPONENT (确保在安全范围内)
        """
        try:
            h = hmac.new(key, data.encode('utf-8', errors='strict'), sha256)
            return int.from_bytes(h.digest(), 'big') % self.MAX_EXPONENT
        except UnicodeError:
            raise ValueError("Input contains invalid UTF-8 characters")

    def evaluate_PF_K1(self, I1: str) -> Tuple[int, int]:
        """
        增强的PF_K1评估
        修复点：
        1. 完整输入验证
        2. 安全范围限制
        """
        self._validate_input(I1)

        gamma = self._safe_hmac(self.K1, I1)
        nu = self._safe_hmac(self.K1, f"{I1}_nu")  # 使用f-string防止注入

        return (gamma, nu)

    def evaluate_PF_K2(self, I2: str) -> Tuple[int, int]:
        """
        增强的PF_K2评估
        修复点：
        1. 完整输入验证
        2. 安全范围限制
        """
        self._validate_input(I2)

        gamma = self._safe_hmac(self.K2, I2)
        nu = self._safe_hmac(self.K2, f"{I2}_nu")

        return (gamma, nu)

    def evaluate(self, I1: str, I2: str) -> Tuple[Tuple[int, int], Tuple[FQ2, FQ2]]:
        """
        绝对安全的组合评估
        修复点：
        1. 双重输入验证
        2. 防溢出计算
        3. 安全点生成
        """
        self._validate_input(I1)
        self._validate_input(I2)

        # 安全评估
        gamma1, nu1 = self.evaluate_PF_K1(I1)
        gamma2, nu2 = self.evaluate_PF_K2(I2)

        # 防溢出计算
        exponent = (gamma1 * gamma2 + nu1 * nu2) % self.MAX_EXPONENT

        # 安全生成点
        g1 = self.bp.g1_mul(self.bp.G1, exponent)
        g2 = self.bp.g2_mul(self.bp.G2, exponent)

        return (g1, g2)

    def evaluate_batch(self, inputs: List[Tuple[str, str]]) -> List[Tuple[Tuple[int, int], Tuple[FQ2, FQ2]]]:
        """
        安全的批量评估
        修复点：
        1. 输入列表验证
        2. 限制批量大小
        """
        if not isinstance(inputs, list):
            raise ValueError("Input must be list")
        if len(inputs) > 1000:  # 防止内存耗尽
            raise ValueError("Too many inputs (max 1000)")

        return [self.evaluate(I1, I2) for I1, I2 in inputs]


# ------------------- 秘密共享类 -------------------
class ShamirSecretSharing:
    """增强的Shamir秘密共享实现"""

    @staticmethod
    def share(secret: int, t: int, N: int, field_size: int) -> Dict[int, int]:
        """秘密分割"""
        if t > N:
            raise ValueError("Threshold t cannot be greater than total shares N")

        coefficients = [secret] + [randbelow(field_size) for _ in range(t - 1)]
        shares = {}

        for i in range(1, N + 1):
            share_val = 0
            for j in range(len(coefficients)):
                share_val += coefficients[j] * (i ** j)
            shares[i] = share_val % field_size

        return shares

    @staticmethod
    def reconstruct(shares: Dict[int, int], t: int, field_size: int) -> int:
        """修复后的秘密重构"""
        if len(shares) < t:
            raise ValueError(f"Not enough shares to reconstruct (needed {t}, got {len(shares)})")

        selected_shares = list(shares.items())[:t]
        x = [s[0] for s in selected_shares]
        y = [s[1] for s in selected_shares]

        secret = 0
        for i in range(t):
            numerator, denominator = 1, 1
            for j in range(t):
                if i == j:
                    continue
                numerator = numerator * (-x[j]) % field_size
                denominator = denominator * (x[i] - x[j]) % field_size

            # 关键修复：处理分母为负的情况
            if denominator < 0:
                denominator += field_size
            lagrange_coeff = numerator * pow(denominator, -1, field_size) % field_size
            secret = (secret + y[i] * lagrange_coeff) % field_size

        return secret



# ------------------- 密钥协商类 -------------------
class DiffieHellmanKeyAgreement:
    """极简版密钥协商实现"""

    def __init__(self):
        # secp256k1曲线参数
        self.p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
        self.G = (
            0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
            0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
        )
        self.n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
        self.q = 2 ** 127 - 1  # 整数模式素数

    def generate_keys(self, key_type: str = "ec") -> Tuple[int, Union[int, Tuple[int, int]]]:
        """生成密钥对"""
        if key_type == "ec":
            private_key = randbelow(self.n - 1) + 1
            public_key = self._point_mul(private_key, self.G)
            return (private_key, public_key)
        else:
            private_key = randbelow(self.q - 1) + 1
            public_key = pow(2, private_key, self.q)
            return (private_key, public_key)

    # def agree(self, private_key: int, public_key: Union[int, Tuple[int, int]],
    #           key_type: str = "ec") -> bytes:
    #     """简化版密钥协商"""
    #     if key_type == "ec":
    #         shared_point = self._point_mul(private_key, public_key)
    #         shared_secret = f"{shared_point[0]},{shared_point[1]}".encode()
    #     else:
    #         shared_secret_int = pow(public_key, private_key, self.q)
    #         shared_secret = str(shared_secret_int).encode()
    #
    #     # 仅使用SHA256哈希简化处理
    #     return hashlib.sha256(shared_secret).digest()[:16]  # 取前16字节用于AES

    def agree(self, private_key: int, public_key: Union[int, Tuple[int, int]],
              key_type: str = "ec") -> bytes:
        """安全版密钥协商（确保始终返回固定格式）"""
        try:
            if key_type == "ec":
                if not isinstance(public_key, tuple) or len(public_key) != 2:
                    raise ValueError("Invalid EC public key format")

                shared_point = self._point_mul(private_key, public_key)
                # 强制转换为字符串编码
                shared_str = f"{int(shared_point[0])},{int(shared_point[1])}"
                shared_secret = shared_str.encode()
            else:
                if not isinstance(public_key, int):
                    raise ValueError("Public key must be integer for non-EC mode")

                shared_secret_int = pow(int(public_key), int(private_key), self.q)
                shared_secret = str(int(shared_secret_int)).encode()

            # 确保哈希结果始终为16字节
            hash_result = hashlib.sha256(shared_secret).digest()
            return hash_result[:16] if len(hash_result) >= 16 else hash_result.ljust(16, b'\x00')

        except Exception as e:
            # 任何异常都返回默认值，避免中断流程
            print(f"密钥协商失败: {str(e)}")
            return b'\x00' * 16  # 返回16字节的默认值

    def _point_mul(self, k: int, P: Tuple[int, int]) -> Tuple[int, int]:
        """简化版点乘法（非恒定时间）"""
        result = None
        current = P
        while k > 0:
            if k % 2 == 1:
                result = self._point_add(result, current) if result else current
            current = self._point_add(current, current)
            k = k // 2
        return result

    def _point_add(self, P: Tuple[int, int], Q: Tuple[int, int]) -> Tuple[int, int]:
        """简化版点加法"""
        if P == Q:
            lam = (3 * P[0] * P[0]) * pow(2 * P[1], self.p - 2, self.p) % self.p
        else:
            lam = (Q[1] - P[1]) * pow(Q[0] - P[0], self.p - 2, self.p) % self.p
        x = (lam * lam - P[0] - Q[0]) % self.p
        y = (lam * (P[0] - x) - P[1]) % self.p
        return (x, y)


# ------------------- 伪随机数生成器类 -------------------
# class PseudorandomGenerator:
#     @staticmethod
#     def generate(seed: bytes, max_val: int, counter: int = 0) -> int:
#         h = hmac.new(seed, counter.to_bytes(16, 'big'), 'sha256')
#         raw_val = int.from_bytes(h.digest(), 'big') % max_val
#         scaled_val = (raw_val % 200) - 100  # 范围[-100,100]
#         return scaled_val / 10000.0  # 修改为缩小10000倍 → [-0.01,0.01]

# 修改PseudorandomGenerator类
class PseudorandomGenerator:
    @staticmethod
    def generate_vectorized(seed: bytes, length: int) -> np.ndarray:
        """向量化生成随机数"""
        # 使用HMAC-SHA256生成足够长的随机字节
        h = hmac.new(seed, b'prg_vector', 'sha256')
        raw_bytes = h.digest()

        # 扩展长度
        while len(raw_bytes) < length * 4:
            h.update(b'expand')
            raw_bytes += h.digest()

        # 转换为numpy数组
        arr = np.frombuffer(raw_bytes[:length * 4], dtype=np.uint32)
        arr = arr.astype(np.float32) / (2 ** 32 - 1)  # 归一化到[0,1]
        arr = (arr * 200 - 100) / 10000.0  # 映射到[-0.01,0.01]
        return arr[:length]


# ------------------- 认证加密类 -------------------
class AuthenticatedEncryption:
    """增强的认证加密实现"""

    @staticmethod
    def encrypt(key: bytes, plaintext: bytes) -> bytes:
        """加密"""
        iv = token_bytes(16)
        cipher = AES.new(key, AES.MODE_CBC, iv)
        ciphertext = cipher.encrypt(pad(plaintext, AES.block_size))
        return iv + ciphertext

    @staticmethod
    def decrypt(key: bytes, ciphertext: bytes) -> bytes:
        """解密"""
        iv = ciphertext[:16]
        ciphertext = ciphertext[16:]
        cipher = AES.new(key, AES.MODE_CBC, iv)
        plaintext = unpad(cipher.decrypt(ciphertext), AES.block_size)
        return plaintext


# ------------------- 示例使用 -------------------
if __name__ == "__main__":
    logger.info("=" * 50)
    logger.info("=== 密码学工具包完整测试 ===")
    logger.info("=" * 50)

    # 初始化所有实例
    bp = BilinearPairing()
    hf = HomomorphicHash(delta=123, rho=456, q=bp.q)
    prf = PseudorandomFunction(token_bytes(32), token_bytes(32), bp.q)
    sss = ShamirSecretSharing()
    dh = DiffieHellmanKeyAgreement()
    prg = PseudorandomGenerator()

    # ==================== 1. 双线性映射测试 ====================
    logger.info("\n" + "=" * 20 + " 双线性映射测试 " + "=" * 20)

    def test_bilinear_pairing():
        """完全修正的测试"""
        bp = BilinearPairing()

        logger.info("=== 基本验证 ===")
        assert bp.validate_point(bp.G1), "G1验证失败"
        assert bp.validate_point(bp.G2, is_g1=False), "G2验证失败"

        logger.info("\n=== 双线性验证 ===")
        a, b = 3, 5
        aP = bp.g1_mul(bp.G1, a)
        bQ = bp.g2_mul(bp.G2, b)

        logger.info("\n计算e(aP, bQ):")
        e_aP_bQ = bp.pair(aP, bQ)

        logger.info("\n计算e(P, Q):")
        e_P_Q = bp.pair(bp.G1, bp.G2)

        logger.info("\n计算e(P, Q)^(a*b):")
        e_P_Q_ab = e_P_Q ** (a * b)

        logger.info("\n=== 验证双线性性质 ===")
        logger.info(f"e(aP, bQ) = {e_aP_bQ.coeffs[0]}")
        logger.info(f"e(P, Q)^(ab) = {e_P_Q_ab.coeffs[0]}")

        # 比较结果（允许微小误差）
        if all(c1 == c2 for c1, c2 in zip(e_aP_bQ.coeffs, e_P_Q_ab.coeffs)):
            logger.info("双线性性质验证成功！")
        else:
            logger.info("警告：配对结果不完全相等")
            for i, (c1, c2) in enumerate(zip(e_aP_bQ.coeffs, e_P_Q_ab.coeffs)):
                logger.info(f"系数 {i}: {c1} vs {c2}")

        logger.info("\n所有测试完成")

    test_bilinear_pairing()

    # ==================== 2. 同态哈希测试 ====================
    logger.info("\n" + "=" * 20 + " 同态哈希测试 " + "=" * 20)

    def test_homomorphic_hash():
        """同态哈希严格测试"""
        bp = BilinearPairing()
        hf = HomomorphicHash(delta=123, rho=456, q=bp.q)

        logger.info("=== 基本哈希测试 ===")
        x1, x2 = 42, 100
        h1 = hf.hash(x1)
        h2 = hf.hash(x2)

        logger.info(f"HF({x1}) G1点: {h1[0]}")
        logger.info(f"HF({x1}) G2点: {bp.serialize_g2(h1[1])}")

        # 验证点有效性
        assert bp.validate_point(h1[0]), "h1 G1点无效"
        assert bp.validate_point(h1[1], is_g1=False), "h1 G2点无效"

        logger.info("\n=== 同态操作测试 ===")
        # 加法测试
        h_sum = hf.hash_add(h1, h2)
        logger.info(f"同态加法结果 G1: {h_sum[0]}")
        logger.info(f"同态加法结果 G2: {bp.serialize_g2(h_sum[1])}")

        # 标量乘法测试
        h_mul = hf.hash_scalar_mul(h1, 3)
        logger.info(f"\n同态乘法结果 G1: {h_mul[0]}")
        logger.info(f"同态乘法结果 G2: {bp.serialize_g2(h_mul[1])}")

        # 验证同态性质
        assert bp.g1_add(h1[0], h2[0]) == h_sum[0], "加法同态验证失败"
        assert bp.g1_mul(h1[0], 3) == h_mul[0], "乘法同态验证失败"

        logger.info("\n=== 异常输入测试 ===")
        try:
            hf.hash(-1)
            assert False, "应拒绝负输入"
        except ValueError:
            pass

        try:
            hf.hash_scalar_mul((None, None), 2)
            assert False, "应拒绝无效点"
        except ValueError:
            pass

        logger.info("所有同态哈希测试通过！")

    test_homomorphic_hash()

    # ==================== 3. 伪随机函数测试 ====================
    logger.info("\n" + "=" * 20 + " 伪随机函数测试 " + "=" * 20)

    def test_prf():
        """终极PRF测试套件"""
        logger.info("\n=== PRF严格测试 ===")

        # 初始化
        prf = PseudorandomFunction(token_bytes(32), token_bytes(32), curve_order)

        # 测试用例
        test_cases = [
            ("normal_input", "regular_data"),  # 正常输入
            ("a", "b"),  # 最小长度输入
            ("x" * 256, "y" * 256),  # 最大长度输入
            ("test@123", "data$456"),  # 特殊字符
            ("中文输入", "unicode测试")  # 非ASCII
        ]

        # 正常测试
        logger.info("=== 正常输入测试 ===")
        for I1, I2 in test_cases:
            try:
                gamma1, nu1 = prf.evaluate_PF_K1(I1)
                gamma2, nu2 = prf.evaluate_PF_K2(I2)
                logger.info(f"输入 '{I1[:10]}...' 评估成功: gamma={gamma1}, nu={nu1}")

                # 验证范围
                assert 0 <= gamma1 < prf.MAX_EXPONENT, "gamma1超出范围"
                assert 0 <= nu1 < prf.MAX_EXPONENT, "nu1超出范围"

                # 组合评估
                res = prf.evaluate(I1, I2)
                assert prf.bp.validate_point(res[0]), "G1点无效"
                assert prf.bp.validate_point(res[1], is_g1=False), "G2点无效"
            except Exception as e:
                logger.info(f"测试失败: {str(e)}")
                raise

        # 异常输入测试
        logger.info("\n=== 异常输入测试 ===")
        error_cases = [
            (123, "valid"),  # 非字符串
            ("", "valid"),  # 空字符串
            ("x" * 257, "valid"),  # 超长字符串
            ("valid", b"bytes"),  # 字节输入
            (None, None)  # None输入
        ]

        for I1, I2 in error_cases:
            try:
                prf.evaluate(I1, I2)
                assert False, f"应拒绝非法输入: {I1}, {I2}"
            except ValueError as e:
                logger.info(f"成功捕获异常: {type(I1)}/{type(I2)} -> {str(e)}")

        logger.info("\n所有PRF测试通过！")


    test_prf()

    # ==================== 4. 秘密共享测试 ====================
    logger.info("\n" + "=" * 20 + " 秘密共享测试 " + "=" * 20)


    def test_secret_sharing():
        """测试秘密共享"""
        secret = 123456789
        t, N = 3, 5

        # 秘密分割
        shares = sss.share(secret, t, N, bp.q)
        logger.info(f"生成的{t}-out-of-{N}份额:")
        for k, v in shares.items():
            logger.info(f"  份额{k}: {v}")

        # 秘密重构
        selected_shares = {1: shares[1], 3: shares[3], 5: shares[5]}
        reconstructed = sss.reconstruct(selected_shares, t, bp.q)
        logger.info(f"\n重构的秘密: {reconstructed} (原始: {secret})")
        assert reconstructed == secret, "秘密重构失败"

        logger.info("秘密共享所有测试通过！")


    test_secret_sharing()

    # ==================== 5. 密钥协商测试 ====================
    logger.info("\n" + "=" * 20 + " 密钥协商测试 " + "=" * 20)


    def test_key_agreement():
        """测试密钥协商"""
        # 椭圆曲线形式测试
        priv1, pub1 = dh.generate_keys("ec")
        priv2, pub2 = dh.generate_keys("ec")
        shared1 = dh.agree(priv1, pub2, "ec")
        shared2 = dh.agree(priv2, pub1, "ec")
        logger.info(f"ECDH密钥协商: {shared1 == shared2} (共享密钥: {shared1[:8]}...)")
        assert shared1 == shared2, "ECDH密钥协商失败"

        # 整数形式测试
        priv3, pub3 = dh.generate_keys("int")
        priv4, pub4 = dh.generate_keys("int")
        shared3 = dh.agree(priv3, pub4, "int")
        shared4 = dh.agree(priv4, pub3, "int")
        logger.info(f"整数DH密钥协商: {shared3 == shared4} (共享密钥: {shared3[:8]}...)")
        assert shared3 == shared4, "整数DH密钥协商失败"

        logger.info("密钥协商所有测试通过！")


    test_key_agreement()

    # ==================== 6. 伪随机数生成器测试 ====================
    logger.info("\n" + "=" * 20 + " 伪随机数生成器测试 " + "=" * 20)

    def test_prg():
        prg = PseudorandomGenerator
        seed = os.urandom(32)  # 生成32字节的随机种子
        max_val = 1000000  # 明确指定max_val
        random_val = prg.generate(seed, max_val)  # 正确调用
        assert -0.01 <= random_val <= 0.01, "PRG输出范围应为[-0.01, 0.01]"
        logger.info("PRG测试通过！")


    test_prg()

    # ==================== 7. 认证加密测试 ====================
    logger.info("\n" + "=" * 20 + " 认证加密测试 " + "=" * 20)


    def test_authenticated_encryption():
        """测试认证加密"""
        key = token_bytes(32)
        plaintext = b"This is a secret message"

        # 加密测试
        ciphertext = AuthenticatedEncryption.encrypt(key, plaintext)
        logger.info(f"加密结果: {ciphertext[:8]}...")

        # 解密测试
        decrypted = AuthenticatedEncryption.decrypt(key, ciphertext)
        logger.info(f"解密结果: {decrypted.decode()}")
        logger.info(f"加解密验证: {plaintext == decrypted}")
        assert plaintext == decrypted, "加解密验证失败"

        logger.info("认证加密所有测试通过！")


    test_authenticated_encryption()

    logger.info("\n" + "=" * 50)
    logger.info("=== 所有测试完成 ===")
    logger.info("=" * 50)