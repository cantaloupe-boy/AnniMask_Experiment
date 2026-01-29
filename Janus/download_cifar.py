#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CIFAR-10 数据集下载脚本
用于解决下载缓慢问题
"""

import os
import urllib.request
import tarfile
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_cifar10(destination_folder='./data/cifar'):
    """
    下载 CIFAR-10 数据集
    """
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    filename = 'cifar-10-python.tar.gz'
    filepath = os.path.join(destination_folder, filename)
    
    # 创建目录（如果不存在）
    os.makedirs(destination_folder, exist_ok=True)
    
    print(f'开始下载 CIFAR-10 数据集到 {filepath}')
    print(f'文件大小约 170MB，请耐心等待...')
    
    # 下载文件，带进度条
    with DownloadProgressBar(unit='B', 
                             unit_scale=True,
                             miniters=1,
                             desc=filename) as t:
        urllib.request.urlretrieve(url, filepath, reporthook=t.update_to)
    
    print('\n下载完成！')
    
    # 验证下载的文件
    try:
        print('验证文件完整性...')
        with tarfile.open(filepath, 'r:gz') as tar:
            members = tar.getmembers()
            print(f'文件包含 {len(members)} 个数据文件')
        
        file_size = os.path.getsize(filepath) / (1024*1024)  # MB
        print(f'文件大小: {file_size:.2f} MB')
        
        print('CIFAR-10 数据集下载并验证成功！')
        return True
    except Exception as e:
        print(f'文件验证失败: {e}')
        return False

if __name__ == "__main__":
    success = download_cifar10()
    if success:
        print("\n现在您可以运行训练脚本了:")
        print("python main_janus.py --dataset cifar --epochs 1 --num_users 1 --local_ep 1 --exp_id 1 --iid")
    else:
        print("\n下载或验证失败，请检查网络连接或手动下载数据集。")