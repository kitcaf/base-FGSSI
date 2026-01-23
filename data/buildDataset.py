#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pickle
import scipy.sparse as sp
from collections import defaultdict
import os
import sys

# ============================================================================ 
# 配置区域
# ============================================================================ 
# # 修改这里切换数据集: 'android', 'christianity', 'douban', 'twitter'
DATASET_NAME = 'twitter'  # 修改为你当前需要处理的数据集名称
PICK_T_NUM = 1            # 传播快照序列时间步

# 路径配置
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, DATASET_NAME)
EDGES_FILE = os.path.join(DATASET_DIR, 'edges.txt')
CASCADES_FILE = os.path.join(DATASET_DIR, 'cascades.txt')

# 输出文件路径
OUTPUT_A_FILE = os.path.join(DATASET_DIR, f'{DATASET_NAME}_A.txt')
OUTPUT_LABELS_FILE = os.path.join(DATASET_DIR, f'{DATASET_NAME}_graph_labels.txt')
OUTPUT_SNAPSHOTS_FILE = os.path.join(DATASET_DIR, f'{DATASET_NAME}_snapshots.txt')
OUTPUT_U2IDX_FILE = os.path.join(DATASET_DIR, 'u2idx.pickle')

# 参数
MIN_CASCADE_SIZE = 2      # 最小级联大小
MIN_SOURCE_NODES = 1      # 最小源节点数
SOURCE_RATIO = 0.05       # 判定为源的时间比例阈值

print("=" * 70)
print(f"处理数据集: {DATASET_NAME}")
print(f"输出模式: 纯文本 (用于 FGSSI 模型输入)")
print("=" * 70)

# ============================================================================ 
# 步骤 1: 读取图结构并建立索引映射
# ============================================================================ 
print("\n[步骤 1] 读取 Edges 并构建 u2idx 映射...")

unique_users = set()
edges_list = []

with open(EDGES_FILE, 'r') as f:
    for line in f:
        line = line.strip()
        if line:
            parts = line.split(',') # 假设是以逗号分隔，如果是空格请修改为 parts = line.split()
            if len(parts) < 2:
                 parts = line.split() # 尝试空格分隔

            if len(parts) >= 2:
                user1, user2 = parts[0].strip(), parts[1].strip()
                unique_users.add(user1)
                unique_users.add(user2)
                edges_list.append((user1, user2))

# 构建映射: User ID -> 0-based Index
sorted_users = sorted(list(unique_users), key=lambda x: int(x) if x.isdigit() else x)
u2idx = {user: idx for idx, user in enumerate(sorted_users)}
n_nodes = len(u2idx)

print(f"  - 节点总数: {n_nodes}")
print(f"  - 边总数: {len(edges_list)}")

# 保存 u2idx (可选，方便后续查阅)
with open(OUTPUT_U2IDX_FILE, 'wb') as f:
    pickle.dump(u2idx, f)

# ============================================================================ 
# 步骤 2: 生成图结构文件 (_A.txt)
# ============================================================================ 
print(f"\n[步骤 2] 生成图结构文件: {os.path.basename(OUTPUT_A_FILE)}...")

with open(OUTPUT_A_FILE, 'w') as f:
    for u, v in edges_list:
        if u in u2idx and v in u2idx:
            f.write(f"{u2idx[u]} {u2idx[v]}\n")

# ============================================================================ 
# 步骤 3: 处理级联数据，生成 Labels 和 Snapshots
# ============================================================================ 
print(f"\n[步骤 3] 处理级联并生成 Labels 和 Snapshots...")

valid_cascades_count = 0
skipped_cascades_count = 0

# 准备写入文件
f_labels = open(OUTPUT_LABELS_FILE, 'w')
f_snapshots = open(OUTPUT_SNAPSHOTS_FILE, 'w')

with open(CASCADES_FILE, 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        # 解析级联行
        # 格式通常为: user1 time1, user2 time2, ... 或者 user1,time1 user2,time2 ...
        # 这里适配原来 buildDataset.py 的解析逻辑
        chunks = line.split(',') # 假设 chunk 之间用逗号分隔
        if len(chunks) < 2:
             chunks = line.split() # 尝试空格

        userlist = []
        timestamplist = []

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk: continue
            
            parts = chunk.split()
            if len(parts) >= 2:
                u = parts[0].strip()
                t = parts[-1].strip() # 取最后一个作为时间，防止中间有额外信息
                
                if u in u2idx:
                    try:
                        userlist.append(u2idx[u])
                        timestamplist.append(float(t))
                    except ValueError:
                        continue
        
        if len(userlist) < MIN_CASCADE_SIZE:
            skipped_cascades_count += 1
            continue

        # 排序 (按时间)
        combined = sorted(zip(userlist, timestamplist), key=lambda x: x[1])
        userlist = [x[0] for x in combined]
        timestamplist = [x[1] for x in combined]

        # 去重 (保留最早感染时间)
        seen = set()
        unique_users = []
        unique_times = []
        for u, t in zip(userlist, timestamplist):
            if u not in seen:
                seen.add(u)
                unique_users.append(u)
                unique_times.append(t)
        
        userlist = unique_users
        timestamplist = unique_times

        # --- 确定源节点 (Labels) ---
        if not timestamplist:
            skipped_cascades_count += 1
            continue

        min_t = min(timestamplist)
        max_t = max(timestamplist)
        duration = max_t - min_t

        source_indices = []
        if duration == 0:
            source_indices = userlist[:max(1, int(len(userlist)*SOURCE_RATIO))] # 简单取前几个
        else:
            norm_times = [(t - min_t) / duration for t in timestamplist]
            source_indices = [u for u, nt in zip(userlist, norm_times) if nt <= SOURCE_RATIO]
        
        if len(source_indices) < MIN_SOURCE_NODES:
            source_indices = userlist[:MIN_SOURCE_NODES] # 强制取第一个

        # 写入 Labels 文件
        f_labels.write(" ".join(map(str, source_indices)) + "\n")

        # --- 生成 Snapshots ---
        # 按照您的要求：每个样本取最后一个传播快照序列
        # 并且为了适配 pick_T_num=1，我们将这个最终状态写入 1 次
        
        # 构建最终状态向量 (全0向量，感染位置置1)
        # 注意：这里直接输出文本行，不构建巨大的矩阵以节省内存
        
        # 优化：如果是稀疏输出，直接构造字符串
        # 但 snapshots 文件要求是 dense 的 0/1 序列，空格分隔
        
        # 创建一个全 '0' 的列表
        snapshot_state = ['0'] * n_nodes
        for infected_node_idx in userlist:
            snapshot_state[infected_node_idx] = '1'
        
        snapshot_line = " ".join(snapshot_state) + "\n"
        
        # 重复写入 PICK_T_NUM 次
        for _ in range(PICK_T_NUM):
            f_snapshots.write(snapshot_line)

        valid_cascades_count += 1
        if valid_cascades_count % 100 == 0:
            print(f"  已处理 {valid_cascades_count} 个样本...", end='\r')

f_labels.close()
f_snapshots.close()

print(f"\n处理完成!")
print(f"  - 有效样本数: {valid_cascades_count}")
print(f"  - 跳过样本数: {skipped_cascades_count}")
print(f"  - 生成文件:")
print(f"    1. {OUTPUT_A_FILE}")
print(f"    2. {OUTPUT_LABELS_FILE}")
print(f"    3. {OUTPUT_SNAPSHOTS_FILE}")

print(f"请将 args.py 中的参数修改为:")
print(f"  dataset = '{DATASET_NAME}'")
print(f"  network_verNum = {n_nodes}")
print(f"  graph_num = {valid_cascades_count}")
print(f"  pick_T_num = {PICK_T_NUM}")
