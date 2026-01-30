"""
评测指标计算模块
计算源定位任务中的专用指标：MAP、P@K_true、AED
"""

import numpy as np
from scipy.sparse.csgraph import shortest_path
from sklearn.metrics import f1_score, precision_score, roc_auc_score


def precompute_shortest_paths(adj_matrix):
    """
    预计算全图最短路径矩阵（无权最短跳数）
    仅需计算一次，后续指标计算直接查表，避免重复耗时。

    参数：
        adj_matrix: numpy 数组或 scipy sparse 矩阵，形状 [N, N]

    返回：
        dist_matrix: numpy 数组，形状 [N, N]，dist[i, j] 为 i 到 j 的最短跳数
    """
    dist = shortest_path(csgraph=adj_matrix, directed=False, unweighted=True, return_predecessors=False)
    return np.asarray(dist)


def calculate_map(y_true_prob, y_true_binary, top_k):
    """
    计算平均精度均值 (Mean Average Precision, MAP)
    map的k的范围是从1 ~ 感染区的节点
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        top_k: 评估时截断的长度（例如感染节点数）
    
    返回：
        map_score: MAP分数（0-1之间）
    
    说明：
        - 只在前 num_sources 个节点范围内计算
        - 根据概率降序排列，计算精度曲线下的面积
    """
    # 获取预测概率排序的索引
    sorted_indices = np.argsort(-y_true_prob)  # 降序排列
    k = min(int(top_k), len(sorted_indices))
    if k <= 0:
        return 0.0
    
    # 只取前 top_k 个节点进行评估
    top_k_indices = sorted_indices[:k]
    
    # 计算精度-召回曲线
    tp = 0
    ap = 0.0
    
    for idx, node_idx in enumerate(top_k_indices):
        if y_true_binary[node_idx] == 1:
            tp += 1
            # 精度 = 目前为止找到的正样本数 / 当前位置
            precision_at_k = tp / (idx + 1)
            ap += precision_at_k
    
    # 计算平均精度（除以真实源点数）
    num_true_sources = int(np.sum(y_true_binary))
    map_score = ap / num_true_sources if num_true_sources > 0 else 0.0
    
    return float(map_score)


def calculate_precision_at_k(y_true_prob, y_true_binary, k):
    """
    计算 P@K (Precision at K)
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        k: 评估的前K个节点
    
    返回：
        p_at_k: 前K个节点中真实源点的精度
    
    说明：
        - k 等于真实源点的数量
        - P@K = 前K个节点中正样本数 / K
    """
    # 获取预测概率排序的索引
    sorted_indices = np.argsort(-y_true_prob)  # 降序排列
    k = min(int(k), len(sorted_indices))
    if k <= 0:
        return 0.0
    
    # 只取前 k 个节点
    top_k_indices = sorted_indices[:k]
    
    # 计算精度：前k个中有多少个是真实源点
    tp = np.sum(y_true_binary[top_k_indices])
    p_at_k = tp / k if k > 0 else 0.0
    
    return float(p_at_k)


def calculate_aed(y_true_prob, y_true_binary, dist_matrix=None, adj_matrix=None, top_k=None, node_indices=None):
    """
    计算拓扑容错性 - 平均欧氏距离 (Average Euclidean Distance, AED)
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        dist_matrix: 预计算的最短路径矩阵 [N, N]
        adj_matrix: 备用邻接矩阵（若 dist_matrix 未提供时使用，但开销大）
        top_k: 评估截断长度（通常为真实源点数）
        node_indices: 将当前数组位置映射回全图节点ID的索引列表/数组
    
    返回：
        aed_score: 平均欧氏距离（跳数）
    
    说明：
        - 计算预测错误的节点到最近真实源点的最短路径距离
        - 在长度为 num_sources 的区间内进行判断
        - 如果一个预测的节点不是真实源点，则累加其到最近源点的距离
    """
    n = len(y_true_prob)
    k = int(top_k) if top_k is not None else int(np.sum(y_true_binary))
    k = min(k, n)
    if k <= 0:
        return 0.0
    
    # 预测节点（截断至 top_k）
    sorted_indices = np.argsort(-y_true_prob)
    predicted_local = sorted_indices[:k]
    true_local = np.where(y_true_binary == 1)[0]
    
    # 映射到全图节点ID
    if node_indices is not None:
        node_indices = np.asarray(node_indices)
        predicted_nodes = node_indices[predicted_local]
        true_sources = node_indices[true_local]
    else:
        predicted_nodes = predicted_local
        true_sources = true_local
    
    if len(true_sources) == 0:
        return 0.0
    
    # 获取距离矩阵
    if dist_matrix is None:
        if adj_matrix is None:
            return 0.0
        dist_matrix = precompute_shortest_paths(adj_matrix)
    
    total_distance = 0.0
    error_count = 0
    n_nodes = dist_matrix.shape[0]
    true_sources_set = set(int(x) for x in true_sources.tolist())
    
    for pred in predicted_nodes:
        if int(pred) not in true_sources_set:
            error_count += 1
            distances = dist_matrix[int(pred), true_sources]
            finite_dist = distances[np.isfinite(distances)]
            if finite_dist.size == 0:
                min_distance = n_nodes
            else:
                min_distance = float(finite_dist.min())
            total_distance += min_distance
    
    aed_score = total_distance / error_count if error_count > 0 else 0.0
    return float(aed_score)


def compute_all_metrics(
    y_true_prob,
    y_true_binary,
    map_top_k,
    pk_top_k,
    aed_top_k,
    dist_matrix=None,
    adj_matrix=None,
    node_indices=None
):
    """
    一次性计算所有三个指标
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        map_top_k: MAP 计算时的截断长度（通常为感染节点数）
        pk_top_k: P@K 的 K 值（通常取真实源点数 -- 样本的真实源点数）
        aed_top_k: AED 计算截断长度（样本的真实源点数）
        dist_matrix: 预计算的最短路径矩阵 [N, N]
        adj_matrix: 邻接矩阵，若 dist_matrix 未提供会用它计算（开销大，不推荐）
        node_indices: 将当前位置映射回全图节点ID的索引列表/数组
    
    返回：
        dict: 包含 MAP、P@K、AED 的字典
    """
    num_sources = int(np.sum(y_true_binary))
    map_score = calculate_map(y_true_prob, y_true_binary, map_top_k)
    p_at_k = calculate_precision_at_k(y_true_prob, y_true_binary, pk_top_k)
    aed_score = calculate_aed(
        y_true_prob,
        y_true_binary,
        dist_matrix=dist_matrix,
        adj_matrix=adj_matrix,
        top_k=aed_top_k,
        node_indices=node_indices
    )
    
    return {
        'MAP': map_score,
        'P@K': p_at_k,
        'AED': aed_score,
        'num_sources': num_sources
    }


def find_optimal_threshold_f1(cascade_data):
    """
    动态阈值搜索 (Per-Cascade Dynamic Threshold Search)
    基于 F1 分数最大化寻找最佳阈值，并计算相应的 AUC 和 Precision。

    参数：
        cascade_data: 列表，每个元素为 (y_true, y_score) 的元组
                     y_true: 真实标签数组
                     y_score: 预测概率数组

    返回：
        best_th: 最佳阈值
        avg_auc: 平均 AUC 分数
        best_f1: 最佳 F1 分数
        best_pre: 对应最佳 F1 下的 Precision 分数
    """
    if len(cascade_data) == 0:
        return 0.5, 0.0, 0.0, 0.0

    # 1. 计算 AUC (所有级联的平均值)
    auc_list = []
    for y_true, y_score in cascade_data:
        # AUC 仅在至少有一个正样本和一个负样本时定义
        if len(np.unique(y_true)) > 1:
            try:
                auc_list.append(roc_auc_score(y_true, y_score))
            except ValueError:
                pass 
    avg_auc = np.mean(auc_list) if auc_list else 0.0

    # 2. 动态阈值搜索最佳 F1
    thresholds = np.arange(0.1, 0.95, 0.01)
    best_th = 0.5
    best_f1 = 0.0
    best_pre = 0.0

    for th in thresholds:
        f1_list = []
        pre_list = []
        for y_true, y_score in cascade_data:
            y_pred = (y_score > th).astype(int)
            # 确保每个级联至少预测一个节点
            if y_pred.sum() == 0 and len(y_score) > 0:
                y_pred[np.argmax(y_score)] = 1
            
            f1_list.append(f1_score(y_true, y_pred, zero_division=0))
            pre_list.append(precision_score(y_true, y_pred, zero_division=0))
        
        avg_f1 = np.mean(f1_list)
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_pre = np.mean(pre_list)
            best_th = th
    
        
    
        return best_th, avg_auc, best_f1, best_pre
    
    
    
    
    
    def calculate_fixed_threshold_metrics(cascade_data, threshold):
    
        """
    
        计算给定阈值下的平均 F1 和 Precision
    
        
    
        参数：
    
            cascade_data: 列表，(y_true, y_score)
    
            threshold: 指定阈值
    
            
    
        返回：
    
            avg_f1, avg_pre
    
        """
    
        if len(cascade_data) == 0:
    
            return 0.0, 0.0
    
    
    
        f1_list = []
    
        pre_list = []
    
        for y_true, y_score in cascade_data:
    
            y_pred = (y_score > threshold).astype(int)
    
            # 确保每个级联至少预测一个节点 (与搜索时逻辑保持一致)
    
            if y_pred.sum() == 0 and len(y_score) > 0:
    
                y_pred[np.argmax(y_score)] = 1
    
            
    
            f1_list.append(f1_score(y_true, y_pred, zero_division=0))
    
            pre_list.append(precision_score(y_true, y_pred, zero_division=0))
    
        
    
        return np.mean(f1_list), np.mean(pre_list)
    
    