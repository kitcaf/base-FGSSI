import math
import sys
import time
import torch
import heapq
import args as args
import numpy as np
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx

from dataReader import DataReader
from dataLodaer import GraphData
from model import GCN
from model import Prop_esNet
from model import GAT
from metrics_utils import compute_all_metrics, precompute_shortest_paths, find_optimal_threshold_f1, calculate_fixed_threshold_metrics
from sklearn.metrics import f1_score, precision_score, roc_auc_score

from scipy.spatial import distance
from torch.utils.data import DataLoader

# 移除低效的多线程池，改用 PyTorch 向量化操作
# from multiprocessing.dummy import Pool as Pool

args.device = torch.device(args.device)
print(args.device)

args.filters = list(map(int, args.filters.split(',')))
args.lr_decay_steps = list(map(int, args.lr_decay_steps.split(',')))
loss_fn = F.cross_entropy

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
torch.manual_seed(args.seed)
rnd_state = np.random.RandomState(args.seed)


def prop_estimation(datareader_all):
    print("Creating Prop_esNet...")
    prob_es_net = Prop_esNet(datareader_all.data['adj_list'][0])
    print("Moving to device...")
    prob_es_net = prob_es_net.to(args.device)
    print("Creating optimizer...")
    optimizer_prob = optim.Adam(prob_es_net.parameters(), lr=0.005)
    print("Setting train mode...")
    prob_es_net.train()
    print("Starting training loop...")
    loss_min = 10000
    for epoch in range(10):
        print(f'Starting epoch {epoch}...')
        for i, snapshot_5 in enumerate(datareader_all.data['snapshots']):
            optimizer_prob.zero_grad()
            snapshot_pred = prob_es_net(snapshot_5, list(range(1, args.pick_T_num + 1)))
            loss = prob_es_net.loss(snap_pred=snapshot_pred.float(), snapshot=snapshot_5)
            loss.backward()
            optimizer_prob.step()
            prob_es_net.parameters_correction()

            if i % 5 == 0:
                print('epoch', (epoch+1), 'at', i, '/', len(datareader_all.data['snapshots']), 'sample loss: ', loss.item())

            if epoch >= 8 or True:
                if loss_min > loss.item():
                    loss_min = loss.item()
                    state = {'net': prob_es_net, 'net_params': prob_es_net.state_dict(),
                             'optimizer': optimizer_prob.state_dict(), 'epoch': epoch}
                    torch.save(state, './data/modelpara_trainingAvailable_abs_%s.pth' % args.dataset)

    print('propagation training completed.......')
    return prob_es_net.weight.detach().cpu().numpy()

def dynamicFea(datareader_all):

    avg_infl = torch.mean(network_W)
    neighbor_sum = datareader_all.data['adj_list'].sum(1)
    shpae_GTV = datareader_all.data['snapshots'].shape
    influnce_data = np.zeros((shpae_GTV[0], shpae_GTV[1], shpae_GTV[2], 4))
    for graph_index in range(shpae_GTV[0]):
        for T_index in range(shpae_GTV[1]):
            snap_one = datareader_all.data['snapshots'][graph_index, T_index, :]
            influnce_data[graph_index, T_index, :, 0] = 1 - snap_one
            influnce_data[graph_index, T_index, :, 1] = snap_one

            for node_index in range(shpae_GTV[2]):
                snap_one_node = snap_one.copy()
                node_influence = network_W[node_index, :].clone()  # 198
                node_influence_uninfe = network_W[node_index, :].clone()

                snap_one_node[torch.where(node_influence == 0)[0].cpu()] = 0
                infe_num = snap_one_node.sum()
                total_num = neighbor_sum[0, node_index]

                node_influence[np.where(snap_one_node == 0)[0]] = 0
                node_influence_uninfe[np.where(snap_one_node == 1)[0]] = 0

                influnce_data[graph_index, T_index, node_index, 2] = torch.sum(node_influence).cpu() / total_num
                influnce_data[graph_index, T_index, node_index, 3] = avg_infl - (torch.sum(node_influence_uninfe).cpu() / total_num)

    np.save('./data/dynamic_Feas_%s.npy' % args.dataset, influnce_data)
    return influnce_data


def staticFea_relative(datareader_all):
    avg_infl = torch.mean(network_W)
    neighbor_sum = datareader_all.data['adj_list'].sum(1)
    shpae_GTV = datareader_all.data['snapshots'].shape
    influnce_data = np.zeros((shpae_GTV[0], shpae_GTV[1], shpae_GTV[2], 2))
    for graph_index in range(shpae_GTV[0]):
        for T_index in range(shpae_GTV[1]):
            snap_one = datareader_all.data['snapshots'][graph_index, T_index, :]

            for node_index in range(shpae_GTV[2]):

                snap_one_node = snap_one.copy()
                snap_one_node[np.where(datareader_all.data['adj_list'][0, node_index, :] == 0)] = 0
                infe_num = snap_one_node.sum()
                total_num = neighbor_sum[0, node_index]
                inf_rate = infe_num / total_num
                uninf_rate = 1 - inf_rate

                influnce_data[graph_index, T_index, node_index, 0] = inf_rate
                influnce_data[graph_index, T_index, node_index, 1] = uninf_rate

    np.save('./data/static_Feas_%s.npy' % args.dataset, influnce_data)
    return influnce_data

def staticFea_abs(datareader_all):
    neighbor_sum = datareader_all.data['adj_list'].sum(1)
    max_Nei = max(neighbor_sum[0])
    h4 = neighbor_sum[0]/max_Nei
    h5 = np.zeros(args.network_verNum)
    G = nx.from_numpy_matrix(datareader_all.data['adj_list'])
    eigenvector_centrality = nx.eigenvector_centrality_numpy(G)
    for node_index in range(args.network_verNum):
        h5[node_index] = eigenvector_centrality.get(node_index, 0)
    
    shpae_GTV = datareader_all.data['snapshots'].shape
    influnce_data = np.zeros((shpae_GTV[0], shpae_GTV[1], shpae_GTV[2], 4))  # h6 #h7
    for graph_index in range(shpae_GTV[0]):
        for T_index in range(shpae_GTV[1]):
            snap_one = datareader_all.data['snapshots'][graph_index, T_index, :]

            for node_index in range(shpae_GTV[2]):

                snap_one_node = snap_one.copy()
                snap_one_node[np.where(datareader_all.data['adj_list'][0, node_index, :] == 0)] = 0

                infe_num = snap_one_node.sum()
                total_num = neighbor_sum[0, node_index]

                inf_rate = infe_num / max_Nei
                uninf_rate = (total_num-infe_num) / max_Nei

                influnce_data[graph_index, T_index, node_index, 0] = h4[node_index]
                influnce_data[graph_index, T_index, node_index, 1] = h5[node_index]
                influnce_data[graph_index, T_index, node_index, 2] = inf_rate
                influnce_data[graph_index, T_index, node_index, 3] = uninf_rate
                # print(graph_index, "", T_index, "", influnce_data[graph_index, T_index, node_index, :])

    np.save('./data/static_Feas_%s.npy' % args.dataset, influnce_data)
    return influnce_data


def collate_batch(batch):
    B = len(batch)
    # batch[0][3] is (T, N, F), so channels is at index 2
    Chanels = batch[0][3].shape[2]
    N_nodes_max = args.network_verNum

    A = torch.zeros(1, N_nodes_max, N_nodes_max)
    A[0, :, :] = batch[0][0]

    x = torch.zeros(B, args.pick_T_num, N_nodes_max, Chanels)
    P = torch.zeros(B, args.pick_T_num, N_nodes_max)
    
    # Find maximum label length in this batch to handle variable source numbers
    max_label_len = max(len(batch[b][1]) for b in range(B))
    labels = torch.zeros(B, max_label_len)
    
    for b in range(B):
        x[b, :, :, :] = batch[b][3]
        P[b, :, :] = batch[b][2]
        # Pad shorter labels with -1 to distinguish from valid node indices
        label_len = len(batch[b][1])
        labels[b, :label_len] = batch[b][1]
        # Fill remaining positions with -1 for padding
        if label_len < max_label_len:
            labels[b, label_len:] = -1

    N_nodes = torch.from_numpy(np.array(N_nodes_max)).long()

    return [A, labels, P, x, N_nodes]


def Dice_similar(adj):
    S = torch.zeros(adj.shape[0], adj.shape[0])
    for row in range(adj.shape[0]):
        for col in range(adj.shape[0]):
            if row == col:
                S[row][col] = 1
            if row < col:
                s_i_j = 1 - distance.dice(adj[row], adj[col])
                S[row][col] = s_i_j
                S[col][row] = s_i_j
    np.save('./data/Dice_%s.npy' % args.dataset, S.numpy())
    return S


def Attetion_M(pred, bidirectional=False):  # Batch * T * V * 2
    mid = int(pred.shape[3]/2)

    if bidirectional is True:  # pred: Batch * T * V * 4
        pred_forward = pred[:, :, :, :mid]                 # pred_avg: Batch * T * V * 2
        pred_backward = pred[:, :, :, mid:2*mid]
        pred_2d = (pred_forward+pred_backward)/2
    else:
        pred_2d = pred
    # Use the last time step instead of hardcoded index 4
    return pred_2d[:, -1, :, :]

def F_score_computation(pred, labels_mul_hot, source_num):
    # Optimized using PyTorch GPU operations instead of heapq/CPU loops
    # pred: (Batch, 2, V) -> We care about pred[:, 1, :] (Infected probability)
    # labels_mul_hot: (Batch, V)
    
    probs = pred[:, 1, :] # (Batch, V) 
    
    # Get top K indices for each batch
    _, top_indices = torch.topk(probs, k=source_num, dim=1) # (Batch, source_num)
    
    # Gather labels at the top indices
    # labels_mul_hot is (Batch, V)
    gathered_labels = torch.gather(labels_mul_hot, 1, top_indices) # (Batch, source_num)
    
    # Calculate Precision (which is proportional to F-score in this context logic)
    # The original logic was summing 1/source_num for each hit.
    # Total score = (Hits / source_num)
    hits = gathered_labels.sum(dim=1) # (Batch,)
    f_scores_batch = hits / source_num
    
    return f_scores_batch.mean().item()

def create_ADG(T, device):
    ADG = torch.zeros(T, T).to(device)
    for i in range(T):
        for j in range(T):
            if abs(i-j) <= 1:
                ADG[i, j] = 1
    return ADG

def train(train_loader, epoch):
    matrixA = torch.from_numpy(train_loader.dataset.adj_list[0]).to(args.device)
    D = torch.diag(matrixA.sum(1)).to(args.device)
    D_hat = D ** (-0.5)
    D_hat[torch.isinf(D_hat)] = 0
    I = torch.eye(matrixA.shape[0]).to(args.device)
    A_hat = (D_hat @ (matrixA + I) @ D_hat).to(args.device).float()
    # A_hat_batch = A_hat.unsqueeze(0).unsqueeze(0).tile(args.batch_size, args.pick_T_num, 1, 1).float()


    start = time.time()
    train_loss, n_samples, F_score_total = 0, 0, 0
    for batch_idx, data in enumerate(train_loader):
        opt.zero_grad()
        B = data[3].shape[0]
        for i in range(len(data)):
            data[i] = data[i].to(args.device)

        output = torch.zeros(data[3].shape[0], data[3].shape[1], data[3].shape[2], args.output_GCN).to(args.device)
        for T_index in range(args.pick_T_num):
            # optimizers[T_index].zero_grad()
            feature_encode_onestamp = GCN_models_CU[T_index](data, T_index)

            output[:, T_index, :, :] = feature_encode_onestamp  # output: Batch * T * N * Output

        labels = data[1]  # Batch * source_num (padded)
        labels_mul_hot = torch.zeros(B, args.network_verNum).to(args.device)
        for i in range(B):
            seed_vec = labels[i].long()
            # Filter out padding values (-1)
            valid_seeds = seed_vec[seed_vec >= 0]
            if len(valid_seeds) > 0:
                labels_mul_hot[i, :][valid_seeds] = 1  # Batch * N


        if output.shape[3] == 1:
            earlystamp = data[3][:, 0, :, :]
            earlystamp = earlystamp[:, :, 1]
            output = torch.relu(output).squeeze(-1)  # output: Batch * T * N
            output = (output + earlystamp.unsqueeze(1).repeat(1, args.pick_T_num, 1))/2
            output = output.unsqueeze(3)  # Batch * T * N * 1


        if args.bi_GRU is True:
            pred = torch.zeros(B, args.pick_T_num, args.network_verNum, 4).to(args.device)
        else:
            pred = torch.zeros(B, args.pick_T_num, args.network_verNum, 2).to(args.device)

        # --- OPTIMIZED MATRIX MULTIPLICATION (Vectorized) ---
        # data[3]: (Batch, T, V, F_in)
        # A_hat: (V, V)
        # Goal: out_[b, t] = A_hat @ data[3][b, t]
        # Reshape data[3] to (Batch*T, V, F_in) to use efficient broadcasting/matmul
        B, T, V, F_in = data[3].shape
        data_reshaped = data[3].view(B * T, V, F_in)
        
        # A_hat (V, V) @ (B*T, V, F_in) -> (B*T, V, F_in)
        # PyTorch matmul broadcasts A_hat efficiently
        out_matrix_mul = torch.matmul(A_hat, data_reshaped)
        
        # Reshape back to (Batch, T, V, F_in)
        out_matrix_mul = out_matrix_mul.view(B, T, V, F_in)
        
        # Concatenate: output (B, T, V, Out_GCN) + out_matrix_mul (B, T, V, F_in)
        out_ = torch.concat((output, out_matrix_mul), dim=3).float()
        
        # --- OPTIMIZED GRU (Vectorized) ---
        # out_: (Batch, T, V, Hidden_Input)
        # Target GRU input: (Batch_GRU, Seq_Len, Input_Size)
        # We treat each node as an independent sequence.
        # Batch_GRU = Batch * V
        B, T, V, H_in = out_.shape
        
        # Permute to (Batch, V, T, H_in) then reshape to (Batch*V, T, H_in)
        gru_input = out_.permute(0, 2, 1, 3).contiguous().view(B * V, T, H_in)
        
        # Run GRU once for all nodes in all batches (Massive speedup)
        gru_out, _ = GRU_model(gru_input) # (B*V, T, H_out)
        
        # Reshape back: (B*V, T, H_out) -> (B, V, T, H_out)
        # Then permute to (B, T, V, H_out) to match original 'pred' shape expectation
        gru_out = gru_out.view(B, V, T, -1)
        pred = gru_out.permute(0, 2, 1, 3).contiguous()
        
        # -------------------------------------

        pred_att = torch.zeros(data[3].shape[0], args.network_verNum, 2).to(args.device)
        if args.GAT is True:
            ADG = create_ADG(args.pick_T_num, args.device)
            for b_idx in range(data[3].shape[0]):
                pred_att[b_idx, :, :] = GAT_model(pred[b_idx, :, :, :], ADG)
            pred = pred_att

        else:
            pred = Attetion_M(pred, bidirectional=True)   # Batch, V, 2


        pred = torch.transpose(pred, 1, 2)
        loss = GCN_models_CU[0].weight_loss(pred=pred, label_sourceNum=labels.long(), label_hot=labels_mul_hot.long(), prob_pred=output[:, 0, :, :])
        loss.backward()
        opt.step()

        time_iter = time.time() - start
        train_loss += loss.item() * len(output)
        n_samples += len(output)
        F_score_total += len(output) * F_score_computation(pred, labels_mul_hot,
                                    source_num=args.source_num)  # pred: (Batch, 2, V)   labels_mul_hot: (Batch, V)
        if batch_idx % args.log_interval == 0 or batch_idx == len(train_loader) - 1 or 0 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f} (avg: {:.6f})\tF-score:{:.4f} \tsecond/iteration: {:.4f}'.format(
                epoch + 1, n_samples, len(train_loader.dataset),
                100. * (batch_idx + 1) / len(train_loader), loss.item(), train_loss / n_samples, F_score_total / n_samples,
                time_iter / (batch_idx + 1)))

def evaluate_model(data_loader, dist_matrix_global, fixed_threshold=None, mode='Test'):
    GRU_model.eval()
    GAT_model.eval()

    start = time.time()
    test_loss, n_samples = 0, 0
    
    # Collection of (y_true, y_scores) for all cascades in the test set
    cascade_data = []
    
    # 预先计算 A_hat（只需计算一次）
    matrixA = torch.from_numpy(data_loader.dataset.adj_list[0]).to(args.device)
    D = torch.diag(matrixA.sum(1)).to(args.device)
    D_hat = D ** (-0.5)
    D_hat[torch.isinf(D_hat)] = 0
    I = torch.eye(matrixA.shape[0]).to(args.device)
    A_hat = (D_hat @ (matrixA + I) @ D_hat).to(args.device).float()

    with torch.no_grad():  # 测试时禁用梯度计算
        for batch_idx, data in enumerate(data_loader):
            B = data[3].shape[0]
            for i in range(len(data)):
                data[i] = data[i].to(args.device)
            output = torch.zeros(data[3].shape[0], data[3].shape[1], data[3].shape[2], args.output_GCN).to(args.device)
            for T_index in range(args.pick_T_num):
                feature_encode_onestamp = GCN_models_CU[T_index](data, T_index)

                output[:, T_index, :, :] = feature_encode_onestamp  # output: Batch * T * N * Output

            labels = data[1]  # Batch * source_num (padded)
            labels_mul_hot = torch.zeros(B, args.network_verNum).to(args.device)
            for i in range(B):
                seed_vec = labels[i].long()
                # Filter out padding values (-1)
                valid_seeds = seed_vec[seed_vec >= 0]
                if len(valid_seeds) > 0:
                    labels_mul_hot[i, :][valid_seeds] = 1  # Batch * N

            if output.shape[3] == 1:
                earlystamp = data[3][:, 0, :, :]  # Batch * N * Feature
                earlystamp = earlystamp[:, :, 1]
                output = torch.relu(output).squeeze(-1)  # output: Batch * T * N
                output = (output + earlystamp.unsqueeze(1).repeat(1, args.pick_T_num, 1))/2
                output = output.unsqueeze(3)  # Batch * T * N * 1

            # --- OPTIMIZED MATRIX MULTIPLICATION (Vectorized) ---
            B, T, V, F_in = data[3].shape
            data_reshaped = data[3].view(B * T, V, F_in)
            out_matrix_mul = torch.matmul(A_hat, data_reshaped)
            out_matrix_mul = out_matrix_mul.view(B, T, V, F_in)
            out_ = torch.concat((output, out_matrix_mul), dim=3).float()
            
            # --- OPTIMIZED GRU (Vectorized) ---
            B, T, V, H_in = out_.shape
            gru_input = out_.permute(0, 2, 1, 3).contiguous().view(B * V, T, H_in)
            gru_out, _ = GRU_model(gru_input)
            gru_out = gru_out.view(B, V, T, -1)
            pred = gru_out.permute(0, 2, 1, 3).contiguous()
            # -------------------------------------

            # Attention
            pred_att = torch.zeros(data[3].shape[0], args.network_verNum, 2).to(args.device)
            if args.GAT is True:
                ADG = create_ADG(args.pick_T_num, args.device)
                for b_idx in range(data[3].shape[0]):
                    pred_att[b_idx, :, :] = GAT_model(pred[b_idx, :, :, :], ADG)
                pred = pred_att
            else:
                pred = Attetion_M(pred, bidirectional=True)   # Batch, V, 2

            pred = torch.transpose(pred, 1, 2)  # pred: (Batch, 2, V)   labels_mul_hot: (Batch, V)
            loss_ = GCN_models_CU[0].loss(pred=pred, label_sourceNum=labels.long(), label_hot=labels_mul_hot.long(), prob_pred=output[:, 0, :, :])
            test_loss += loss_.item() * len(output)
            n_samples += len(output)

            # Collect data for dynamic thresholding and AUC
            for b in range(pred.shape[0]):
                # Get probability scores for being source (class 1)
                prob_scores = pred[b, 1, :].detach().cpu().numpy()
                true_labels = labels_mul_hot[b, :].cpu().numpy()
                
                # Determine infected area from the last snapshot
                infected_mask = data[3][b, -1, :, 1].cpu().numpy() == 1
                infected_indices = np.where(infected_mask)[0]
                
                if len(infected_indices) > 0:
                    prob_infected = prob_scores[infected_indices]
                    label_infected = true_labels[infected_indices]
                    # 保存感染区数据和节点索引（用于AED）
                    cascade_data.append((label_infected, prob_infected, infected_indices))

    # Calculate Metrics
    if len(cascade_data) == 0:
        print(f"No cascade data found for {mode}.")
        return 0, 0

    # 拆分数据用于不同指标计算
    cascade_data_for_f1 = [(label, prob) for label, prob, _ in cascade_data]
    
    # Calculate AUC (Independent of threshold)
    auc_list = []
    for y_true, y_score in cascade_data_for_f1:
        if len(np.unique(y_true)) > 1:
            try:
                auc_list.append(roc_auc_score(y_true, y_score))
            except ValueError:
                pass
    avg_auc = np.mean(auc_list) if auc_list else 0.0

    # Threshold determination / application
    if fixed_threshold is None:
        # Validation mode: Find best threshold
        best_th, _, best_f1, best_pre = find_optimal_threshold_f1(cascade_data_for_f1)
        final_th = best_th
        final_f1 = best_f1
        final_pre = best_pre
        print_prefix = "Val Best"
    else:
        # Test mode: Use fixed threshold
        final_th = fixed_threshold
        final_f1, final_pre = calculate_fixed_threshold_metrics(cascade_data_for_f1, fixed_threshold)
        print_prefix = "Test"

    
    # Calculate additional metrics: MAP, P@K, AED
    map_scores = []
    pk_scores = []
    aed_scores = []
    
    for label_infected, prob_infected, infected_indices in cascade_data:
        num_sources = int(np.sum(label_infected))
        num_infected = len(label_infected)
        
        if num_sources > 0 and num_infected > 0:
            # 计算当前cascade的指标
            metrics = compute_all_metrics(
                y_true_prob=prob_infected,
                y_true_binary=label_infected,
                map_top_k=num_infected,  # MAP在感染区范围内计算
                pk_top_k=num_sources,    # P@K的K等于真实源点数
                aed_top_k=num_sources,   # AED截断长度为真实源点数
                dist_matrix=dist_matrix_global,
                adj_matrix=None,
                node_indices=infected_indices  # 传入感染区节点在全图中的索引
            )
            map_scores.append(metrics['MAP'])
            pk_scores.append(metrics['P@K'])
            aed_scores.append(metrics['AED'])
    
    # 计算平均值
    avg_map = np.mean(map_scores) if len(map_scores) > 0 else 0.0
    avg_pk = np.mean(pk_scores) if len(pk_scores) > 0 else 0.0
    avg_aed = np.mean(aed_scores) if len(aed_scores) > 0 else 0.0

    time_iter = time.time() - start
    print("\033[0;31;40m",
          '{} Results: Loss: {:.6f}\tTime: {:.4f}s'.format(mode, test_loss / n_samples, time_iter),
          "\033[0m")
    print("\033[0;31;40m",
          '{} Threshold: {:.2f}\tAUC: {:.4f}\tF1: {:.4f}\tPrecision: {:.4f}'.format(
              print_prefix, final_th, avg_auc, final_f1, final_pre),
          "\033[0m")
    print("\033[0;31;40m",
          'MAP: {:.4f}\tP@K_true: {:.4f}\tAED: {:.4f}'.format(
              avg_map, avg_pk, avg_aed),
          "\033[0m")
    
    return final_th, final_f1


test_flag = False
n_folds = args.folds
print("Initializing DataReader...")
datareader = DataReader(data_dir='./data/%s/' % args.dataset,
                        rnd_state=rnd_state,
                        folds=n_folds,
                        use_cont_node_attr=args.use_cont_node_attr) if test_flag is False else None
print("DataReader initialized.")

# 1. Restoring Matrix Information
prop_model_file = './data/modelpara_trainingAvailable_abs_%s.pth' % args.dataset
if os.path.exists(prop_model_file):
    print(f"Propagation model file already exists, skipping training: {prop_model_file}")
else:
    print("Starting prop_estimation (this may take several minutes)...")
    prop_estimation(datareader)
    print(f"Propagation model saved to: {prop_model_file}")
# network_W = torch.load('./data/modelpara.pth')['net_params']['weight'].detach().cpu().numpy()
network_W = torch.load(prop_model_file, map_location="cpu", weights_only=False)['net_params']['weight'].to(args.device)
# network_W = torch.load('./data/modelpara_trainingAvailable_abs.pth')['net_params']['weight'].to(args.device)
# network_W_batch = network_W.repeat(args.graph_num, 1, 1).detach().cpu().numpy()
# datareader.data['features_T0'] = np.concatenate((datareader.data['features_T0'], network_W_batch), axis=2)
# datareader.data['features_T1'] = np.concatenate((datareader.data['features_T1'], network_W_batch), axis=2)
# datareader.data['features_T2'] = np.concatenate((datareader.data['features_T2'], network_W_batch), axis=2)
# datareader.data['features_T3'] = np.concatenate((datareader.data['features_T3'], network_W_batch), axis=2)
# datareader.data['features_T4'] = np.concatenate((datareader.data['features_T4'], network_W_batch), axis=2)

# 2. Generate dynamic information
import os
dynamic_feas_file = './data/dynamic_Feas_%s.npy' % args.dataset
if os.path.exists(dynamic_feas_file):
    print(f"Dynamic features file already exists, skipping generation: {dynamic_feas_file}")
else:
    print(f"Generating dynamic features (this may take 10-30 minutes for large datasets)...")
    dynamicFea(datareader)
    print(f"Dynamic features saved to: {dynamic_feas_file}")
# staticFea_relative(datareader)
# staticFea_abs(datareader)

# Load dynamic features that were just generated
print("Loading dynamic features...")
dyn_feas = np.load('./data/dynamic_Feas_%s.npy' % args.dataset)
for t in range(args.pick_T_num):
    datareader.data['features_T' + str(t)] = np.concatenate((datareader.data['features_T' + str(t)], dyn_feas[:, t, :, :]), axis=2)
print(f"Features shape after adding dynamic features: {datareader.data['features_T0'].shape}")

# Skip optional static features - these files don't exist since the functions are commented out
# static_feas = np.load('./data/static_Feas_%s.npy' % args.dataset)
# for t in range(args.pick_T_num):
#     datareader.data['features_T' + str(t)] = np.concatenate((datareader.data['features_T' + str(t)], static_feas[:, t, :, :]), axis=2)

# feas_4567 = np.load('./data/static_Feas_%s_4567.npy' % args.dataset)
# for t in range(args.pick_T_num):
#     datareader.data['features_T' + str(t)] = np.concatenate((datareader.data['features_T' + str(t)], feas_4567[:, t, :, :]), axis=2)
# ------------------------------------------------
# datareader.data['features_T0'] = np.concatenate((datareader.data['features_T0'], dyn_feas[:, 0, :, :]), axis=2)
# datareader.data['features_T1'] = np.concatenate((datareader.data['features_T1'], dyn_feas[:, 1, :, :]), axis=2)
# datareader.data['features_T2'] = np.concatenate((datareader.data['features_T2'], dyn_feas[:, 2, :, :]), axis=2)
# datareader.data['features_T3'] = np.concatenate((datareader.data['features_T3'], dyn_feas[:, 3, :, :]), axis=2)
# datareader.data['features_T4'] = np.concatenate((datareader.data['features_T4'], dyn_feas[:, 4, :, :]), axis=2)


# Load or generate Dice similarity matrix
dice_file = './data/Dice_%s.npy' % args.dataset
if os.path.exists(dice_file):
    print(f"Dice similarity matrix file exists, loading: {dice_file}")
    dice_M = torch.from_numpy(np.load(dice_file)).to(args.device)
else:
    print(f"Generating Dice similarity matrix (this may take a long time for large graphs)...")
    dice_M = Dice_similar(datareader.data['adj_list'][0]).to(args.device)
    print(f"Dice similarity matrix saved to: {dice_file}")

# Precompute shortest paths for AED metric
dist_matrix_global = precompute_shortest_paths(datareader.data['adj_list'][0])

for fold_id in range(n_folds):

    loaders = []

    for split in ['train', 'val', 'test']:

        gdata = GraphData(fold_id=fold_id,

                          datareader=datareader,

                          split=split)



        loader = DataLoader(gdata,

                            batch_size=args.batch_size,

                            shuffle=True,

                            num_workers=args.threads,

                            collate_fn=collate_batch)

        loaders.append(loader)



    print('\nFOLD {}/{}, train {}, val {}, test {}'.format(fold_id + 1, n_folds, len(loaders[0].dataset), len(loaders[1].dataset),

                                                   len(loaders[2].dataset)))





    GCN_models_CU = []

    optimizers = []

    schedulers = []

    for i in range(args.pick_T_num):

        GCN_model_CU = GCN(in_features=2,

                        out_features=args.output_GCN,

                        n_hidden=args.n_hidden,

                        filters=args.filters,

                        dropout=args.dropout,

                        behavior_identity=args.behavior_identity,

                        FC = True,

                        Dice_M1=dice_M).to(args.device)  # network_W

        GCN_models_CU.append(GCN_model_CU)



    # Calculate GRU input dimension based on loaded features

    # Current input: GCN output(1) + data features(6) = 7

    # data[3] shape: (B, T, V, 6) where 6 = original features(2) + dynamic features(4)

    # out_ = concat(output, data[3]) where output shape is (B, T, V, 1)

    gru_input_dim = 1 + 6  # GCN output(1) + all data features(6) = 7

    GRU_model = nn.GRU(gru_input_dim, hidden_size=2, num_layers=3, batch_first=True,

                       bidirectional=args.bi_GRU).to(args.device)



    GAT_model = GAT(nfeat=4, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=args.nhead).to(args.device)



    print('\nInitialize model')

    print(GCN_models_CU[0])

    train_params = list(filter(lambda p: p.requires_grad, GCN_models_CU[0].parameters()))

    print('N trainable parameters:', np.sum([p.numel() for p in train_params]))





    print('-------------------------------------------------------------------------------------------')

    print(GRU_model)

    train_params3 = list(filter(lambda p: p.requires_grad, GRU_model.parameters()))

    print('N trainable parameters:', np.sum([p.numel() for p in train_params3]))



    print('-------------------------------------------------------------------------------------------')

    print(GAT_model)

    train_params4 = list(filter(lambda p: p.requires_grad, GAT_model.parameters()))

    print('N trainable parameters:', np.sum([p.numel() for p in train_params4]))





    params_list = []

    for model in GCN_models_CU:

        params_list.append({'params': model.parameters(), 'lr': args.lr_GCN_CU})

    

    params_list.append({'params': GRU_model.parameters(), 'lr': args.lr_GRU})

    params_list.append({'params': GAT_model.parameters(), 'lr': args.lr_GAT})



    opt = torch.optim.Adam(params_list)

    for epoch in range(args.epochs):

        for i in range(len(GCN_models_CU)):

            GCN_models_CU[i].train()

        # GCN_model_Fea.train()

        GRU_model.train()

        GAT_model.train()

        train(loaders[0], epoch)

    

    # Validation step to find optimal threshold

    print("Validating to find optimal threshold...")

    best_th_val, _ = evaluate_model(loaders[1], dist_matrix_global, mode='Val')

    

    # Testing step using the validation threshold

    print(f"Testing with Validation Threshold: {best_th_val:.2f}...")

    acc = evaluate_model(loaders[2], dist_matrix_global, fixed_threshold=best_th_val, mode='Test')
