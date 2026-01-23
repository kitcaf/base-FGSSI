dataset = 'android'  # 修改这里切换数据集: 'android', 'christianity', 'douban', 'twitter'
isRegular=True
# 划分数据集 
folds=1
train_ratio=0.6
val_ratio=0.2
test_ratio=0.2
device='cuda:0'

# 修改数据
pick_T_num=1 #传播传播步数

# 数据集配置表 (自动加载)
dataFeature = {
    'android': {
        'network_verNum': 9940,
        'graph_num': 679,
    },
    'christianity': {
        'network_verNum': 2897,
        'graph_num': 587,
    },
    'douban': {
        'network_verNum': 24688,
        'graph_num': 3485,
    },
    'twitter': {
        'network_verNum': 12627,
        'graph_num': 3454,
    },
}

# 自动从配置表中加载参数
if dataset in dataFeature:
    network_verNum = dataFeature[dataset]['network_verNum']
    graph_num = dataFeature[dataset]['graph_num']
    Nodes_total_NUM = network_verNum * graph_num
    print(f"Loaded config for {dataset}: Nodes={network_verNum}, Graphs={graph_num}")
else:
    raise ValueError(f"Unknown dataset: {dataset}. Available: {list(dataFeature.keys())}")


model='GAT'
lr_GCN_CU=float(0.003)
lr_GCN_Fea=float(-0.01)
lr_GRU=float(0.005)
lr_GAT=float(0.001)
lr_correction=float(0.02)
lr_decay_steps='25,35'
wd=float(1e-4)
dropout=float(0.2)
filters='16'
output_GCN=1
output_GRU=2


nhead=4
filter_scale=1
n_hidden=0
n_hidden_edge=16
degree=False
epochs=20
batch_size=8
bn=False

threads=0
log_interval=10

seed=111
shuffle_nodes=False
torch_geom=False
adj_sq=False
behavior_identity=True
visualize=False
use_cont_node_attr=True
alpha=0.2
using_ATT=False

ndim = 3
source_num = 404
data_Max_Min_processing = True
# int(math.sqrt(args.network_verNum))
bi_GRU=True
GAT=True