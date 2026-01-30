import torch
import copy
import args
import numpy as np

class GraphData(torch.utils.data.Dataset):
    def __init__(self,
                 datareader,
                 fold_id,
                 split):
        self.fold_id = fold_id
        self.split = split
        self.rnd_state = datareader.rnd_state
        self.set_fold(datareader.data, fold_id)

    def set_fold(self, data, fold_id):
        self.total = len(data['targets'])
        self.idx = data['splits'][fold_id][self.split]
        # use deepcopy to make sure we don't alter objects in folds
        self.snapshots = copy.deepcopy([data['snapshots'][i] for i in self.idx])
        self.labels = copy.deepcopy([data['targets'][i] for i in self.idx])
        # self.adj_list = copy.deepcopy([data['adj_list'][i] for i in self.idx])
        self.adj_list = copy.deepcopy([data['adj_list'][0]])
        
        self.features = []
        for t in range(args.pick_T_num):
            feature_name = 'features_T' + str(t)
            # Ensure we are fetching the correct feature set corresponding to the time step
            self.features.append(copy.deepcopy([data[feature_name][i] for i in self.idx]))

        print('%s: %d/%d' % (self.split.upper(), len(self.labels), len(data['targets'])))

    def __len__(self):
        return len(self.labels)


    def __getitem__(self, index):
        # Stack features to shape (T, N, F)
        features_list = [torch.from_numpy(self.features[t][index]).float() for t in range(args.pick_T_num)]
        features_stacked = torch.stack(features_list)
        
        # Ensure labels is numpy array (may be list from read_source_index)
        labels = self.labels[index]
        if isinstance(labels, list):
            labels = np.array(labels)
        
        return [
                torch.from_numpy(self.adj_list[0]).float(),
                torch.from_numpy(labels),
                torch.from_numpy(self.snapshots[index]),
                features_stacked
        ]