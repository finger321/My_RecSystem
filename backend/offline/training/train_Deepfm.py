"""
Lightweight PyTorch training entry for YouTubeDNN.

This script keeps the training flow intentionally simple so we can focus on
understanding the model and data flow before introducing a heavier framework.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from ..uitls.retrieval import generate_seq_feature_match, gen_model_input, df_to_dict
from ..basic.features import SequenceFeature, SparseFeature, DenseFeature
import numpy as np 
from ..uitls.data import MatchDataGenerator, RankingDataset
from ..basic.loss_func import RegularizationLoss
import tqdm
from offline.config import config
from ..models.Deepfm import DeepFM
import pandas as pd
import os





def train_deepfm() -> None:

    # 加载模型和dataloader

    ranking_data_path = config.RANKING_TRAIN_DATA_PATH
    ranking_feature_dict_path = config.RANKING_FEATURE_DICT_PATH
    rank_vocab_dict_path = config.RANKING_VOCAB_DICT_PATH
    
    ranking_train_eval_samples = pickle.load(open(ranking_data_path, "rb"))
    ranking_feature_dict = pickle.load(open(ranking_feature_dict_path, "rb"))

    ranking_vocab_dict = pickle.load(open(rank_vocab_dict_path, "rb"))


    train_dataset = RankingDataset(pkl_path = ranking_data_path, split= "train")

    test_dataset = RankingDataset(pkl_path = ranking_data_path, split= "test")
    user_cols = ['user_id', 'gender', 'age', 'occupation', 'zip_code']
    item_cols = ['movie_id', 'genres']
    user_features = [SparseFeature(name, vocab_size=ranking_feature_dict[name], embed_dim=16) for name in user_cols]
    item_features = [SparseFeature(name, vocab_size=ranking_feature_dict[name], embed_dim=16) for name in item_cols]
    
    deepfm_features = user_features + item_features


    model = DeepFM(deep_features=deepfm_features, fm_features=deepfm_features, mlp_params={"hidden_dims": [256, 128, 64], "dropout_rate": 0.2})
    # 训练参数
    lr = 1e-4
    batch_size = 2048
    epochs = 10
    device = "cuda:5"
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    #损失函数
    criterion = torch.nn.BCEWithLogitsLoss()
    regularization_params = {"embedding_l1": 0.0, "embedding_l2": 0.0, "dense_l1": 0.0, "dense_l2": 0.0}
    reg_loss_fn = RegularizationLoss(**regularization_params)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model = model.to(device)
    #训练循环
    for epoch_i in range(epochs):
        print('epoch:', epoch_i)
        model.train()
        total_loss = 0
        epoch_loss = 0
        batch_count = 0
        tk0 = tqdm.tqdm(train_dataloader, desc="train", smoothing=0, mininterval=1.0)
        
        for i, (x_dict, y) in enumerate(tk0):
            x_dict = {k: v.to(device) for k, v in x_dict.items()}  # tensor to GPU
            y = y.to(device)
            y_pred = model(x_dict)
            loss = criterion(y_pred, y)
            
            reg_loss = reg_loss_fn(model)
            loss = loss + reg_loss

            model.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            epoch_loss += loss.item()
            batch_count += 1
        train_loss = total_loss / batch_count
        #log
        print("train loss:", train_loss)
        # model.eval()
        # tk1 = tqdm.tqdm(test_dl, desc="test", smoothing=0, mininterval=1.0)
    #保存模型

    
    torch.save(model.state_dict(), os.path.join("/home/zbhuang/Rec/My_RecSystem/deployed_models", "ranking_model.pth"))  # save best auc model



if __name__ == "__main__":
    train_deepfm()
