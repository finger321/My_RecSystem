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
from ..uitls.data import MatchDataGenerator
from ..basic.loss_func import RegularizationLoss
import tqdm
from offline.config import config
from ..models.youtubeDnn import YouTubeDNN
import pandas as pd
import os
def get_movielens_data(data_path, load_cache=False):
    data = pd.read_csv(data_path)
    data["cate_id"] = data["genres"].apply(lambda x: x.split("|")[0])
    sparse_features = ['user_id', 'movie_id', 'gender', 'age', 'occupation', 'zip', "cate_id"]
    user_col, item_col = "user_id", "movie_id"

    feature_max_idx = {}
    for feature in sparse_features:
        lbe = LabelEncoder()
        data[feature] = lbe.fit_transform(data[feature]) + 1
        feature_max_idx[feature] = data[feature].max() + 1
        if feature == user_col:
            user_map = {encode_id + 1: raw_id for encode_id, raw_id in enumerate(lbe.classes_)}  # encode user id: raw user id
        if feature == item_col:
            item_map = {encode_id + 1: raw_id for encode_id, raw_id in enumerate(lbe.classes_)}  # encode item id: raw item id
    np.save("/home/zbhuang/Rec/My_RecSystem/backend/offline/data/ml-1m/saved/data_cache.npy", np.array((user_map, item_map), dtype=object))

    user_profile = data[["user_id", "gender", "age", "occupation", "zip"]].drop_duplicates('user_id')
    item_profile = data[["movie_id", "cate_id"]].drop_duplicates('movie_id')

    if load_cache:  # if you have run this script before and saved the preprocessed data
        x_train, y_train, x_test = np.load("./data/ml-1m/saved/data_cache.npy", allow_pickle=True)
    else:
        # Note: mode=2 means list-wise negative sample generate, saved in last
        # col "neg_items"
        df_train, df_test = generate_seq_feature_match(data, user_col, item_col, time_col="timestamp", item_attribute_cols=[], sample_method=1, mode=2, neg_ratio=3, min_item=0)
        x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=50)
        # label=0 means the first pred value is positive sample
        y_train = np.array([0] * df_train.shape[0])
        x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=50)
        np.save("/home/zbhuang/Rec/My_RecSystem/backend/offline/data/ml-1m/saved/data_cache.npy", np.array((x_train, y_train, x_test), dtype=object))

    user_cols = ['user_id', 'gender', 'age', 'occupation', 'zip']

    user_features = [SparseFeature(name, vocab_size=feature_max_idx[name], embed_dim=16) for name in user_cols]
    user_features += [SequenceFeature("hist_movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=16, pooling="mean", shared_with="movie_id")]

    item_features = [SparseFeature('movie_id', vocab_size=feature_max_idx['movie_id'], embed_dim=16)]
    neg_item_feature = [SequenceFeature('neg_items', vocab_size=feature_max_idx['movie_id'], embed_dim=16, pooling="concat", shared_with="movie_id")]

    all_item = df_to_dict(item_profile)#{ "movie_id": np.array([1, 2, 3]),"cate_id": np.array([3, 5, 2]),}
    test_user = x_test
    return user_features, item_features, neg_item_feature, x_train, y_train, all_item, test_user




def main() -> None:

    #读取预处理阶段得到几个pkl文件
    ranking_data_path = config.RANKING_TRAIN_DATA_PATH
    ranking_feature_dict_path = config.RANKING_FEATURE_DICT_PATH
    train_eval_samples = pickle.load(open(ranking_data_path, "rb"))
    feature_dict = pickle.load(open(ranking_feature_dict_path, "rb"))
    exit()
    # 加载模型和dataloader

    user_features, item_features, neg_item_feature, x_train, y_train, all_item, test_user = get_movielens_data("/home/zbhuang/Rec/My_RecSystem/backend/offline/data/ml-1m/ml-1m.csv")
    dg = MatchDataGenerator(x=x_train, y=y_train)

    model = YouTubeDNN(user_features, item_features, neg_item_feature, temperature=0.02)
    # 训练参数
    lr = 1e-4
    batch_size = 2048
    epochs = 10
    device = "cuda:6"
    train_dl, test_dl, item_dl = dg.generate_dataloader(test_user, all_item, batch_size=batch_size)
    #损失函数
    criterion = torch.nn.CrossEntropyLoss()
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
        tk0 = tqdm.tqdm(train_dl, desc="train", smoothing=0, mininterval=1.0)
        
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

    
    torch.save(model.state_dict(), os.path.join("/home/zbhuang/Rec/My_RecSystem/backend/offline/saved_model", "model.pth"))  # save best auc model



if __name__ == "__main__":
    main()
