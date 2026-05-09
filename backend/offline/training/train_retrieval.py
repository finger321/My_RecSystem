"""Retrieval training placeholder."""
import tensorflow as tf
import pickle
import numpy as np
import sys
from pathlib import Path

from offline.config import config
# 将 src 添加到路径以导入 funrec
# 注意：当作为模块 'offline.training.train' 运行时，相对导入对 'offline' 有效，
# 但 'funrec' 在 'src/' 中。我们假设 PYTHONPATH 处理了 'src/'。
# 如果没有，我们在这里添加以防万一。
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent / "src"))

from funrec.config import Config as FunRecConfig
from funrec.features.processors import prepare_features
from funrec.training.trainer import train_model
from funrec.evaluation import evaluate_model
from funrec.utils import build_metrics_table

from offline.config import config

# TODO:
# - 选择一个召回模型
#   - 最简单可先做 item-based
#   - 再升级到 two-tower / YouTubeDNN
# - 训练后导出 item embedding / vocab / metadata
from offline.config import config

def run_retrieval_training():
    """训练 YoutubeDNN 召回模型"""
    print("开始训练召回模型...")
    # 加载数据
    if not config.TRAIN_DATA_PATH.exists():
        print("训练数据不存在. 请先运行预处理.")
        return
    train_eval_samples = pickle.load(open(config.TRAIN_DATA_PATH, "rb"))
    feature_dict = pickle.load(open(config.FEATURE_DICT_PATH, "rb"))
    
    train_data = train_eval_samples["train"]
    test_data = train_eval_samples["test"]

    # 定义模型配置（基于 feature_dict 动态生成）

    data_config = {
        "ml-1m_web_project": {
            "dataset_name": "ml-1m_web_project",
            "dict_path": config.FEATURE_DICT_PATH,
            "train_eval_sample_final": config.TRAIN_DATA_PATH
        }
    }

    model_config_dict = {
        "data": {
            "dataset_name": "ml-1m_web_project",
        },
        "features": {
            "dataset_name": "ml-1m_web_project",
            "emb_dim": config.EMB_DIM,
            "max_seq_len": config.MAX_SEQ_LEN,
            "task_names": ["movie_id"],
            "features": [
                # 用户特征
                {"name": "user_id", "group": ["user_dnn"], "vocab_size": feature_dict["user_id"]},
                {"name": "age", "group": ["user_dnn"], "vocab_size": feature_dict["age"]},
                {"name": "gender", "group": ["user_dnn"], "vocab_size": feature_dict["gender"]},
                {"name": "occupation", "group": ["user_dnn"], "vocab_size": feature_dict["occupation"]},
                {"name": "zip_code", "group": ["user_dnn"], "vocab_size": feature_dict["zip_code"]},
                
                # 物品特征 (目标)
                {"name": "movie_id", "group": ["target_item"], "vocab_size": feature_dict["movie_id"]},
                
                # 历史特征
                {
                    "name": "hist_movie_id", 
                    "emb_name": "movie_id", 
                    "group": ["raw_hist_seq"], 
                    "combiner": "mean",
                    "vocab_size": feature_dict["movie_id"]
                },
                {
                    "name": "hist_genres", 
                    "emb_name": "genres", 
                    "group": ["raw_hist_seq"], 
                    "combiner": "mean",
                    "vocab_size": feature_dict["genres"]
                },
            ]
        },
        "training": {
            "build_function": "funrec.models.youtubednn.build_youtubednn_model",
            "data_preprocessing": [{"type": "positive_sampling_labels"}],
            "model_params": {
                "emb_dim": config.EMB_DIM,
                "neg_sample": config.NEG_SAMPLE_SIZE,
                "dnn_units": [64, 32],
                "label_name": "movie_id"
            },
            "optimizer": "adam",
            "optimizer_params": {"learning_rate": config.LEARNING_RATE},
            "loss": "sampledsoftmaxloss",
            "batch_size": config.BATCH_SIZE,
            "epochs": config.EPOCHS,
            "verbose": 1
        },
        "evaluation": {
            "k_list": [5, 10],
            "model_config": {"user_id_col": "user_id", "item_id_col": "movie_id"}
        }
    }
    
if __name__ == "__main__":
    run_retrieval_training()
