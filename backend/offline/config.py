import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR.parent


class Config:
    DATASET_DIR = BACKEND_DIR / "data" / "funrec-movielens-1m"
    SAVED_MODELS_DIR = BASE_DIR / "saved_model"

    # Feature engineering
    MAX_SEQ_LEN = 10
    EMB_DIM = 16
    NEG_SAMPLE_SIZE = 20

    # HSTU recall
    HSTU_NEG_SAMPLE_SIZE = 128
    HSTU_EMB_DIM = 64
    HSTU_NUM_HEADS = 4
    HSTU_NUM_LAYERS = 2
    HSTU_DROPOUT = 0.1
    HSTU_TEMPERATURE = 0.05

    # SASRec recall
    SASREC_NEG_SAMPLE_SIZE = 128
    SASREC_EMB_DIM = 64
    SASREC_NUM_HEADS = 4
    SASREC_NUM_LAYERS = 2
    SASREC_DROPOUT = 0.2
    SASREC_TEMPERATURE = 0.05

    # Training
    BATCH_SIZE = 128
    EPOCHS = 3
    LEARNING_RATE = 0.001

    DEPLOY_DIR = BACKEND_DIR / "deployed"
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    USER_PROFILE_PREFIX = "user:{}:profile"
    USER_HISTORY_PREFIX = "user:{}:history"

    data_path = BASE_DIR / "data"

    # Shared vocab artifacts. All recall and ranking models should use these
    # vocabularies for the same feature names.
    SHARED_VOCAB_DICT_PATH = data_path / "shared_vocab_dict.pkl"
    SHARED_FEATURE_DICT_PATH = data_path / "shared_feature_dict.pkl"

    # YouTubeDNN recall artifacts
    TRAIN_DATA_PATH = data_path / "recall_train_eval_sample_final.pkl"
    FEATURE_DICT_PATH = data_path / "recall_feature_dict.pkl"
    VOCAB_DICT_PATH = data_path / "recall_vocab_dict.pkl"
    ITEM_EMB_PATH = data_path / "item_embeddings.npy"
    MOVIE_IDS_PATH = data_path / "movie_ids.npy"

    # HSTU recall artifacts
    HSTU_MODEL_PATH = SAVED_MODELS_DIR / "hstu_recall_model.pth"
    HSTU_VOCAB_DICT_PATH = data_path / "hstu_vocab_dict.pkl"
    HSTU_ITEM_EMB_PATH = data_path / "hstu_item_embeddings.npy"
    HSTU_MOVIE_IDS_PATH = data_path / "hstu_movie_ids.npy"

    # SASRec recall artifacts
    SASREC_MODEL_PATH = SAVED_MODELS_DIR / "sasrec_recall_model.pth"
    SASREC_VOCAB_DICT_PATH = data_path / "sasrec_vocab_dict.pkl"
    SASREC_ITEM_EMB_PATH = data_path / "sasrec_item_embeddings.npy"
    SASREC_MOVIE_IDS_PATH = data_path / "sasrec_movie_ids.npy"

    # Multimodal item embeddings
    MOVIE_MULTIMODAL_EMB_PATH = data_path / "movie_multimodal_embeddings.npy"
    MOVIE_MULTIMODAL_IDS_PATH = data_path / "movie_multimodal_movie_ids.npy"
    MOVIE_MULTIMODAL_META_PATH = data_path / "movie_multimodal_embeddings_meta.json"

    # DeepFM ranking artifacts
    RANKING_TRAIN_DATA_PATH = data_path / "ranking_train_eval_sample.pkl"
    RANKING_FEATURE_DICT_PATH = data_path / "ranking_feature_dict.pkl"
    RANKING_VOCAB_DICT_PATH = data_path / "ranking_vocab_dict.pkl"
    RANKING_MODEL_PATH = SAVED_MODELS_DIR / "ranking_model.pth"


config = Config()
