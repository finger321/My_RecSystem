"""Redis ingest placeholder."""
import redis
from offline.config import config
from offline.feature.preprocess_retrieval import load_raw_data
from tqdm import tqdm# TODO:
# - 将用户画像、历史行为、偏好类型写入 Redis
# - 设计清晰的 key 规范
#   - user:{id}:profile
#   - user:{id}:history

def ingest_to_redis(flush: bool = False):
    """
    Args:
        flush: 是否在导入前清空 Redis 数据库
    """
    print("开始将数据导入 Redis...")
    
    try:
        r = redis.Redis.from_url(config.REDIS_URL, decode_responses=True)
        r.ping()
    except Exception as e:
        print(f"连接 Redis 失败: {e}")
        return
    
    if flush:
        print("清空 Redis 数据库...")
        r.flushdb()

    df_movies, df_ratings, df_users = load_raw_data()

    print("导入用户画像...")
    pipeline = r.pipeline()
    
    for _, row in tqdm(df_users.iterrows(), total=len(df_users)):
        user_id = row['user_id']
        key = config.USER_PROFILE_PREFIX.format(user_id)

        profile_data = {
            "gender": row["gender"],
            "age": row["age"],
            "occupation": row["occupation"],
            "zip_code": row["zip_code"]
        }

        pipeline.hset(key, mapping=profile_data)

        if _ % 1000 == 0:
            pipeline.execute()
    pipeline.execute()

    print("导入用户历史和偏好...")

    df_ratings.sort_values("timestamp", inplace = True)

    # 确保类型是列表
    if isinstance(df_movies.iloc[0]['genres'], str):
        df_movies['genres'] = df_movies['genres'].str.split('|')

    
    grouped = df_ratings.groupby("user_id")

    for user_id, group in tqdm(grouped, total=len(grouped)):
        # 1. 历史（movie_id 列表）
        history_key = config.USER_HISTORY_PREFIX.format(user_id)
        movie_ids = group['movie_id'].tolist()
        # Redis 列表：全部推入（先删除旧的以清理）
        
        pipeline.delete(history_key)
        if movie_ids:
            # RPUSH 添加到尾部。历史通常以"最近的在最后"方式访问
            # pipeline.rpush(history_key, *movie_ids)
            # 如果太大则分块
            # 大多数用户 < 1000 条评分
            
            # 使用 1000 条一块
            for i in range(0, len(movie_ids), 1000):
                chunk = movie_ids[i:i+1000]
                pipeline.rpush(history_key, *chunk)
        # 获取该用户的电影
        user_movies = df_movies[df_movies["movie_id"].isin(movie_ids)]
        all_genres = []
        for genres in user_movies["genres"]:
            all_genres.extend(genres)
            
        if all_genres:
            from collections import Counter
            counts = Counter(all_genres)
            # 最常见的前 3 个类型
            top_3 = [g for g, c in counts.most_common(3)]
            
            # 存储为字符串还是集合？
            # 理想情况下存储在画像哈希或单独的键中
            # 为简化检索，我们添加到画像哈希中
            pipeline.hset(config.USER_PROFILE_PREFIX.format(user_id), "frequent_genres", ",".join(top_3))
            
        if _ % 100 == 0:
            pipeline.execute()
    pipeline.execute()
    print("导入完成.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--flush", action="store_true", help="Flush Redis before ingestion")
    args = parser.parse_args()
    
    ingest_to_redis(flush=args.flush)
