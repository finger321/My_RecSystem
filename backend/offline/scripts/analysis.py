import pickle

# 文件名
file_path = '/home/zbhuang/Rec/My_RecSystem/backend/data/funrec-movielens-1m/ratings.pkl'

try:
    # 以二进制读取模式 ('rb') 打开文件
    with open(file_path, 'rb') as f:
        # 加载数据
        users_data = pickle.load(f)
        
    print(type(users_data))  # 打印数据的键，查看内容结构
except FileNotFoundError:
    print(f"错误：找不到文件 {file_path}，请检查路径。")
except Exception as e:
    print(f"读取文件时发生错误: {e}")