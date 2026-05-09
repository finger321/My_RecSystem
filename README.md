# My_RecSystem

一个用于学习实现推荐系统全栈项目的空白脚手架。

## 目标

- 你自己实现一个类似 `web_project` 的项目
- 我只保留项目结构、TODO 和提示
- 不提供关键业务代码

## 建议学习顺序

1. 先跑通基础设施：PostgreSQL / Redis / Elasticsearch
2. 实现后端基础能力：配置、数据库、模型、鉴权、健康检查
3. 实现电影列表、详情、搜索、评分接口
4. 实现离线 pipeline
5. 实现在线推荐 pipeline
6. 最后实现前端页面与接口联调

## 推荐你先完成的模块

- `backend/app/config.py`
- `backend/app/database.py`
- `backend/app/models.py`
- `backend/app/api/v1/endpoints/auth.py`
- `backend/app/api/v1/endpoints/movies.py`
- `backend/offline/pipeline.py`
- `backend/online/pipeline.py`
- `frontend/src/services/api.js`
- `frontend/src/views/Home.vue`

