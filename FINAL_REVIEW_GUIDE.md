# My_RecSystem 终极复习文档

## 1. 项目一句话介绍

这是一个面向电影场景的推荐系统工程项目，前端基于 Vue 3，后端基于 FastAPI，数据层使用 PostgreSQL、Redis 和 Elasticsearch，推荐链路采用冷启动检测、多路召回、DeepFM 精排和多样性重排，并将离线训练和在线推理打通。

---

## 2. 项目定位

这个项目不只是模型复现，而是一个完整的推荐系统闭环项目，覆盖了：

- 用户注册、登录、评分
- 电影搜索
- 个性化推荐
- 冷启动推荐
- 离线训练
- 在线推理
- 模型部署
- 前后端联调

面试里最好把它讲成：

> 一个电影推荐系统工程项目，重点不只是模型本身，而是离线训练、在线召回、排序、重排、搜索和前端展示的完整闭环。

---

## 3. 整体架构

### 3.1 前端

- Vue 3
- Vue Router
- Pinia
- Axios

主要页面：

- `Home.vue`：首页
- `MovieDetail.vue`：电影详情页
- `Auth.vue`：登录注册
- `Profile.vue`：个人资料
- `AddMovie.vue`：管理员添加电影

### 3.2 后端

- FastAPI
- 按模块提供认证、电影、评分、推荐、搜索等 API

### 3.3 数据层

- PostgreSQL：主业务数据库，存用户、电影、评分
- Redis：在线用户画像和用户历史
- Elasticsearch：电影搜索和冷启动/偏好检索支持

### 3.4 推荐系统层

- 冷启动检测
- 召回
- 排序
- 重排

### 3.5 离线训练层

- 数据预处理
- Recall 模型训练
- Ranking 模型训练
- 模型产物部署到在线服务

---

## 4. 推荐系统主链路

推荐主链路是：

```text
前端请求 /api/recommendations/recommend
→ 后端补齐用户特征
→ 冷启动检测
→ 召回
→ 排序
→ 重排
→ 返回前端 For You
```

已经跑通的标志：

- 推荐接口返回 200
- YouTubeDNN recall returned items
- DeepFM 精排成功
- rerank 成功
- 前端首页 For You 能看到推荐卡片

---

## 5. 为什么推荐系统分召回、排序、重排

### 5.1 召回

从全量电影中快速筛出一批候选，强调效率和覆盖率。

### 5.2 排序

对召回出来的候选做精细打分，强调准确性。

### 5.3 重排

对排序结果做最终展示优化，强调多样性和用户体验。

一句话：

> 召回解决“找谁”，排序解决“谁更靠前”，重排解决“怎么排得更适合给用户看”。

---

## 6. 召回模块

当前项目中你重点要会讲的是：

- `UserPreferenceRecallStrategy`
- `YouTubeDNNRecallStrategy`
- 可选的 HSTU recall

### 6.1 UserPreferenceRecallStrategy

基于用户偏好类型或高频类型，从 Elasticsearch 中召回候选电影。

适合：

- 用户已有偏好
- 新用户刚有少量行为

### 6.2 YouTubeDNNRecallStrategy

YouTubeDNN 是双塔召回模型：

- 用户塔：根据用户画像和历史交互生成用户向量
- 物品塔：为电影生成 item embedding
- 在线通过向量相似度找候选电影

职责：

> 快速从候选池中找出和用户兴趣最接近的电影。

### 6.3 HSTURecallStrategy

HSTU 更强调序列行为建模，用历史交互序列表示用户兴趣变化。

你可以讲：

> HSTU 更偏近期兴趣和序列上下文，YouTubeDNN 更偏通用用户兴趣表示。

---

## 7. 排序模块

排序使用的是 DeepFM。

### 7.1 DeepFM 的角色

对召回得到的候选电影进行精细打分。

### 7.2 为什么用 DeepFM

因为它同时建模：

- FM：低阶特征交叉
- DNN：高阶非线性特征交互

适合做 user-item 精排。

一句话：

> YouTubeDNN 负责快速找候选，DeepFM 负责把候选排准。

---

## 8. 重排模块

重排发生在排序之后，返回前端之前。

你的项目中主要有两个策略：

- `genre_dispersion`
- `decade_dispersion`

### 8.1 重排的目标

不是重新打分，而是避免结果过于单一。

例如：

- 不要连续太多同类型电影
- 不要连续太多同年代电影

### 8.2 核心实现思路

通用类是：

- `ConsecutiveDispersionStrategy`

核心逻辑：

1. 顺序遍历排序后的 items
2. 检查当前 item 是否会造成“相同特征连续出现太多次”
3. 如果会，则先延后
4. 后续尝试补回
5. 最后把仍无法插回的放到末尾

这是一种“延后 + 补位”的多样性重排方式。

一句话：

> 重排不是重算分，而是在排序结果上控制相似内容不要连续出现太多。

---

## 9. 冷启动模块

### 9.1 为什么要冷启动

新用户没有足够历史行为，不能稳定走正常个性化推荐。

### 9.2 冷启动判定

通过 `ColdStartDetector` 根据历史交互数判断，阈值是 5。

也就是：

- 历史交互数 < 5：冷启动
- 历史交互数 >= 5：正常推荐路径

### 9.3 冷启动策略

- `PreferredGenreStrategy`
- `PopularRecentStrategy`
- `UCBGenreStrategy`

#### PreferredGenreStrategy

根据注册时填写的偏好类型推荐。

#### PopularRecentStrategy

推荐热门、高评分、较新的电影。

#### UCBGenreStrategy

在探索和利用之间做平衡，避免推荐过于死板。

一句话：

> 冷启动阶段主要依赖用户弱特征、热门内容和探索策略，而不是完整行为历史。

---

## 10. 用户登录链路

```text
Auth.vue 输入邮箱密码
→ authStore.login()
→ api.js 请求 /api/auth/login
→ auth.py 校验邮箱和密码
→ 返回 JWT token
→ 前端保存 token 到 localStorage
→ 后续推荐、评分等接口带 token 访问
```

注意：

- 登录是按邮箱登录
- JWT 中写入的是 `user_id`
- 后续 Redis、评分、推荐都基于这个 `user_id`

---

## 11. 点击电影卡片链路

```text
MovieCard.vue
→ <router-link :to="`/movie/${movie.movie_id}`">
→ router/index.js 匹配 /movie/:id
→ MovieDetail.vue
→ api.js 请求电影详情接口
→ 后端 movies.py 查 PostgreSQL
→ 返回电影详情
```

这条链路本质上是：

> 电影详情查询链路，不是推荐链路。

---

## 12. 用户打分链路

```text
MovieDetail.vue
→ StarRating.vue
→ api.js 中 ratingApi
→ POST /api/ratings
→ ratings.py
→ 写入 PostgreSQL ratings 表
→ 更新电影统计
→ 更新 Elasticsearch
→ 更新 Redis 用户历史和偏好
→ 更新 UCB genre 统计
```

### 12.1 PostgreSQL 更新

评分写入：

- `user_id`
- `movie_id`
- `rating`
- `timestamp`

### 12.2 Redis 更新

会更新：

- `user:{user_id}:history`
- `user:{user_id}:profile`

其中：

- `history`：追加交互的电影 id
- `frequent_genres`：根据最近评分电影统计高频类型

### 12.3 UCB 统计更新

评分后还会更新 UCB genre 的 Redis 统计数据，用于冷启动探索。

一句话：

> 打分不仅写数据库，还会直接更新 Redis 用户画像，从而影响后续推荐。

---

## 13. Redis 中存什么

你的项目里 Redis 主要存在线用户特征：

### 13.1 用户历史

```text
user:{user_id}:history
```

存的是用户最近交互过的电影 `movie_id` 列表。

### 13.2 用户画像

```text
user:{user_id}:profile
```

里面可能有：

- `frequent_genres`

### 13.3 UCB genre 统计

供 `UCBGenreStrategy` 使用的统计信息。

一句话：

> Redis 是在线推荐的用户特征缓存层，不是主数据源。

---

## 14. Elasticsearch 在项目里的作用

Elasticsearch 不是主数据库，而是搜索索引库。

主要作用：

- 支持电影标题、类型、简介搜索
- 支持模糊匹配
- 支持相关性排序
- 为部分冷启动/偏好召回提供候选

一句话：

> PostgreSQL 存权威业务数据，Elasticsearch 提供高性能搜索和检索能力。

---

## 15. 训练用户和登录用户的关系

这是一个非常关键的点。

### 15.1 训练用户

来自 `users.pkl` 和 `ratings.pkl`，主要作用是：

- 还原历史评分数据
- 训练召回和排序模型

### 15.2 在线登录用户

来自：

- `signup()`
- `create_test_user()`
- 或你后面给导入用户补的邮箱和密码

主要作用是：

- 登录系统
- 打分
- 测试推荐链路

### 15.3 你后面做的事情

你给导入用户补了：

- `username = user_{user_id}`
- `email = user{user_id}@funrec.com`
- 默认密码 `123456`

这样做之后，只要 `user_id` 不变，这些用户就仍然和 Redis 中的：

- `user:{user_id}:history`
- `user:{user_id}:profile`

正确对应。

一句话：

> Redis 认的是 `user_id`，不是用户名和邮箱。

---

## 16. 离线训练和在线推理的关系

### 16.1 离线训练

离线阶段负责：

- 准备训练数据
- 训练 recall 模型
- 训练 ranking 模型
- 导出模型产物和 vocab

### 16.2 在线推理

在线阶段负责：

- 加载离线模型产物
- 编码用户和物品特征
- 进行召回、排序、重排

### 16.3 最关键的问题

离线和在线之间最重要的是：

> 特征语义和 id 映射必须一致。

你排查过的关键问题就是：

- recall 和 ranking 的 `movie_id` 对齐
- 模型路径不一致
- 在线 wrapper 调用签名不一致

---

## 17. 你已经解决过的典型问题

面试里非常适合拿来讲的几个真实问题：

### 17.1 `pipeline.is_ready` 缺失

推荐接口会访问 `pipeline.is_ready`，但类里最初没定义，导致推荐接口直接报错。

### 17.2 `FallbackRankingStrategy` 抽象类实现不完整

缺少 `__init__` 和 `is_ready`，导致 RankingService 初始化失败。

### 17.3 YouTubeDNN `user_tower()` 参数不匹配

在线 wrapper 多传了一个参数，离线模型只接受一个 `x`，导致报：

```text
YouTubeDNN.user_tower() takes 2 positional arguments but 3 were given
```

### 17.4 模型部署路径不一致

在线代码最初去旧路径找模型，和实际部署路径不一致。

### 17.5 recall / ranking 的 `movie_id` 语义问题

最终确认关键不是 embedding 数量一致，而是模型之间传递的是原始 `movie_id`，并且 raw id 语义一致。

一句话：

> 推荐系统里很多问题不是模型本身，而是离线、在线、特征和部署之间的对齐问题。

---

## 18. 这个项目里最容易被问的面试点

### 18.1 为什么要分召回、排序、重排

因为规模和目标不同：

- 召回看效率和覆盖
- 排序看准确性
- 重排看展示体验

### 18.2 YouTubeDNN 和 DeepFM 分别做什么

- YouTubeDNN：召回
- DeepFM：精排

### 18.3 冷启动怎么做

基于历史交互阈值判断，触发：

- 偏好类型推荐
- 热门推荐
- UCB 类型探索

### 18.4 Redis 为什么要存在

为了在线快速拿到用户历史和偏好，不需要每次都从数据库重新算。

### 18.5 Elasticsearch 为什么不能被 PostgreSQL 替代

因为搜索、模糊匹配和相关性排序更适合 Elasticsearch。

---

## 19. 你可以直接背的 1 分钟项目介绍

这是一个电影推荐系统工程项目，目标是把搜索、评分、个性化推荐和离线训练串成完整闭环。前端基于 Vue 3，后端用 FastAPI，PostgreSQL 存主数据，Redis 做在线用户特征缓存，Elasticsearch 做电影搜索。推荐链路包括冷启动检测、多路召回、DeepFM 精排和多样性重排，离线侧负责特征处理和模型训练，在线侧负责模型加载和实时推荐返回。我主要做了推荐链路打通、模型在线部署和一些关键工程问题排查，比如 recall 和 ranking 的 item id 对齐、模型资源加载和接口联调。

---

## 20. 你可以直接背的“项目最大难点”

我在这个项目里遇到的最大问题是离线训练产物和在线推荐链路的对齐问题，包括模型路径、资源加载，以及 recall 和 ranking 的 `movie_id` 语义一致性。这个问题让我意识到，推荐系统里很多线上问题不是模型精度不够，而是离线特征、在线编码、模型部署和服务加载之间只要有一个环节没对齐，最终就会表现成推荐为空或者接口报错。我的处理方式是沿前端请求、后端接口、召回、排序和模型加载链路逐层定位，并补齐接口、修正路径和统一 id 语义。

---

## 21. 你可以直接背的“项目当前状态”

当前项目已经成功跑通了主推荐链路，首页 `For You` 能正常展示推荐卡片。已经验证通过的能力包括：

- 登录注册
- 首页电影展示
- 电影详情页
- 评分写入 PostgreSQL
- Redis 用户画像更新
- Elasticsearch 搜索
- 冷启动推荐
- 多路召回
- DeepFM 精排
- 多样性重排
- 前后端完整联调

---

## 22. 最后只记住这 8 句话

1. 这是一个推荐系统工程闭环项目，不只是模型复现。  
2. PostgreSQL 存主数据，Redis 存在线用户特征，Elasticsearch 做搜索。  
3. 推荐链路是：冷启动检测 -> 召回 -> 排序 -> 重排。  
4. YouTubeDNN 做召回，DeepFM 做精排。  
5. 冷启动在历史不足时触发，依赖偏好、热门和 UCB 探索策略。  
6. 打分后不仅写 PostgreSQL，还会更新 Redis 用户历史和偏好。  
7. 重排不是重新打分，而是避免相似内容连续出现太多。  
8. 项目最大的工程难点是离线训练和在线推理的特征、id 和模型产物对齐。  

