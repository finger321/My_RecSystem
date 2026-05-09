import torch
import torch.nn.functional as F

from ..basic.layers import MLP, EmbeddingLayer

class YouTubeDNN(torch.nn.Module):

    def __init__(
        self, user_features, item_features, neg_item_features, temperature) -> None:
        super().__init__()
        self.user_features = user_features
        self.item_features = item_features
        self.neg_item_features = neg_item_features
        self.user_dims = sum([feature.embed_dim for feature in user_features])
        self.embedding = EmbeddingLayer(user_features + item_features)
        self.user_mlp = MLP(input_dim=self.user_dims, hidden_dims=[64, 32,16], output_dim=16)
        self.temperature = temperature
    def forward(self, x):
        user_embedding = self.user_tower(x)
        item_embedding = self.item_tower(x)
        y = torch.matmul(user_embedding, item_embedding.transpose(1, 2)).squeeze(1)
        y = y / self.temperature

        return  y #[B, 1 + n]
    def user_tower(self, x):
        # 1.获取embedding and flatten
        # 2.进入mlp
        # 3.二范数归一化
        user_embedding = self.embedding(x,self.user_features,squeeze_dim=True)
        user_embedding = self.user_mlp(user_embedding).unsqueeze(dim=1)
        user_embedding = F.normalize(user_embedding, p=2, dim=2)

        return user_embedding
    
    def item_tower(self, x):
        item_embedding = self.embedding(x,self.item_features, squeeze_dim=False)
        item_embedding = F.normalize(item_embedding, p=2, dim=2)

        neg_embeddings = self.embedding(x, self.neg_item_features, squeeze_dim=False).squeeze(1)
        neg_embeddings = F.normalize(neg_embeddings, p=2, dim=2)
        return torch.cat([item_embedding, neg_embeddings], dim=1)
    
