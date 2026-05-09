import torch
import torch.nn as nn
from ..basic.layers import MLP, FM, EmbeddingLayer, LR
class DeepFM(nn.Module):
    def __init__(self, deep_features, fm_features, mlp_params, ):
        super().__init__()
        self.deep_features = deep_features
        self.fm_features = fm_features
        self.deep_dims = sum([deep_feature.embed_dim for deep_feature in deep_features])
        self.fm_dims = sum([fm_feature.embed_dim for fm_feature in fm_features])
        self.dnn = MLP(input_dim=self.deep_dims, hidden_dims=mlp_params["hidden_dims"], dropout_rate = mlp_params["dropout_rate"])
        self.embedding = EmbeddingLayer(features=self.deep_features + self.fm_features) 
        self.fm = FM(reduce_sum = True)
        self.linear = LR(self.fm_dims)
    def forward(self, x):
        input_deep = self.embedding(x, self.deep_features, squeeze_dim = True)
        input_fm = self.embedding(x, self.fm_features, squeeze_dim = False)
        linear_out = self.linear(input_fm.flatten(start_dim=1))
        fm_out = self.fm(input_fm).unsqueeze(1)

        dnn_out = self.dnn(input_deep)

        output = linear_out + fm_out + dnn_out


        return torch.sigmoid(output.squeeze(1))