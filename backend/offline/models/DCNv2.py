from __future__ import annotations

import torch
import torch.nn as nn

from ..basic.features import SparseFeature
from ..basic.layers import CrossNetV2, EmbeddingLayer, MLP


class DCNv2(nn.Module):
    """DCNv2 ranking model for sparse CTR/preference features.

    This implementation uses the common parallel structure:
    one CrossNetV2 branch for explicit feature crosses and one DNN branch for
    nonlinear interactions. The final logit is produced from both branches.
    """

    def __init__(
        self,
        features: list[SparseFeature],
        cross_num_layers: int = 3,
        mlp_params: dict | None = None,
    ) -> None:
        super().__init__()
        if mlp_params is None:
            mlp_params = {"hidden_dims": [256, 128, 64], "dropout_rate": 0.2}

        self.features = features
        self.input_dim = sum(feature.embed_dim for feature in features)
        self.embedding = EmbeddingLayer(features=features)
        self.cross_net = CrossNetV2(input_dim=self.input_dim, num_layers=cross_num_layers)
        self.deep_net = MLP(
            input_dim=self.input_dim,
            hidden_dims=mlp_params["hidden_dims"],
            output_dim=mlp_params["hidden_dims"][-1],
            dropout_rate=mlp_params["dropout_rate"],
        )
        self.output_layer = nn.Linear(self.input_dim + mlp_params["hidden_dims"][-1], 1)

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        embedded = self.embedding(x, self.features, squeeze_dim=True)
        cross_out = self.cross_net(embedded)
        deep_out = self.deep_net(embedded)
        logits = self.output_layer(torch.cat([cross_out, deep_out], dim=1))
        return logits.squeeze(1)
