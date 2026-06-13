import torch
import torch.nn as nn

from src.models.graph_encoder import GraphEncoder


class GraphConditionedTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        max_len=512
    ):
        super().__init__()

        self.graph_encoder = GraphEncoder(
            hidden_dim=d_model
        )

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position_embedding = nn.Embedding(
            max_len,
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_layer = nn.Linear(
            d_model,
            vocab_size
        )

    def forward(
        self,
        token_ids,
        x,
        edge_index,
        batch
    ):

        B, T = token_ids.shape

        graph_embedding = self.graph_encoder(
            x,
            edge_index,
            batch
        )

        positions = torch.arange(
            T,
            device=token_ids.device
        ).unsqueeze(0)

        token_emb = self.token_embedding(
            token_ids
        )

        pos_emb = self.position_embedding(
            positions
        )

        hidden = token_emb + pos_emb

        graph_emb = graph_embedding.unsqueeze(1)
        graph_emb = graph_emb.expand(
            -1,
            T,
            -1
        )

        hidden = hidden + graph_emb

        causal_mask = torch.triu(
            torch.ones(
                T,
                T,
                device=token_ids.device
            ),
            diagonal=1
        )

        causal_mask = causal_mask.bool()

        hidden = self.transformer(
            hidden,
            mask=causal_mask
        )

        logits = self.output_layer(
            hidden
        )

        return logits