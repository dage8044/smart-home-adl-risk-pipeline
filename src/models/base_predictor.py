import torch
from torch import nn

from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.heads import NextDayPredictionHead


class BaseADLPredictor(nn.Module):
    """AttentionRNNEncoder + NextDayPredictionHead."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = AttentionRNNEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.prediction_head = NextDayPredictionHead(
            input_dim=self.encoder.output_dim,
            output_dim=input_dim,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context_vector, attention_weights = self.encoder(x)
        prediction = self.prediction_head(context_vector)
        return prediction, attention_weights

