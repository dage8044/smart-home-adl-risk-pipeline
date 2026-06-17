import torch
from torch import nn

from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.heads import PersonalizedPredictionHead


class PersonalizedADLPredictor(nn.Module):
    """Frozen AttentionRNNEncoder + user-specific prediction head."""

    def __init__(
        self,
        encoder: AttentionRNNEncoder,
        output_dim: int,
        head_hidden_dim: int = 64,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.personalized_head = PersonalizedPredictionHead(
            input_dim=encoder.output_dim,
            output_dim=output_dim,
            hidden_dim=head_hidden_dim,
        )
        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context_vector, attention_weights = self.encoder(x)
        prediction = self.personalized_head(context_vector)
        return prediction, attention_weights

