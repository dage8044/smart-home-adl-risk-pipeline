import torch
from torch import nn

from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.heads import EmergencyRiskHead


class EmergencyRiskModel(nn.Module):
    """Frozen AttentionRNNEncoder + EmergencyRiskHead."""

    def __init__(
        self,
        encoder: AttentionRNNEncoder,
        head_hidden_dim: int = 64,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.emergency_head = EmergencyRiskHead(
            input_dim=encoder.output_dim,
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
        risk_score = self.emergency_head(context_vector)
        return risk_score, attention_weights

