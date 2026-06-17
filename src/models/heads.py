import torch
from torch import nn


class NextDayPredictionHead(nn.Module):
    """Predict next-day ADL feature vector from temporal representation."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, output_dim)
        self.activation = nn.ReLU()

    def forward(self, context_vector: torch.Tensor) -> torch.Tensor:
        return self.activation(self.projection(context_vector))


class EmergencyRiskHead(nn.Module):
    """Binary emergency risk prediction head."""

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, context_vector: torch.Tensor) -> torch.Tensor:
        return self.network(context_vector)


class PersonalizedPredictionHead(nn.Module):
    """User-specific prediction head for personalized next-day ADL prediction."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, context_vector: torch.Tensor) -> torch.Tensor:
        return self.network(context_vector)
