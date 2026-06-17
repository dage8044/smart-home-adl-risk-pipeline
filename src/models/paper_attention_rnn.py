import torch
from torch import nn


class PaperAttentionRNNEncoder(nn.Module):
    """Two LSTM layers with temporal attention between them."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 61,
        dropout: float = 0.04,
    ) -> None:
        super().__init__()
        self.first_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.second_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_dim
        _initialize_lstm_like_keras(self.first_lstm)
        _initialize_lstm_like_keras(self.second_lstm)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first_sequence, _ = self.first_lstm(x)
        first_sequence = self.dropout(first_sequence)
        attention_scores = torch.bmm(
            first_sequence,
            first_sequence.transpose(1, 2),
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attended_sequence = torch.bmm(attention_weights, first_sequence)
        second_sequence, _ = self.second_lstm(attended_sequence)
        context_vector = self.dropout(second_sequence[:, -1, :])
        return context_vector, attention_weights


class PaperFeedForwardHead(nn.Module):
    """Reported three-layer, 13-neuron feed-forward prediction head."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 13,
        num_layers: int = 3,
        dropout: float = 0.04,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        layers: list[nn.Module] = []
        layer_input_dim = input_dim
        for _ in range(num_layers - 1):
            layers.extend(
                [
                    nn.Linear(layer_input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            layer_input_dim = hidden_dim
        layers.extend([nn.Linear(layer_input_dim, output_dim), nn.ReLU()])
        self.network = nn.Sequential(*layers)
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, context_vector: torch.Tensor) -> torch.Tensor:
        return self.network(context_vector)


class PaperAttentionRNN(nn.Module):
    """AttentionRNN architecture reported in the paper supplementary material."""

    def __init__(
        self,
        input_dim: int,
        lstm_hidden_dim: int = 61,
        ff_hidden_dim: int = 13,
        ff_layers: int = 3,
        dropout: float = 0.04,
    ) -> None:
        super().__init__()
        self.encoder = PaperAttentionRNNEncoder(
            input_dim=input_dim,
            hidden_dim=lstm_hidden_dim,
            dropout=dropout,
        )
        self.prediction_head = PaperFeedForwardHead(
            input_dim=self.encoder.output_dim,
            output_dim=input_dim,
            hidden_dim=ff_hidden_dim,
            num_layers=ff_layers,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context_vector, attention_weights = self.encoder(x)
        prediction = self.prediction_head(context_vector)
        return prediction, attention_weights


def _initialize_lstm_like_keras(layer: nn.LSTM) -> None:
    for name, parameter in layer.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(parameter)
        elif "weight_hh" in name:
            for gate_matrix in parameter.chunk(4, dim=0):
                nn.init.orthogonal_(gate_matrix)
        elif "bias" in name:
            nn.init.zeros_(parameter)
            if "bias_ih" in name:
                hidden_dim = parameter.shape[0] // 4
                parameter.data[hidden_dim : 2 * hidden_dim].fill_(1.0)
