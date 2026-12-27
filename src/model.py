import torch
from torch import nn


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = nn.BatchNorm1d(channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.activation(x + residual)


class SolarCNN1D(nn.Module):
    """Dilated temporal CNN with inverter identity embedding."""

    def __init__(self, input_channels: int = 8, num_inverters: int = 22, base_filters: int = 32,
                 dropout: float = 0.15) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_channels, base_filters, kernel_size=1)
        self.blocks = nn.ModuleList([
            ResidualConvBlock(base_filters, dilation=1, dropout=dropout),
            ResidualConvBlock(base_filters, dilation=2, dropout=dropout),
            ResidualConvBlock(base_filters, dilation=4, dropout=dropout),
        ])
        self.inverter_embedding = nn.Embedding(num_inverters, 8)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(base_filters + 8, base_filters),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(base_filters, 4),
        )

    def forward(self, x: torch.Tensor, inverter_ids: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        for block in self.blocks:
            x = block(x)
        x = self.pool(x).squeeze(-1)
        inv = self.inverter_embedding(inverter_ids)
        return self.head(torch.cat([x, inv], dim=1))


class SolarBiGRU(nn.Module):
    """BiGRU sequential comparison model."""

    def __init__(self, input_channels: int = 8, num_inverters: int = 22,
                 hidden_size: int = 48, dropout: float = 0.15) -> None:
        super().__init__()
        self.inverter_embedding = nn.Embedding(num_inverters, 8)
        self.gru = nn.GRU(input_channels, hidden_size, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2 + 8, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 4),
        )

    def forward(self, x: torch.Tensor, inverter_ids: torch.Tensor) -> torch.Tensor:
        sequence = x.transpose(1, 2)
        _, hidden = self.gru(sequence)
        features = torch.cat([hidden[-2], hidden[-1]], dim=1)
        inv = self.inverter_embedding(inverter_ids)
        return self.head(torch.cat([features, inv], dim=1))
