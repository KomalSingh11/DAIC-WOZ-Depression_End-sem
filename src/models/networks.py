from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepressionDNN(nn.Module):
    """Depression classification DNN on 256-D speaker embeddings (main paper, Sec. 5.2).

    Architecture: 256 -> 128 -> 128 -> 128 -> 2   (3 hidden layers, 128 ReLU units each)
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden: int = 128,
        n_classes: int = 2,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Output of the last hidden layer (128-D)."""
        h = x
        for layer in list(self.net.children())[:-1]:
            h = layer(h)
        return h


class SpeakerDNN(nn.Module):
    """Speaker classification DNN (main paper, Sec. 5.1).

    Architecture: 256 -> 128 -> 64 -> 128 -> N speakers
    """

    def __init__(
        self,
        input_dim: int = 256,
        n_speakers: int = 10,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, n_speakers),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DilatedCNN(nn.Module):
    """FVTC dilated CNN, following Huang, Epps & Joachim (ICASSP 2020), Sec. 3.2 / Fig. 2.

    Input : (B, K*K, D+1) = (B, 9, 101)   (9 streams R_ij, 101 delays 0..100)

    Layers (Fig. 2):
      Conv_1..4 : 4 parallel Conv1d(9 -> 32), filter 15x1, dilation 1/3/7/15, 'same' padding.
                  A standard Conv1d keeps a separate 15-tap kernel per input stream and sums
                  over the streams  ==  Eq. (6) of Huang et al.
      concat    : 4 x 32 = 128 channels -> BatchNorm -> LeakyReLU -> MaxPool(2)        (101 -> 50)
      Conv_5    : Conv1d(128 -> 32), k=3, stride 2, 'same' -> BN -> LeakyReLU -> Dropout (50 -> 25)
      Conv_6    : Conv1d(32 -> 32),  k=3, stride 2, valid  -> BN -> LeakyReLU            (25 -> 12)
      flatten   : 12 x 32 = 384
      FC_1, FC_2: 32 ReLU units each
      classifier: 2 units (softmax)
    embed() returns the FC_2 output (32-D) -> used as the CNN branch in the combined net.
    """

    def __init__(
        self,
        in_channels: int = 9,
        hidden: int = 32,
        n_classes: int = 2,
        dropout: float = 0.40,
        n_delays: int = 101,
        dilations=(1, 3, 7, 15),
        kernel_size: int = 15,
    ):
        super().__init__()

        self.in_channels = in_channels

        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels,
                    hidden,
                    kernel_size=kernel_size,
                    dilation=d,
                    padding=d * (kernel_size - 1) // 2,  # 'same' length
                )
                for d in dilations
            ]
        )

        cat_ch = hidden * len(dilations)  # 128

        self.bn_cat = nn.BatchNorm1d(cat_ch)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv5 = nn.Conv1d(cat_ch, hidden, kernel_size=3, stride=2, padding=1)
        self.bn5 = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)

        self.conv6 = nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=0)
        self.bn6 = nn.BatchNorm1d(hidden)

        l1 = n_delays // 2               # after MaxPool           (101 -> 50)
        l2 = (l1 + 2 * 1 - 3) // 2 + 1   # Conv_5, stride 2, pad 1 (50  -> 25)
        l3 = (l2 - 3) // 2 + 1           # Conv_6, stride 2, valid (25  -> 12)
        self.flat_dim = hidden * l3      # 32 * 12 = 384

        self.fc1 = nn.Linear(self.flat_dim, 32)
        self.fc2 = nn.Linear(32, 32)
        self.classifier = nn.Linear(32, n_classes)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"DilatedCNN expects (B, C, D) = (B, 9, 101), got {tuple(x.shape)}"
            )
        return x

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._prepare_input(x)

        h = torch.cat([conv(x) for conv in self.branches], dim=1)
        h = self.pool(F.leaky_relu(self.bn_cat(h), negative_slope=0.01))

        h = F.leaky_relu(self.bn5(self.conv5(h)), negative_slope=0.01)
        h = self.dropout(h)

        h = F.leaky_relu(self.bn6(self.conv6(h)), negative_slope=0.01)

        h = torch.flatten(h, start_dim=1)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        return h

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self._features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._features(x))


class CombinedDepressionNet(nn.Module):
    """Combined network of the main paper, Fig. 2.

    Speaker branch : 256 -> 128 -> 128 -> 128            (DNN, 128-D output)
    FVTC branch    : dilated CNN (Huang et al.) -> FC_2  (32-D output)
    Fusion         : concatenate (128 + 32 = 160) -> 2-unit output layer (softmax in the loss)
    """

    def __init__(
        self,
        emb_dim: int = 256,
        fvtc_channels: int = 9,
        fvtc_delay: int = 101,
        hidden: int = 64,  # unused, kept for call compatibility
    ):
        super().__init__()

        self.dnn = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        self.cnn = DilatedCNN(
            in_channels=fvtc_channels,
            hidden=32,
            n_classes=2,
            dropout=0.40,
            n_delays=fvtc_delay,
        )

        self.out = nn.Linear(128 + 32, 2)

    def forward(
        self,
        emb: torch.Tensor,
        fvtc: torch.Tensor,
    ) -> torch.Tensor:

        h1 = self.dnn(emb)
        h2 = self.cnn.embed(fvtc)

        fused = torch.cat([h1, h2], dim=-1)

        return self.out(fused)