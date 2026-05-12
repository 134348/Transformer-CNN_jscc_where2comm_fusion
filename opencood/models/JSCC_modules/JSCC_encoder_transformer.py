import math

import torch
import torch.nn as nn



class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        latent_dim = 4
        nhead = 1
        dropout = 0

        self.embedding = nn.Conv1d(
            in_channels=1,
            out_channels=latent_dim,
            kernel_size=1,
            stride=1,
            padding=0
        )

        encoder_layer1 = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=nhead,
            dropout=dropout
        )
        self.Transformerlayers1 = nn.TransformerEncoder(
            encoder_layer1,
            num_layers=1
        )

        encoder_layer2 = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=nhead,
            dropout=dropout
        )
        self.Transformerlayers2 = nn.TransformerEncoder(
            encoder_layer2,
            num_layers=1
        )
        self.conv = nn.Conv1d(
            in_channels=latent_dim,
            out_channels=2,
            kernel_size=1,
            stride=1,
            padding=0
        )


    def forward(self, x, snr):
        # Input x: [B, 256, K]. Treat every selected point as one sequence.
        assert x.dim() == 3, "Expected input x to be of shape [B, 256, K]."
        B, feature_dim, K = x.shape

        x = x.permute(0, 2, 1).reshape(B * K, 1, feature_dim)  # [B*K, 1, 256]
        x = self.embedding(x)  # [all_K, latent_dim, 256]

        x = x.permute(2, 0, 1)  # [256, B*K, latent_dim]
        x = self.Transformerlayers1(x)
        x = self.Transformerlayers2(x)
        x = x.permute(1, 2, 0)  # [B*K, latent_dim, 256]

        x = self.conv(x)  # [B*K, 2, 256]
        x = x.reshape(B, K, 2, feature_dim).permute(0, 2, 3, 1)  # [B, 2, 256, K]

        norm = torch.norm(x, p=2, dim=[1, 2, 3], keepdim=True)
        norm = torch.clamp(norm, min=1e-8)
        scale = math.sqrt(x.shape[1] * x.shape[2] * x.shape[3] / 2)
        x = x / norm * scale

        assert torch.isnan(x).sum() == 0, "NaN values found in the JSCC_encoder output tensor."
        return x
