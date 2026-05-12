import torch
import torch.nn as nn



class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        latent_dim = 4
        nhead = 1
        dropout = 0

        self.embedding = nn.Conv1d(
            in_channels=2,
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
        self.output_layer = nn.Conv1d(
            in_channels=latent_dim,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0
        )


    def forward(self, x, snr):
        # Input x: [B, 2, 256, K].
        assert x.dim() == 4, "Expected input x to be of shape [B, 2, 256, K]."
        B, channel_dim, feature_dim, K = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B * K, channel_dim, feature_dim)
        x = self.embedding(x)  # [all_K, latent_dim, 256]

        x = x.permute(2, 0, 1)  # [256, B*K, latent_dim]
        x = self.Transformerlayers1(x)
        x = self.Transformerlayers2(x)
        x = x.permute(1, 2, 0)  # [B*K, latent_dim, 256]

        x = self.output_layer(x)  # [B*K, 1, 256]

        x = x.reshape(B, K, 1, feature_dim).permute(0, 2, 3, 1).squeeze(1)  # [B, 256, K]
        assert torch.isnan(x).sum() == 0, "NaN values found in the JSCC_decoder output tensor."
        return x
