import os

import torch.nn as nn

from opencood.models.JSCC_modules.channel import Channel


def _select_jscc_impl():
    impl = os.environ.get("OPENCOOD_JSCC_IMPL", "transformer").strip().lower()
    if impl in {"transformer", "trans"}:
        from opencood.models.JSCC_modules.JSCC_encoder_transformer import Encoder
        from opencood.models.JSCC_modules.JSCC_decoder_transformer import Decoder
        return Encoder, Decoder
    if impl in {"conv2d", "cnn", "conv"}:
        from opencood.models.JSCC_modules.JSCC_encoder_conv2d import Encoder
        from opencood.models.JSCC_modules.JSCC_decoder_conv2d import Decoder
        return Encoder, Decoder
    raise ValueError(f"Unsupported OPENCOOD_JSCC_IMPL={impl!r}. Expected transformer or conv2d.")


class JSCC(nn.Module):
    def __init__(self):
        super(JSCC, self).__init__()
        encoder_cls, decoder_cls = _select_jscc_impl()
        self.encoder = encoder_cls()
        self.decoder = decoder_cls()
        self.channel = Channel()

    def forward(self, x, channel_type, snr):
        squeeze_batch = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze_batch = True

        x = self.encoder(x, snr)
        x = self.channel(signal=x, channel_type=channel_type, snr=snr)
        x = self.decoder(x, snr)

        if squeeze_batch:
            x = x.squeeze(0)
        return x
