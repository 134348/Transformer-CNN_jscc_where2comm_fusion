import torch.nn as nn
import numpy as np
import torch
import math

class Channel(nn.Module):
    def __init__(self):
        super(Channel, self).__init__()

    def _format_snr(self, snr, signal):
        snr = torch.as_tensor(snr, dtype=signal.dtype, device=signal.device)
        if snr.numel() == 1:
            return snr.reshape(())
        if snr.dim() == 2 and signal.dim() == 4 and snr.shape[0] == signal.shape[0]:
            return snr.view(signal.shape[0], 1, 1, 1)
        while snr.dim() < signal.dim():
            snr = snr.unsqueeze(-1)
        return snr

    def forward(self, signal, channel_type, snr = None): # signal ([B, 2, 256])
        device = signal.device
        snr = self._format_snr(snr, signal)
        assert channel_type in [ 'rayleigh', 'awgn'], "channel_type must be one of 'rayleigh' or 'awgn'."

        if channel_type == 'awgn':
            noise_power = 1 / 2 /(10 ** (snr / 10))
            noise = torch.randn(signal.size(), device=device, dtype=signal.dtype) * torch.sqrt(noise_power)
            signal_awgn=  signal + noise  
            return signal_awgn
            
        elif channel_type == 'rayleigh':
            input_shape = signal.shape
            channel_in = signal.reshape(-1)
            L = channel_in.shape[0]
            channel_in = channel_in[:L // 2] + channel_in[L // 2:] * 1j 

            # AWGN noise
            std = torch.sqrt(1.0 / (2 * 10 ** (snr / 10)))
            noise_real = torch.normal(mean=0.0, std=std.item(), size=channel_in.size())
            noise_imag = torch.normal(mean=0.0, std=std.item(), size=channel_in.size())
            noise = noise_real + 1j * noise_imag
            noise = noise.to(device)
            # Rayleigh fading
            h = torch.sqrt(torch.normal(mean=0.0, std=1, size=channel_in.size()) ** 2
                       + torch.normal(mean=0.0, std=1, size=channel_in.size()) ** 2) / torch.sqrt(torch.tensor(2.0))
            h = h.to(device)
            # Apply fading and add noise
            channel_output = channel_in * h + noise
            # Channel estimation
            channel_output = channel_output/h

            channel_output = torch.cat([torch.real(channel_output), torch.imag(channel_output)])
            channel_output = channel_output.reshape(input_shape)
            return channel_output
        

""" # 计算每个元素的平方
            x_squared = signal ** 2
            mean_value = x_squared.mean()
            print("signal平均值为:", mean_value.item())
            # 计算每个元素的平方
            x_squared = noise ** 2
            # 计算所有元素的平均值
            mean_value = x_squared.mean()
            print("noise平均值为:", mean_value.item()) """
