import torch
import torch.nn as nn

class FL_encoder_module(nn.Module):  
    def __init__(self, in_channels, out_channels, kernel_size):
        super(FL_encoder_module, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding='same')
        self.batch_norm = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)  
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.batch_norm(x)
        x = self.relu(x)
        return x

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder,self).__init__()
        self.fl1 = FL_encoder_module(in_channels=1, out_channels=64, kernel_size=5)
        self.fl2 = FL_encoder_module(in_channels=64, out_channels=64, kernel_size=3)
        self.fl3 = FL_encoder_module(in_channels=64, out_channels=32,  kernel_size=3)
        self.fl4 = FL_encoder_module(in_channels=32, out_channels=16,  kernel_size=3)
        self.fl5 = FL_encoder_module(in_channels=16, out_channels=2,  kernel_size=3)

    def forward(self, x, snr): # [B, 256, K]
        assert x.dim() == 3, "Expected input x to be of shape [B, 256, K]."
        x = x.unsqueeze(1) # [B, 1, 256, K]
        assert len(x.shape) == 4, "Expected input x to be of shape (batch_size, channel, height, width)"
        assert len(snr.shape) == 2 and snr.shape[1] == 1, "Expected snr to be of shape (batch_size, 1)"

        x = self.fl1(x)      
        x = self.fl2(x)
        x = self.fl3(x)
        x = self.fl4(x)
        x = self.fl5(x)#torch.Size([B, 2, 256, K])

        assert torch.isnan(x).sum() == 0, "NaN values found in the JSCC_encoder output tensor."

        norm = torch.norm(x, p=2, dim=[1, 2, 3], keepdim=True) # p=2 表示 L2 范数
        norm = torch.clamp(norm, min=1e-8)
        scale_factor = torch.sqrt(torch.tensor(x.shape[1] * x.shape[2] * x.shape[3] / 2.0, dtype=x.dtype, device=x.device))
        x = x / norm * scale_factor # 功率归一化, x的平方后的平均值是0.5
        return x #torch.Size([B, 2, 256, K])

if __name__ == '__main__':
    #测试
    encoder = Encoder()
    input = torch.randn((256,12))
    output = encoder(input)
    print(output.shape)
