import torch
import torch.nn as nn

class FL_decoder_module(nn.Module):  
    def __init__(self, in_channels, out_channels, kernel_size):
        super(FL_decoder_module, self).__init__()
        self.deconv = nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, bias=False,padding=1)
        self.batch_norm = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)  
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.deconv(x)
        x = self.batch_norm(x)
        x = self.relu(x)
        return x


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder,self).__init__()

        self.fl1 = FL_decoder_module(in_channels=2, out_channels=16, kernel_size=3)
        self.fl2 = FL_decoder_module(in_channels=16, out_channels=32, kernel_size=3)
        self.fl3 = FL_decoder_module(in_channels=32, out_channels=64, kernel_size=3)
        self.fl4 = FL_decoder_module(in_channels=64, out_channels=64, kernel_size=3)
        self.fl5 = FL_decoder_module(in_channels=64, out_channels=32, kernel_size=3)
        self.fl6 = FL_decoder_module(in_channels=32, out_channels=1, kernel_size=3)

    def forward(self, x, snr): # x: [B, 2, 256, K]
        assert x.dim() == 4, "Expected input x to be of shape [B, 2, 256, K]."
        x = self.fl1(x)
        x = self.fl2(x)
        x = self.fl3(x)
        x = self.fl4(x)
        x = self.fl5(x)
        x = self.fl6(x)

        assert torch.isnan(x).sum() == 0, "NaN values found in the JSCC_decoder output tensor."
        assert x.shape[1] == 1, "The channel dimensions must equal to 1."
        x = x.squeeze(1) # [B, 256, K]

        return x

if __name__ == '__main__':
    #测试
    encoder = Decoder()
    input = torch.randn((2, 256,12))
    output = encoder(input)
    print(output.shape)
