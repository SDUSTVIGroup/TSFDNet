import torch
import torch.nn as nn
import torchvision.ops as ops

class DeformableConv2d(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 bias=False):
        super(DeformableConv2d, self).__init__()
        
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        
        self.offset_conv = nn.Conv2d(in_channels, 
                                     3 * kernel_size * kernel_size, 
                                     kernel_size=kernel_size, 
                                     stride=stride,
                                     padding=padding)
        
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)
        
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=1)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward(self, x):
        out = self.offset_conv(x)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask) 
        
        return ops.deform_conv2d(input=x, 
                                 offset=offset, 
                                 weight=self.weight, 
                                 bias=self.bias, 
                                 stride=self.stride, 
                                 padding=self.padding, 
                                 mask=mask)
