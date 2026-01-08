"""
Simplified Pixel Decoder (FPN-style) for Mask2Former
Based on official implementation but without Detectron2 dependency
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleFPN(nn.Module):
    """
    Simplified FPN pixel decoder
    Takes multi-scale features and outputs mask features + multi-scale features
    """
    
    def __init__(self, in_channels_list, conv_dim=256, mask_dim=256):
        """
        Args:
            in_channels_list: list of input channels for each scale (e.g., [256, 512, 1024])
            conv_dim: hidden dimension for lateral/output convs
            mask_dim: output mask feature dimension
        """
        super().__init__()
        
        self.in_channels_list = in_channels_list
        self.conv_dim = conv_dim
        self.mask_dim = mask_dim
        self.num_feature_levels = 3  # Always use 3 scales for Mask2Former
        
        # Lateral and output convolutions for each level
        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()
        
        for idx, in_channels in enumerate(in_channels_list):
            if idx == len(in_channels_list) - 1:
                # Highest resolution: only output conv
                output_conv = nn.Sequential(
                    nn.Conv2d(in_channels, conv_dim, 3, padding=1, bias=False),
                    nn.GroupNorm(32, conv_dim),
                    nn.ReLU()
                )
                self.lateral_convs.append(None)
                self.output_convs.append(output_conv)
            else:
                # Lower resolutions: lateral + output conv
                lateral_conv = nn.Sequential(
                    nn.Conv2d(in_channels, conv_dim, 1, bias=False),
                    nn.GroupNorm(32, conv_dim)
                )
                output_conv = nn.Sequential(
                    nn.Conv2d(conv_dim, conv_dim, 3, padding=1, bias=False),
                    nn.GroupNorm(32, conv_dim),
                    nn.ReLU()
                )
                self.lateral_convs.append(lateral_conv)
                self.output_convs.append(output_conv)
        
        # Reverse to process top-down
        self.lateral_convs = self.lateral_convs[::-1]
        self.output_convs = self.output_convs[::-1]
        
        # Final mask features projection
        self.mask_features = nn.Conv2d(conv_dim, mask_dim, 3, padding=1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, features):
        """
        Args:
            features: list of [B, C_i, H_i, W_i] from backbone (low to high res)
        
        Returns:
            mask_features: [B, mask_dim, H, W] - highest resolution mask features
            multi_scale_features: list of 3 feature maps for transformer decoder
        """
        multi_scale_features = []
        
        # Process top-down (from low to high resolution)
        y = None
        for idx, (lateral_conv, output_conv) in enumerate(zip(self.lateral_convs, self.output_convs)):
            x = features[::-1][idx]  # Reverse to go from coarse to fine
            
            if lateral_conv is None:
                # Highest resolution
                y = output_conv(x)
            else:
                # Lower resolutions: lateral + upsample
                cur_fpn = lateral_conv(x)
                if y is not None:
                    y = F.interpolate(y, size=cur_fpn.shape[-2:], mode="nearest")
                    y = cur_fpn + y
                else:
                    y = cur_fpn
                y = output_conv(y)
            
            # Collect first 3 levels for transformer
            if len(multi_scale_features) < self.num_feature_levels:
                multi_scale_features.append(y)
        
        # Generate final mask features
        mask_features = self.mask_features(y)
        
        return mask_features, multi_scale_features

