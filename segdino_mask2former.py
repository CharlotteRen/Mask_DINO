"""
SegDINO + Mask2Former Official Integration
DINOv3 Backbone + Mask2Former Decoder
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from pathlib import Path

from pixel_decoder import SimpleFPN
from mask_decoder import MultiScaleMaskedTransformerDecoder
from matcher import HungarianMatcher
from criterion import SetCriterion


class DINOv3Backbone(nn.Module):
    """
    DINOv3 ViT backbone for multi-scale feature extraction
    """
    
    def __init__(self, dino_model, img_size=512, patch_size=14):
        super().__init__()
        self.dino = dino_model
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Freeze DINO backbone (optional)
        # for param in self.dino.parameters():
        #     param.requires_grad = False
    
    def forward(self, x):
        """
        Extract multi-scale features from DINOv3
        
        Args:
            x: [B, 3, H, W]
        
        Returns:
            features: list of [B, C, H_i, W_i] for 3 scales
        """
        B = x.shape[0]
        
        # Get intermediate features from DINO
        # DINOv3 returns dict with 'x_norm_clstoken', 'x_norm_patchtokens', 'x_prenorm', 'masks'
        with torch.amp.autocast('cuda', enabled=False):
            outputs = self.dino.forward_features(x.float())
        
        # Extract patch tokens
        if isinstance(outputs, dict):
            patch_tokens = outputs['x_norm_patchtokens']  # [B, N, C]
        else:
            patch_tokens = outputs[:, 1:]  # Skip CLS token
        
        C = patch_tokens.shape[-1]
        H = W = int(patch_tokens.shape[1] ** 0.5)
        
        # Reshape to spatial
        features = patch_tokens.transpose(1, 2).reshape(B, C, H, W)  # [B, C, H, W]
        
        # Create multi-scale features by downsampling
        # Scale 1: 1/4 resolution
        feat1 = F.avg_pool2d(features, kernel_size=2, stride=2)
        
        # Scale 2: 1/2 resolution
        feat2 = F.interpolate(features, scale_factor=2.0, mode='bilinear', align_corners=False)
        feat2 = F.avg_pool2d(feat2, kernel_size=2, stride=2)  # Back to original size
        
        # Scale 3: original resolution
        feat3 = features
        
        return [feat1, feat2, feat3]  # Low to high resolution


class SegDINOMask2Former(nn.Module):
    """
    Complete SegDINO + Mask2Former model
    """
    
    def __init__(
        self,
        dino_model,
        img_size=512,
        num_classes=1,
        hidden_dim=256,
        num_queries=100,
        nheads=8,
        dim_feedforward=2048,
        dec_layers=6,
        mask_dim=256,
    ):
        super().__init__()
        
        self.img_size = img_size
        self.num_classes = num_classes
        
        # Backbone
        self.backbone = DINOv3Backbone(dino_model, img_size=img_size)
        
        # Get DINO feature dimension
        dino_dim = dino_model.embed_dim  # Usually 1024 for ViT-L
        
        # Pixel decoder (FPN)
        self.pixel_decoder = SimpleFPN(
            in_channels_list=[dino_dim, dino_dim, dino_dim],  # Same dim for all scales
            conv_dim=hidden_dim,
            mask_dim=mask_dim
        )
        
        # Mask decoder (Transformer)
        self.mask_decoder = MultiScaleMaskedTransformerDecoder(
            in_channels=hidden_dim,
            mask_classification=True,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            nheads=nheads,
            dim_feedforward=dim_feedforward,
            dec_layers=dec_layers,
            pre_norm=False,
            mask_dim=mask_dim,
            enforce_input_project=False,
        )
        
        # Matcher and criterion
        self.matcher = HungarianMatcher(
            cost_class=2.0,
            cost_mask=5.0,
            cost_dice=5.0
        )
        
        # Loss weights
        weight_dict = {
            "loss_ce": 2.0,
            "loss_mask": 5.0,
            "loss_dice": 5.0,
        }
        
        # Add auxiliary loss weights
        aux_weight_dict = {}
        for i in range(dec_layers):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
        
        self.criterion = SetCriterion(
            num_classes=num_classes,
            matcher=self.matcher,
            weight_dict=weight_dict,
            eos_coef=0.1,
            losses=["labels", "masks"],
        )
        
        self.weight_dict = weight_dict
    
    def forward(self, x, targets=None):
        """
        Args:
            x: [B, 3, H, W] input images
            targets: (optional) list of dicts for training
        
        Returns:
            if training: dict of losses
            if inference: dict with 'pred_logits' and 'pred_masks'
        """
        # Extract multi-scale features
        backbone_features = self.backbone(x)
        
        # Pixel decoder: FPN
        mask_features, multi_scale_features = self.pixel_decoder(backbone_features)
        
        # Mask decoder: Transformer
        outputs = self.mask_decoder(multi_scale_features, mask_features)
        
        if self.training and targets is not None:
            # Compute losses
            losses = self.criterion(outputs, targets)
            
            # Weighted losses
            total_loss = sum(losses[k] * self.weight_dict[k] for k in losses.keys() if k in self.weight_dict)
            losses['loss'] = total_loss
            
            return losses
        else:
            # Inference
            return outputs
    
    def inference(self, x, score_threshold=0.5):
        """
        Inference with post-processing
        
        Args:
            x: [B, 3, H, W]
            score_threshold: confidence threshold
        
        Returns:
            list of dicts (len=B) with keys:
                'scores': [num_instances]
                'labels': [num_instances]
                'masks': [num_instances, H, W]
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
        
        # Post-process
        pred_logits = outputs['pred_logits']  # [B, Q, num_classes+1]
        pred_masks = outputs['pred_masks']    # [B, Q, H, W]
        
        results = []
        for b in range(pred_logits.shape[0]):
            scores = pred_logits[b].softmax(-1)  # [Q, num_classes+1]
            labels = scores.argmax(-1)  # [Q]
            scores = scores.max(-1)[0]  # [Q]
            
            # Filter by score and label (exclude background class)
            keep = (scores > score_threshold) & (labels < self.num_classes)
            
            if keep.sum() == 0:
                results.append({
                    'scores': torch.tensor([]),
                    'labels': torch.tensor([]),
                    'masks': torch.empty(0, pred_masks.shape[2], pred_masks.shape[3])
                })
                continue
            
            scores = scores[keep]
            labels = labels[keep]
            masks = pred_masks[b][keep]  # [num_instances, H, W]
            
            # Threshold masks
            masks = (masks.sigmoid() > 0.5).float()
            
            results.append({
                'scores': scores.cpu(),
                'labels': labels.cpu(),
                'masks': masks.cpu()
            })
        
        return results


def build_model(dino_ckpt_path, repo_dir, img_size=512, num_queries=100, dec_layers=6):
    """
    Build SegDINO + Mask2Former model
    
    Args:
        dino_ckpt_path: path to DINOv3 checkpoint (.pth or .safetensors)
        repo_dir: path to dinov3 repo
        img_size: input image size
        num_queries: number of object queries
        dec_layers: number of decoder layers
    
    Returns:
        model: SegDINOMask2Former
    """
    # Load DINOv3
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    
    # Import DINOv3 (note: the module is called dinov3, not dinov2)
    try:
        import dinov3.models.vision_transformer as vits
    except ModuleNotFoundError:
        try:
            # Try alternative path (dinov2)
            import dinov2.models.vision_transformer as vits
        except ModuleNotFoundError:
            try:
                # Try direct models path
                import models.vision_transformer as vits
            except ModuleNotFoundError:
                raise RuntimeError(
                    f"Cannot import dinov3 from {repo_dir}. "
                    "Please check that the dinov3 repo is at the correct path.\n"
                    f"Expected: {repo_dir}/dinov3/models/vision_transformer.py"
                )
    
    # Load weights first to detect model size
    print(f"Loading weights from {dino_ckpt_path}")
    if dino_ckpt_path.endswith('.safetensors'):
        from safetensors.torch import load_file
        state_dict = load_file(dino_ckpt_path)
    else:
        state_dict = torch.load(dino_ckpt_path, map_location='cpu')
        if 'model' in state_dict:
            state_dict = state_dict['model']
    
    # Detect model size from weights
    if 'norm.weight' in state_dict:
        embed_dim = state_dict['norm.weight'].shape[0]
    elif 'encoder.norm.weight' in state_dict:
        embed_dim = state_dict['encoder.norm.weight'].shape[0]
    else:
        # Fallback: check cls_token or pos_embed
        if 'cls_token' in state_dict:
            embed_dim = state_dict['cls_token'].shape[-1]
        else:
            print("⚠ Cannot detect embed_dim, defaulting to 1024 (ViT-L)")
            embed_dim = 1024
    
    # Map embed_dim to model size
    model_configs = {
        384: ('small', 'vit_small'),
        768: ('base', 'vit_base'),
        1024: ('large', 'vit_large'),
        1280: ('huge', 'vit_huge'),
    }
    
    if embed_dim in model_configs:
        model_name, vit_fn = model_configs[embed_dim]
        print(f"Detected ViT-{model_name.upper()} (embed_dim={embed_dim})")
    else:
        raise ValueError(f"Unsupported embed_dim: {embed_dim}")
    
    # Create DINOv3 model with correct size
    vit_constructor = getattr(vits, vit_fn)
    dino_model = vit_constructor(
        patch_size=14,
        img_size=518,
        init_values=1.0,
        block_chunks=0
    )
    
    # Load weights
    missing_keys, unexpected_keys = dino_model.load_state_dict(state_dict, strict=False)
    if len(missing_keys) > 0:
        print(f"Missing keys: {len(missing_keys)}")
    if len(unexpected_keys) > 0:
        print(f"Unexpected keys: {len(unexpected_keys)}")
    dino_model.eval()
    
    # Build full model
    model = SegDINOMask2Former(
        dino_model=dino_model,
        img_size=img_size,
        num_classes=1,  # Binary: corn vs background
        hidden_dim=256,
        num_queries=num_queries,
        nheads=8,
        dim_feedforward=2048,
        dec_layers=dec_layers,
        mask_dim=256,
    )
    
    return model

