"""
Loss criterion for Mask2Former
Based on official SetCriterion
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    """
    Compute the DICE loss
    Args:
        inputs: [N, H*W] predictions (logits)
        targets: [N, H*W] ground truth
        num_masks: normalization factor
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    # Add epsilon for numerical stability
    loss = 1 - (numerator + 1.0) / (denominator + 1.0 + 1e-8)
    return loss.sum() / (num_masks + 1e-8)


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    """
    Compute the sigmoid CE loss
    Args:
        inputs: [N, H*W] predictions (logits)
        targets: [N, H*W] ground truth
        num_masks: normalization factor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / (num_masks + 1e-8)


class SetCriterion(nn.Module):
    """
    Loss criterion for Mask2Former
    Computes classification and mask losses
    """
    
    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        eos_coef=0.1,
        losses=["labels", "masks"],
    ):
        """
        Args:
            num_classes: number of object categories (excluding background)
            matcher: HungarianMatcher instance
            weight_dict: dict mapping loss names to weights
            eos_coef: weight for no-object class
            losses: list of losses to compute
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        
        # Weight for no-object class
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)
    
    def loss_labels(self, outputs, targets, indices, num_masks):
        """
        Classification loss (cross-entropy)
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()  # [B, Q, num_classes+1]
        
        # Get matched indices
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        
        # Create target tensor (default: background class)
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device
        )
        target_classes[idx] = target_classes_o
        
        # Cross-entropy loss
        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            self.empty_weight
        )
        
        losses = {"loss_ce": loss_ce}
        return losses
    
    def loss_masks(self, outputs, targets, indices, num_masks):
        """
        Mask loss (BCE + Dice)
        """
        assert "pred_masks" in outputs
        
        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        
        src_masks = outputs["pred_masks"]  # [B, Q, H, W]
        src_masks = src_masks[src_idx]  # [N, H, W] matched predictions
        
        # Get matched ground truth masks
        target_masks = []
        for t, (_, J) in zip(targets, indices):
            target_masks.append(t["masks"][J])
        
        if len(target_masks) == 0:
            # No matched masks
            return {
                "loss_mask": src_masks.sum() * 0.0,
                "loss_dice": src_masks.sum() * 0.0,
            }
        
        target_masks = torch.cat(target_masks)  # [N, H_gt, W_gt]
        target_masks = target_masks.to(src_masks)
        
        # Resize GT masks to match prediction size
        if target_masks.shape[-2:] != src_masks.shape[-2:]:
            target_masks = F.interpolate(
                target_masks.unsqueeze(1),  # [N, 1, H_gt, W_gt]
                size=src_masks.shape[-2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)  # [N, H, W]
            # Clamp to [0, 1] after interpolation
            target_masks = torch.clamp(target_masks, 0.0, 1.0)
        
        # Flatten for loss computation
        src_masks = src_masks.flatten(1)  # [N, H*W]
        target_masks = target_masks.flatten(1)  # [N, H*W]
        
        losses = {
            "loss_mask": sigmoid_ce_loss(src_masks, target_masks, num_masks),
            "loss_dice": dice_loss(src_masks, target_masks, num_masks),
        }
        
        return losses
    
    def _get_src_permutation_idx(self, indices):
        """Get batch and query indices for matched predictions"""
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx
    
    def _get_tgt_permutation_idx(self, indices):
        """Get batch and target indices for matched ground truth"""
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx
    
    def get_loss(self, loss, outputs, targets, indices, num_masks):
        """Dispatch to specific loss function"""
        loss_map = {
            'labels': self.loss_labels,
            'masks': self.loss_masks,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)
    
    def forward(self, outputs, targets):
        """
        Compute losses
        
        Args:
            outputs: dict with keys 'pred_logits', 'pred_masks', 'aux_outputs'
            targets: list of dicts with keys 'labels', 'masks'
        
        Returns:
            dict of losses
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        
        # Match predictions to targets
        indices = self.matcher(outputs_without_aux, targets)
        
        # Count total masks for normalization
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        num_masks = torch.clamp(num_masks, min=1).item()
        
        # Compute losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))
        
        # Auxiliary losses from intermediate layers
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)
        
        return losses

