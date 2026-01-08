"""
Hungarian Matcher for Mask2Former
Based on official implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Compute the DICE loss for matching
    Args:
        inputs: [N, H*W] predictions
        targets: [M, H*W] ground truth
    Returns:
        cost_matrix: [N, M]
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    # Add epsilon for numerical stability
    loss = 1 - (numerator + 1.0) / (denominator + 1.0 + 1e-8)
    return loss


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Compute the sigmoid CE loss for matching
    Args:
        inputs: [N, H*W] predictions (logits)
        targets: [M, H*W] ground truth
    Returns:
        cost_matrix: [N, M]
    """
    hw = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(
        inputs, torch.ones_like(inputs), reduction="none"
    )
    neg = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )

    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum(
        "nc,mc->nm", neg, (1 - targets)
    )

    return loss / hw


class HungarianMatcher(nn.Module):
    """
    Hungarian matcher for bipartite matching between predictions and targets
    """
    
    def __init__(self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0):
        """
        Args:
            cost_class: weight for classification cost
            cost_mask: weight for mask BCE cost
            cost_dice: weight for mask dice cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        
        assert cost_class != 0 or cost_mask != 0 or cost_dice != 0, "all costs can't be 0"
    
    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        Performs the matching
        
        Args:
            outputs: dict with keys:
                'pred_logits': [B, Q, num_classes+1]
                'pred_masks': [B, Q, H, W]
            targets: list of dicts (len=B), each with keys:
                'labels': [num_instances] class labels
                'masks': [num_instances, H, W] binary masks
        
        Returns:
            List of (pred_indices, target_indices) tuples for each batch element
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]
        
        indices = []
        
        # Process each image in batch
        for b in range(bs):
            out_prob = outputs["pred_logits"][b].softmax(-1)  # [Q, num_classes+1]
            tgt_ids = targets[b]["labels"]  # [num_instances]
            
            if len(tgt_ids) == 0:
                # No ground truth, all queries are unmatched
                indices.append((torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64)))
                continue
            
            # Classification cost
            cost_class = -out_prob[:, tgt_ids]  # [Q, num_instances]
            
            # Mask cost
            out_mask = outputs["pred_masks"][b]  # [Q, H, W]
            tgt_mask = targets[b]["masks"].to(out_mask)  # [num_instances, H_gt, W_gt]
            
            # Resize GT masks to match prediction size
            if tgt_mask.shape[-2:] != out_mask.shape[-2:]:
                tgt_mask = F.interpolate(
                    tgt_mask.unsqueeze(1),  # [num_instances, 1, H_gt, W_gt]
                    size=out_mask.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(1)  # [num_instances, H, W]
                # Clamp to [0, 1] after interpolation
                tgt_mask = torch.clamp(tgt_mask, 0.0, 1.0)
            
            # Flatten for cost computation
            out_mask = out_mask.flatten(1)  # [Q, H*W]
            tgt_mask = tgt_mask.flatten(1)  # [num_instances, H*W]
            
            # BCE cost
            cost_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
            
            # Dice cost
            cost_dice = batch_dice_loss(out_mask, tgt_mask)
            
            # Final cost matrix
            C = (
                self.cost_mask * cost_mask
                + self.cost_class * cost_class
                + self.cost_dice * cost_dice
            )
            
            # Check for NaN/Inf and replace with large value
            C = C.cpu()
            if torch.isnan(C).any() or torch.isinf(C).any():
                print(f"Warning: Cost matrix contains NaN/Inf values, replacing with large value")
                C = torch.nan_to_num(C, nan=1e6, posinf=1e6, neginf=1e6)
            
            # Hungarian algorithm
            pred_idx, tgt_idx = linear_sum_assignment(C)
            
            indices.append((
                torch.as_tensor(pred_idx, dtype=torch.int64),
                torch.as_tensor(tgt_idx, dtype=torch.int64)
            ))
        
        return indices

