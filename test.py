"""
Test/Inference script for SegDINO + Mask2Former
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
from matplotlib import cm

import sys
from pathlib import Path
# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from segdino_mask2former import build_model
from train import CornDataset, collate_fn


@torch.no_grad()
def evaluate_model(model, loader, device, save_dir=None):
    """
    Evaluate model and compute metrics
    """
    model.eval()
    
    all_ious = []
    all_dices = []
    all_precisions = []
    all_recalls = []
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    for idx, (images, targets) in enumerate(tqdm(loader, desc="Evaluating")):
        images = images.to(device)
        
        # Inference
        results = model.inference(images, score_threshold=0.5)
        
        # Compute metrics and visualize
        for b, (result, target) in enumerate(zip(results, targets)):
            pred_masks = result['masks']  # [N, H, W]
            pred_scores = result['scores']
            gt_masks = target['masks']    # [M, H, W]
            
            # Sample-level metrics
            sample_ious = []
            sample_dices = []
            
            if len(pred_masks) == 0:
                # No predictions
                if len(gt_masks) > 0:
                    # Should have predictions but didn't
                    all_recalls.append(0.0)
                    all_precisions.append(0.0)
                continue
            
            # Compute metrics for each prediction
            for pred_mask in pred_masks:
                pred_mask = pred_mask.numpy()
                
                if len(gt_masks) == 0:
                    # False positive
                    all_precisions.append(0.0)
                    continue
                
                best_iou = 0.0
                best_dice = 0.0
                
                for gt_mask in gt_masks:
                    gt_mask = gt_mask.numpy()
                    
                    # IoU
                    intersection = (pred_mask * gt_mask).sum()
                    union = (pred_mask + gt_mask > 0).sum()
                    
                    if union > 0:
                        iou = intersection / union
                        best_iou = max(best_iou, iou)
                    
                    # Dice
                    dice = (2.0 * intersection) / (pred_mask.sum() + gt_mask.sum() + 1e-6)
                    best_dice = max(best_dice, dice)
                
                sample_ious.append(best_iou)
                sample_dices.append(best_dice)
            
            if len(sample_ious) > 0:
                all_ious.extend(sample_ious)
                all_dices.extend(sample_dices)
            
            # Precision and recall
            if len(gt_masks) > 0:
                # Count true positives (IoU > 0.5)
                tp = sum(1 for iou in sample_ious if iou > 0.5)
                fp = len(pred_masks) - tp
                fn = len(gt_masks) - tp
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                
                all_precisions.append(precision)
                all_recalls.append(recall)
            
            # Visualize
            if save_dir and idx < 20:  # Save first 20 samples
                visualize_prediction(
                    images[b],
                    pred_masks,
                    pred_scores,
                    gt_masks,
                    save_path=save_dir / f"sample_{idx}_{b}.png"
                )
    
    # Aggregate metrics
    metrics = {
        'mean_iou': np.mean(all_ious) if len(all_ious) > 0 else 0.0,
        'mean_dice': np.mean(all_dices) if len(all_dices) > 0 else 0.0,
        'mean_precision': np.mean(all_precisions) if len(all_precisions) > 0 else 0.0,
        'mean_recall': np.mean(all_recalls) if len(all_recalls) > 0 else 0.0,
        'std_iou': np.std(all_ious) if len(all_ious) > 0 else 0.0,
        'num_samples': len(all_ious),
    }
    
    return metrics


def visualize_prediction(image, pred_masks, pred_scores, gt_masks, save_path):
    """
    Visualize predictions and ground truth
    """
    # Denormalize image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image.cpu() * std + mean
    image = image.permute(1, 2, 0).numpy()
    image = np.clip(image, 0, 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # Predictions
    axes[1].imshow(image)
    if len(pred_masks) > 0:
        # Combine masks with different colors
        combined_mask = np.zeros((*pred_masks[0].shape, 3))
        colors = cm.get_cmap('tab10')(np.linspace(0, 1, len(pred_masks)))[:, :3]
        
        for i, (mask, score) in enumerate(zip(pred_masks, pred_scores)):
            mask = mask.numpy()
            color = colors[i % len(colors)]
            combined_mask += mask[:, :, None] * color * 0.6
        
        combined_mask = np.clip(combined_mask, 0, 1)
        axes[1].imshow(combined_mask, alpha=0.7)
        
        # Draw contours
        for mask in pred_masks:
            mask = (mask.numpy() * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                contour = contour.squeeze()
                if len(contour) > 2:
                    axes[1].plot(contour[:, 0], contour[:, 1], 'r-', linewidth=2)
    
    axes[1].set_title(f"Predictions ({len(pred_masks)})")
    axes[1].axis('off')
    
    # Ground truth
    axes[2].imshow(image)
    if len(gt_masks) > 0:
        combined_mask = np.zeros((*gt_masks[0].shape, 3))
        colors = cm.get_cmap('tab10')(np.linspace(0, 1, len(gt_masks)))[:, :3]
        
        for i, mask in enumerate(gt_masks):
            mask = mask.numpy()
            color = colors[i % len(colors)]
            combined_mask += mask[:, :, None] * color * 0.6
        
        combined_mask = np.clip(combined_mask, 0, 1)
        axes[2].imshow(combined_mask, alpha=0.7)
        
        # Draw contours
        for mask in gt_masks:
            mask = (mask.numpy() * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                contour = contour.squeeze()
                if len(contour) > 2:
                    axes[2].plot(contour[:, 0], contour[:, 1], 'g-', linewidth=2)
    
    axes[2].set_title(f"Ground Truth ({len(gt_masks)})")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--repo_dir', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--model_weights', type=str, required=True)
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_queries', type=int, default=100)
    parser.add_argument('--dec_layers', type=int, default=6)
    parser.add_argument('--output_dir', type=str, default='results/segdino_m2f_official')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val'])
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build model
    print("Building model...")
    model = build_model(
        dino_ckpt_path=args.ckpt,
        repo_dir=args.repo_dir,
        img_size=args.img_size,
        num_queries=args.num_queries,
        dec_layers=args.dec_layers
    )
    
    # Load trained weights
    print(f"Loading model weights from {args.model_weights}")
    state_dict = torch.load(args.model_weights, map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.to(device)
    
    # Dataset
    dataset = CornDataset(args.data_dir, split=args.split, img_size=args.img_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Evaluate
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nEvaluating on {args.split} set...")
    metrics = evaluate_model(model, loader, device, save_dir=output_dir / "visualizations")
    
    # Print results
    print("\n" + "="*80)
    print("Evaluation Results")
    print("="*80)
    print(f"Mean IoU:       {metrics['mean_iou']:.4f} ± {metrics['std_iou']:.4f}")
    print(f"Mean Dice:      {metrics['mean_dice']:.4f}")
    print(f"Mean Precision: {metrics['mean_precision']:.4f}")
    print(f"Mean Recall:    {metrics['mean_recall']:.4f}")
    print(f"Num Samples:    {metrics['num_samples']}")
    print("="*80)
    
    # Save results
    with open(output_dir / "metrics.txt", "w") as f:
        f.write("="*80 + "\n")
        f.write("Evaluation Results\n")
        f.write("="*80 + "\n")
        f.write(f"Mean IoU:       {metrics['mean_iou']:.4f} ± {metrics['std_iou']:.4f}\n")
        f.write(f"Mean Dice:      {metrics['mean_dice']:.4f}\n")
        f.write(f"Mean Precision: {metrics['mean_precision']:.4f}\n")
        f.write(f"Mean Recall:    {metrics['mean_recall']:.4f}\n")
        f.write(f"Num Samples:    {metrics['num_samples']}\n")
        f.write("="*80 + "\n")
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()

