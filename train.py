"""
Training script for SegDINO + Mask2Former
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import argparse
from PIL import Image

import sys
from pathlib import Path
# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from segdino_mask2former import build_model


class CornDataset(Dataset):
    """
    Corn instance segmentation dataset
    """
    
    def __init__(self, data_dir, split='train', img_size=512):
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.split = split
        
        # Check if train/val subdirectories exist
        img_dir_split = self.data_dir / f"Images/{split}"
        if img_dir_split.exists():
            # Structure: Images/train/, Images/val/
            img_dir = img_dir_split
            mask_dir = self.data_dir / f"Masks/{split}"
            
            self.img_paths = sorted(list(img_dir.glob("*.jpg")))
            if len(self.img_paths) == 0:
                self.img_paths = sorted(list(img_dir.glob("*.png")))
            
            self.mask_paths = [
                mask_dir / (p.stem + ".png") for p in self.img_paths
            ]
        else:
            # Structure: Images/ and Masks/ with annotations JSON
            import json
            
            img_dir = self.data_dir / "Images"
            mask_dir = self.data_dir / "Masks"
            
            # Load annotations to get split
            anno_file = self.data_dir / f"annotations_{split}.json"
            if not anno_file.exists():
                raise FileNotFoundError(
                    f"No annotations file found at {anno_file}. "
                    f"Expected either {img_dir_split} or {anno_file}"
                )
            
            with open(anno_file) as f:
                annotations = json.load(f)
            
            # Get image filenames from annotations
            if 'images' in annotations:
                # COCO format
                image_names = [img['file_name'] for img in annotations['images']]
            else:
                raise ValueError(f"Cannot parse annotations from {anno_file}")
            
            # Build paths
            self.img_paths = []
            self.mask_paths = []
            for img_name in image_names:
                img_path = img_dir / img_name
                # Mask has same name but always .png
                mask_name = Path(img_name).stem + ".png"
                mask_path = mask_dir / mask_name
                
                if img_path.exists() and mask_path.exists():
                    self.img_paths.append(img_path)
                    self.mask_paths.append(mask_path)
        
        print(f"[{split}] Found {len(self.img_paths)} images")
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        # Load image
        img = cv2.imread(str(self.img_paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        
        # Normalize (ImageNet stats)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = (img - mean) / std
        
        # Load mask (keep original size for now)
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        
        # Extract instance masks (before resizing to preserve IDs)
        instance_ids = np.unique(mask)
        instance_ids = instance_ids[instance_ids > 0]  # Remove background
        
        if len(instance_ids) == 0:
            # No instances, create dummy target
            target = {
                'labels': torch.zeros(0, dtype=torch.long),
                'masks': torch.zeros(0, self.img_size, self.img_size, dtype=torch.float32)
            }
        else:
            instance_masks = []
            for inst_id in instance_ids:
                # Extract instance mask and resize
                inst_mask = (mask == inst_id).astype(np.uint8)
                inst_mask = cv2.resize(inst_mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
                inst_mask = inst_mask.astype(np.float32)
                instance_masks.append(inst_mask)
            
            instance_masks = np.stack(instance_masks)
            
            target = {
                'labels': torch.zeros(len(instance_ids), dtype=torch.long),  # All class 0 (corn)
                'masks': torch.from_numpy(instance_masks).float()
            }
        
        return img, target


def collate_fn(batch):
    """
    Custom collate function for variable-length instance masks
    """
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets


def train_epoch(model, loader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    loss_ce_sum = 0.0
    loss_mask_sum = 0.0
    loss_dice_sum = 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for images, targets in pbar:
        images = images.to(device)
        
        # Move targets to device
        for t in targets:
            t['labels'] = t['labels'].to(device)
            t['masks'] = t['masks'].to(device)
        
        # Forward
        losses = model(images, targets)
        loss = losses['loss']
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Logging
        total_loss += loss.item()
        if 'loss_ce' in losses:
            loss_ce_sum += losses['loss_ce'].item()
        if 'loss_mask' in losses:
            loss_mask_sum += losses['loss_mask'].item()
        if 'loss_dice' in losses:
            loss_dice_sum += losses['loss_dice'].item()
        
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'ce': f"{losses.get('loss_ce', 0.0):.4f}",
            'mask': f"{losses.get('loss_mask', 0.0):.4f}",
            'dice': f"{losses.get('loss_dice', 0.0):.4f}"
        })
    
    return {
        'loss': total_loss / len(loader),
        'loss_ce': loss_ce_sum / len(loader),
        'loss_mask': loss_mask_sum / len(loader),
        'loss_dice': loss_dice_sum / len(loader),
    }


@torch.no_grad()
def validate(model, loader, device):
    """Validation"""
    model.eval()
    
    ious = []
    dices = []
    
    for images, targets in tqdm(loader, desc="Validation"):
        images = images.to(device)
        
        # Inference
        results = model.inference(images, score_threshold=0.5)
        
        # Compute metrics
        for result, target in zip(results, targets):
            pred_masks = result['masks']  # [N, H, W]
            gt_masks = target['masks']    # [M, H_gt, W_gt]
            
            if len(pred_masks) == 0 or len(gt_masks) == 0:
                continue
            
            # Resize pred_masks to match gt_masks if needed
            if pred_masks.shape[-2:] != gt_masks.shape[-2:]:
                import torch.nn.functional as F
                pred_masks = F.interpolate(
                    pred_masks.unsqueeze(1),  # [N, 1, H, W]
                    size=gt_masks.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(1)  # [N, H_gt, W_gt]
            
            # Compute IoU for each prediction
            for pred_mask in pred_masks:
                pred_mask = pred_mask.numpy()
                best_iou = 0.0
                
                for gt_mask in gt_masks:
                    gt_mask = gt_mask.numpy()
                    
                    intersection = (pred_mask * gt_mask).sum()
                    union = (pred_mask + gt_mask > 0).sum()
                    
                    if union > 0:
                        iou = intersection / union
                        best_iou = max(best_iou, iou)
                
                ious.append(best_iou)
            
            # Compute Dice
            for pred_mask in pred_masks:
                pred_mask = pred_mask.numpy()
                best_dice = 0.0
                
                for gt_mask in gt_masks:
                    gt_mask = gt_mask.numpy()
                    
                    intersection = (pred_mask * gt_mask).sum()
                    dice = (2.0 * intersection) / (pred_mask.sum() + gt_mask.sum() + 1e-6)
                    best_dice = max(best_dice, dice)
                
                dices.append(best_dice)
    
    return {
        'iou': np.mean(ious) if len(ious) > 0 else 0.0,
        'dice': np.mean(dices) if len(dices) > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--repo_dir', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_queries', type=int, default=100)
    parser.add_argument('--dec_layers', type=int, default=6)
    parser.add_argument('--output_dir', type=str, default='runs/segdino_m2f_official')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params / 1e6:.2f}M")
    print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")
    
    # Datasets
    train_dataset = CornDataset(args.data_dir, split='train', img_size=args.img_size)
    val_dataset = CornDataset(args.data_dir, split='val', img_size=args.img_size)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    
    # Training loop
    best_iou = 0.0
    
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*80}")
        
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device, epoch+1)
        
        print(f"\nTrain Metrics:")
        print(f"  Loss: {train_metrics['loss']:.4f}")
        print(f"  CE Loss: {train_metrics['loss_ce']:.4f}")
        print(f"  Mask Loss: {train_metrics['loss_mask']:.4f}")
        print(f"  Dice Loss: {train_metrics['loss_dice']:.4f}")
        
        # Validate
        if (epoch + 1) % 2 == 0:
            val_metrics = validate(model, val_loader, device)
            
            print(f"\nValidation Metrics:")
            print(f"  IoU: {val_metrics['iou']:.4f}")
            print(f"  Dice: {val_metrics['dice']:.4f}")
            
            # Save best model
            if val_metrics['iou'] > best_iou:
                best_iou = val_metrics['iou']
                torch.save(model.state_dict(), output_dir / 'best_model.pth')
                print(f"✓ Saved best model (IoU: {best_iou:.4f})")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_iou': best_iou,
            }, output_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        # Step scheduler
        scheduler.step()
    
    print("\n" + "="*80)
    print(f"Training completed! Best IoU: {best_iou:.4f}")
    print("="*80)


if __name__ == '__main__':
    main()

