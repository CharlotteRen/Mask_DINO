"""
Mask2Former Transformer Decoder
Based on official MultiScaleMaskedTransformerDecoder
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_components import (
    SelfAttentionLayer,
    CrossAttentionLayer,
    FFNLayer,
    MLP,
    PositionEmbeddingSine
)


class MultiScaleMaskedTransformerDecoder(nn.Module):
    """
    Official Mask2Former transformer decoder
    Multi-scale masked attention with learnable queries
    """
    
    def __init__(
        self,
        in_channels=256,
        mask_classification=True,
        num_classes=1,  # Corn instance segmentation (binary: corn vs background)
        hidden_dim=256,
        num_queries=100,
        nheads=8,
        dim_feedforward=2048,
        dec_layers=9,
        pre_norm=False,
        mask_dim=256,
        enforce_input_project=False,
    ):
        """
        Args:
            in_channels: channels of input multi-scale features
            mask_classification: whether to do mask classification
            num_classes: number of classes (excluding background)
            hidden_dim: transformer feature dimension
            num_queries: number of learnable queries
            nheads: number of attention heads
            dim_feedforward: FFN dimension
            dec_layers: number of decoder layers
            pre_norm: use pre-LayerNorm or post-LayerNorm
            mask_dim: mask feature dimension
            enforce_input_project: always use input projection even if channels match
        """
        super().__init__()
        
        assert mask_classification, "Only support mask classification"
        self.mask_classification = mask_classification
        
        # Positional encoding
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        
        # Transformer decoder layers
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()

        for _ in range(self.num_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_ffn_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

        self.decoder_norm = nn.LayerNorm(hidden_dim)

        self.num_queries = num_queries
        # Learnable query features and positional embeddings
        self.query_feat = nn.Embedding(num_queries, hidden_dim)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Level embedding for 3 scales
        self.num_feature_levels = 3
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        
        # Input projection for each scale
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1))
            else:
                self.input_proj.append(nn.Identity())

        # Output heads
        if self.mask_classification:
            self.class_embed = nn.Linear(hidden_dim, num_classes + 1)  # +1 for background
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for proj in self.input_proj:
            if isinstance(proj, nn.Conv2d):
                nn.init.xavier_uniform_(proj.weight)
                if proj.bias is not None:
                    nn.init.constant_(proj.bias, 0)

    def forward(self, x, mask_features, mask=None):
        """
        Args:
            x: list of multi-scale features [B, C, H_i, W_i] (3 scales)
            mask_features: [B, mask_dim, H, W] for mask prediction
            mask: optional padding mask (not used)
        
        Returns:
            dict with keys:
                'pred_logits': [B, Q, num_classes+1]
                'pred_masks': [B, Q, H, W]
                'aux_outputs': list of intermediate predictions
        """
        assert len(x) == self.num_feature_levels
        
        # Process multi-scale features
        src = []
        pos = []
        size_list = []
        
        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            # Positional encoding
            pos_i = self.pe_layer(x[i], None).flatten(2)  # [B, C, H*W]
            # Input projection + level embedding
            src_i = self.input_proj[i](x[i]).flatten(2) + self.level_embed.weight[i][None, :, None]
            
            # Transpose to [H*W, B, C] for transformer
            pos.append(pos_i.permute(2, 0, 1))
            src.append(src_i.permute(2, 0, 1))
        
        _, bs, _ = src[0].shape
        
        # Initialize queries [Q, B, C]
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
        
        predictions_class = []
        predictions_mask = []
        
        # Initial prediction from learnable queries
        outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
            output, mask_features, attn_mask_target_size=size_list[0]
        )
        predictions_class.append(outputs_class)
        predictions_mask.append(outputs_mask)
        
        # Transformer decoder layers
        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            
            # Fix attention mask: avoid all-True rows (more stable version)
            # Find rows where all values are True
            all_true_rows = (attn_mask.sum(-1) == attn_mask.shape[-1])
            if all_true_rows.any():
                # Set entire rows to False instead of indexing
                attn_mask = attn_mask.clone()
                attn_mask[all_true_rows] = False
            
            # Cross-attention
            output = self.transformer_cross_attention_layers[i](
                output, src[level_index],
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos[level_index],
                query_pos=query_embed
            )
            
            # Self-attention
            output = self.transformer_self_attention_layers[i](
                output, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=query_embed
            )
            
            # FFN
            output = self.transformer_ffn_layers[i](output)
            
            # Prediction heads
            outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
                output, mask_features, attn_mask_target_size=size_list[(i + 1) % self.num_feature_levels]
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)
        
        assert len(predictions_class) == self.num_layers + 1
        
        out = {
            'pred_logits': predictions_class[-1],
            'pred_masks': predictions_mask[-1],
            'aux_outputs': self._set_aux_loss(predictions_class, predictions_mask)
        }
        return out

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        """
        Generate predictions and attention mask from decoder output
        
        Args:
            output: [Q, B, C] decoder output
            mask_features: [B, mask_dim, H, W]
            attn_mask_target_size: (H, W) for attention mask
        
        Returns:
            outputs_class: [B, Q, num_classes+1]
            outputs_mask: [B, Q, H, W]
            attn_mask: [B*num_heads, Q, H*W] boolean mask
        """
        decoder_output = self.decoder_norm(output)
        decoder_output = decoder_output.transpose(0, 1)  # [B, Q, C]
        
        # Class prediction
        outputs_class = self.class_embed(decoder_output)
        
        # Mask prediction: einsum over mask features
        mask_embed = self.mask_embed(decoder_output)  # [B, Q, mask_dim]
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
        
        # Attention mask for next layer
        # Interpolate to target size and create boolean mask
        attn_mask = F.interpolate(
            outputs_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False
        )
        # [B, Q, H, W] -> [B, Q, H*W] -> [B, num_heads, Q, H*W] -> [B*num_heads, Q, H*W]
        attn_mask = (
            attn_mask.sigmoid().flatten(2).unsqueeze(1)
            .repeat(1, self.num_heads, 1, 1)
            .flatten(0, 1) < 0.5
        ).bool()
        attn_mask = attn_mask.detach()
        
        return outputs_class, outputs_mask, attn_mask

    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        """
        Auxiliary losses for intermediate layers
        """
        if self.mask_classification:
            return [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
            ]
        else:
            return [{"pred_masks": b} for b in outputs_seg_masks[:-1]]

