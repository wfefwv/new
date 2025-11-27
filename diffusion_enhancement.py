import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
import warnings
warnings.filterwarnings('ignore')


class DiffusionMultiScaleEnhancer(nn.Module):
    """
    Diffusion-Based Multi-Scale Feature Enhancement
    利用扩散模型的多尺度特征表示能力增强AGIQA
    """
    
    def __init__(self, embed_dim=768, num_scales=3):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_scales = num_scales
        
        # ============ 加载预训练的VAE编码器（扩散模型的一部分） ============
        try:
            # 使用Stable Diffusion的VAE
            self.vae = AutoencoderKL.from_pretrained(
                "stabilityai/stable-diffusion-2-1",
                subfolder="vae"
            )
            # 冻结VAE
            for param in self.vae.parameters():
                param.requires_grad = False
        except Exception as e:
            print(f"Warning: VAE not available: {e}")
            self.vae = None
        
        # ============ 多尺度特征提取器 ============
        self.scale_extractors = nn.ModuleList([
            ScaleFeatureExtractor(embed_dim, scale_factor)
            for scale_factor in [0.5, 1.0, 2.0]
        ])
        
        # ============ 特征融合器 ============
        self.multi_scale_fusion = MultiScaleFusion(embed_dim, num_scales)
        
        # ============ 特征增强适配器 ============
        self.enhancement_adapters = nn.ModuleList([
            FeatureEnhancementAdapter(embed_dim)
            for _ in range(num_scales)
        ])
        
        # ============ 金字塔特征融合 ============
        self.pyramid_fusion = PyramidFeatureFusion(embed_dim, num_scales)
    
    def extract_multiscale_features(self, x):
        """
        从不同尺度提取特征
        
        Args:
            x: (B, 768) 或 (B, 50, 768) 输入特征
        
        Returns:
            multi_scale_features: list of (B, 768)
        """
        
        # 确保输入是2D或3D张量
        if x.dim() == 3:
            x = x.mean(dim=1)  # (B, 768)
        
        batch_size = x.shape[0]
        device = x.device
        
        multi_scale_features = []
        
        for scale_idx, extractor in enumerate(self.scale_extractors):
            # 创建不同尺度版本
            scale_factor = [0.5, 1.0, 2.0][scale_idx]
            
            if scale_factor < 1.0:
                # 下采样
                scaled_x = F.adaptive_avg_pool1d(x.unsqueeze(1), int(768 * scale_factor)).squeeze(1)
            elif scale_factor > 1.0:
                # 上采样
                scaled_x = F.interpolate(
                    x.unsqueeze(1),
                    size=int(768 * scale_factor),
                    mode='linear',
                    align_corners=False
                ).squeeze(1)
            else:
                scaled_x = x
            
            # 通过提取器
            scale_feat = extractor(scaled_x)
            
            # 投影回标准维度
            if scale_feat.shape[-1] != self.embed_dim:
                scale_feat = F.adaptive_avg_pool1d(scale_feat.unsqueeze(1), self.embed_dim).squeeze(1)
            
            multi_scale_features.append(scale_feat)
        
        return multi_scale_features
    
    def forward(self, image_features, vit_intermediate_features=None):
        """
        前向传播
        
        Args:
            image_features: (B, embed_dim) 全局图像特征
            vit_intermediate_features: list of (B, N, embed_dim) 或 None
        
        Returns:
            enhanced_features: (B, embed_dim) 增强的多尺度特征
            multi_scale_features: list of (B, embed_dim) 各尺度特征
        """
        
        # ============ Step 1: 提取多尺度特征 ============
        if vit_intermediate_features is not None and len(vit_intermediate_features) > 0:
            # 使用ViT的中间特征
            multi_scale_feats = []
            
            for vit_feat in vit_intermediate_features[-self.num_scales:]:
                # 池化到单一向量
                pooled = vit_feat.mean(dim=1)  # (B, embed_dim)
                multi_scale_feats.append(pooled)
        else:
            # 使用自动提取的多尺度特征
            multi_scale_feats = self.extract_multiscale_features(image_features)
        
        # ============ Step 2: 通过增强适配器 ============
        enhanced_features = []
        
        for feat, adapter in zip(multi_scale_feats, self.enhancement_adapters):
            enhanced = adapter(feat)
            enhanced_features.append(enhanced)
        
        # ============ Step 3: 多尺度融合 ============
        fused_features = self.multi_scale_fusion(enhanced_features)
        
        # ============ Step 4: 金字塔融合 ============
        final_features = self.pyramid_fusion(enhanced_features, image_features)
        
        return {
            'enhanced_features': final_features,  # (B, embed_dim)
            'multi_scale_features': enhanced_features,  # list of (B, embed_dim)
            'fused_features': fused_features  # (B, embed_dim)
        }


class ScaleFeatureExtractor(nn.Module):
    """
    特定尺度的特征提取器
    """
    def __init__(self, embed_dim=768, scale_factor=1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale_factor = scale_factor
        
        # 特征提取网络
        self.feature_net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        
        # 尺度适配器
        if scale_factor == 0.5:
            output_dim = int(embed_dim * 0.5)
        elif scale_factor == 2.0:
            output_dim = int(embed_dim * 2)
        else:
            output_dim = embed_dim
        
        self.scale_adapter = nn.Linear(embed_dim, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, embed_dim)
        
        Returns:
            (B, output_dim)
        """
        # 特征提取
        feat = self.feature_net(x)
        
        # 尺度适配
        scaled_feat = self.scale_adapter(feat)
        
        return scaled_feat


class FeatureEnhancementAdapter(nn.Module):
    """
    特征增强适配器，统一各尺度特征维度
    """
    def __init__(self, embed_dim=768):
        super().__init__()
        
        self.adapter = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, embed_dim)
        
        Returns:
            (B, embed_dim)
        """
        return self.adapter(x)


class MultiScaleFusion(nn.Module):
    """
    多尺度特征融合
    """
    def __init__(self, embed_dim=768, num_scales=3):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_scales = num_scales
        
        # 学习各尺度的权重
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
        # 融合网络
        self.fusion_net = nn.Sequential(
            nn.Linear(embed_dim * num_scales, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )
    
    def forward(self, multi_scale_feats):
        """
        Args:
            multi_scale_feats: list of (B, embed_dim)
        
        Returns:
            fused: (B, embed_dim)
        """
        batch_size = multi_scale_feats[0].shape[0]
        
        # 加权融合
        weights = F.softmax(self.scale_weights, dim=0)
        weighted_feats = []
        
        for feat, weight in zip(multi_scale_feats, weights):
            weighted_feats.append(feat * weight)
        
        # 连接所有尺度特征
        concatenated = torch.cat(
            [feat for feat in multi_scale_feats],
            dim=-1
        )  # (B, embed_dim * num_scales)
        
        # 融合
        fused = self.fusion_net(concatenated)
        
        return fused


class PyramidFeatureFusion(nn.Module):
    """
    金字塔式特征融合（FPN风格）
    """
    def __init__(self, embed_dim=768, num_scales=3):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_scales = num_scales
        
        # 侧向连接（lateral connections）
        self.lateral_convs = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim)
            for _ in range(num_scales - 1)
        ])
        
        # 平滑化（smoothing）
        self.smooth_convs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU()
            )
            for _ in range(num_scales)
        ])
        
        # 最后的融合层
        self.final_fusion = nn.Sequential(
            nn.Linear(embed_dim * num_scales, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )
    
    def forward(self, multi_scale_feats, global_feat):
        """
        Args:
            multi_scale_feats: list of (B, embed_dim)
            global_feat: (B, embed_dim) 全局特征
        
        Returns:
            pyramid_feat: (B, embed_dim)
        """
        
        # 应用平滑卷积
        smoothed_feats = []
        for feat, smooth_conv in zip(multi_scale_feats, self.smooth_convs):
            smoothed = smooth_conv(feat)
            smoothed_feats.append(smoothed)
        
        # 侧向连接
        for i in range(len(self.lateral_convs)):
            smoothed_feats[i] = smoothed_feats[i] + self.lateral_convs[i](smoothed_feats[i+1])
        
        # 融合所有特征
        all_feats = smoothed_feats + [global_feat]
        concatenated = torch.cat(all_feats, dim=-1)
        
        pyramid_feat = self.final_fusion(concatenated)
        
        return pyramid_feat