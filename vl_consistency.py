import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel, CLIPTextModel, CLIPTokenizer
import warnings
# 在开头添加
import os
warnings.filterwarnings('ignore')

# 设置镜像源（如果网络有问题）
os.environ['HF_ENDPOINT'] = 'https://huggingface.co'  # 或 'https://hf-mirror.com' 如果官方慢


class VisionLanguageConsistencyModule(nn.Module):
    """
    Vision-Language Consistency Guided Multi-Modal Prompt Learning
    基于CLIP的视觉-语言一致性引导
    """
    
    def __init__(self, embed_dim=768, text_dim=512, num_prompts=3):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.text_dim = text_dim
        self.num_prompts = num_prompts  # 3个提示：全局、连贯性、完整性
        
        # ============ 加载CLIP模型（可选，如果显存有限可以冻结） ============
        try:
            self.clip_vision_encoder = CLIPVisionModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
            self.clip_text_encoder = CLIPTextModel.from_pretrained(
                "openai/clip-model-base"
            )
            self.tokenizer = CLIPTokenizer.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
        except Exception as e:
            print(f"Warning: CLIP models not available: {e}")
            print("Using lightweight alternative...")
            self.clip_vision_encoder = None
            self.clip_text_encoder = None
        
        # 冻结CLIP权重（节省显存和计算）
        if self.clip_vision_encoder is not None:
            for param in self.clip_vision_encoder.parameters():
                param.requires_grad = False
        if self.clip_text_encoder is not None:
            for param in self.clip_text_encoder.parameters():
                param.requires_grad = False
        
        # ============ 可学习的视觉提示 ============
        # 为三个不同维度创建可学习的提示
        self.visual_prompts = nn.ParameterList([
            nn.Parameter(torch.randn(1, 50, 768) * 0.02)  # 初始化较小
            for _ in range(num_prompts)
        ])
        
        # ============ 可学习的文本提示 ============
        # 固定的语义提示文本
        self.prompt_texts = [
            "This image has global visual quality issues.",
            "This image has semantic coherence problems.",
            "This image lacks meaningful semantic content."
        ]
        
        # ============ 特征适配器 ============
        # 将CLIP特征(512维)适配到embed_dim(768维)
        self.clip_to_embed_adapter = nn.Sequential(
            nn.Linear(text_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # 视觉提示与图像特征的交互模块
        self.prompt_interaction = PromptInteractionModule(embed_dim)
        
        # 视觉-语言对齐模块
        self.vl_alignment = VLAlignmentModule(embed_dim, text_dim)
        
        # 温度参数（用于对比学习）
        self.temperature = nn.Parameter(torch.tensor(0.07))
    
    def extract_clip_text_features(self, prompt_type_idx):
        """
        提取CLIP文本特征
        
        Args:
            prompt_type_idx: 0-全局, 1-连贯性, 2-完整性
        
        Returns:
            text_features: (1, 512) 文本特征向量
        """
        if self.clip_text_encoder is None:
            # 如果CLIP不可用，返回随机向量（备选方案）
            return torch.randn(1, self.text_dim, device=next(self.parameters()).device)
        
        prompt_text = self.prompt_texts[prompt_type_idx]
        
        # 分词
        tokens = self.tokenizer(
            prompt_text, 
            padding=True, 
            return_tensors='pt',
            truncation=True
        )
        
        # 移到正确的设备
        tokens = {k: v.to(next(self.parameters()).device) for k, v in tokens.items()}
        
        # 提取文本特征
        with torch.no_grad():
            text_output = self.clip_text_encoder(**tokens)
            text_features = text_output.pooler_output  # (1, 512)
        
        return text_features
    
    def forward(self, image_features, semantic_feat_1, semantic_feat_2):
        """
        前向传播
        
        Args:
            image_features: (B, 50, 768) ViT patch特征
            semantic_feat_1: (B, 1, 4096) mPLUG-Owl2语义特征（内容完整性）
            semantic_feat_2: (B, 1, 4096) mPLUG-Owl2语义特征（连贯性）
        
        Returns:
            vl_enhanced_features: (B, 768) 融合的VL一致性特征
            losses: 字典，包含对齐损失
        """
        
        batch_size = image_features.shape[0]
        device = image_features.device
        
        # ============ Step 1: 使用可学习的提示增强图像特征 ============
        prompted_features = []
        
        for prompt_idx, visual_prompt in enumerate(self.visual_prompts):
            # 视觉提示与图像特征的交互
            prompted_feat = self.prompt_interaction(
                image_features,
                visual_prompt.expand(batch_size, -1, -1)
            )  # (B, 50, 768)
            
            prompted_features.append(prompted_feat)
        
        # ============ Step 2: 提取文本特征 ============
        text_features_list = []
        
        for prompt_idx in range(self.num_prompts):
            text_feat = self.extract_clip_text_features(prompt_idx)  # (1, 512)
            text_feat = text_feat.expand(batch_size, -1)  # (B, 512)
            
            # 适配到embed_dim
            text_feat_adapted = self.clip_to_embed_adapter(text_feat)  # (B, 768)
            text_features_list.append(text_feat_adapted)
        
        # ============ Step 3: 计算视觉-语言对齐损失 ============
        vl_losses = []
        aligned_features = []
        
        for vis_feat, text_feat in zip(prompted_features, text_features_list):
            # 池化到向量
            vis_feat_pooled = vis_feat.mean(dim=1)  # (B, 768)
            
            # 计算对齐损失（InfoNCE）
            aligned_feat, loss = self.vl_alignment(vis_feat_pooled, text_feat)
            
            vl_losses.append(loss)
            aligned_features.append(aligned_feat)
        
        # ============ Step 4: 融合所有提示的特征 ============
        # 加权平均三个维度的特征
        fused_vl_feature = torch.stack(aligned_features, dim=0).mean(dim=0)  # (B, 768)
        
        # 与mPLUG-Owl2特征融合
        # 缩放mPLUG特征到相同维度
        semantic_feat_1_squeezed = semantic_feat_1.squeeze(1)  # (B, 4096)
        semantic_feat_2_squeezed = semantic_feat_2.squeeze(1)  # (B, 4096)
        
        # 简单的投影和融合
        semantic_proj_1 = torch.mean(semantic_feat_1_squeezed.reshape(batch_size, -1, 16), dim=-1)  # (B, 256)
        semantic_proj_2 = torch.mean(semantic_feat_2_squeezed.reshape(batch_size, -1, 16), dim=-1)  # (B, 256)
        
        # 最终融合
        final_vl_feature = torch.cat([
            fused_vl_feature,
            semantic_proj_1,
            semantic_proj_2
        ], dim=-1)  # (B, 768+256+256)
        
        # 归一化到embed_dim
        final_vl_feature = nn.Linear(768+256+256, 768).to(device)(final_vl_feature)
        
        return {
            'vl_features': final_vl_feature,  # (B, 768)
            'vl_loss': sum(vl_losses) / len(vl_losses),
            'prompted_features': prompted_features,
            'aligned_features': aligned_features
        }


class PromptInteractionModule(nn.Module):
    """
    视觉提示与图像特征的交互模块
    """
    def __init__(self, embed_dim=768):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 多头注意力：提示与图像特征交互
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # 前向网络
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )
    
    def forward(self, image_features, visual_prompt):
        """
        Args:
            image_features: (B, N, embed_dim)
            visual_prompt: (B, P, embed_dim)
        
        Returns:
            prompted_features: (B, N, embed_dim)
        """
        # 注意力交互
        attn_output, _ = self.attention(
            visual_prompt,  # query
            image_features,  # key and value
            image_features
        )
        
        # 残差连接和归一化
        x = self.norm1(visual_prompt + attn_output)
        
        # MLP
        mlp_output = self.mlp(x)
        x = self.norm2(x + mlp_output)
        
        # 将提示特征投影回原始图像特征维度
        # 通过学习的加权和融合
        blended = image_features + 0.3 * x.mean(dim=1, keepdim=True)
        
        return blended


class VLAlignmentModule(nn.Module):
    """
    视觉-语言对齐模块，确保视觉和语言特征的一致性
    """
    def __init__(self, embed_dim=768, text_dim=512):
        super().__init__()
        self.embed_dim = embed_dim
        self.temperature = 0.07
        
        # 投影层：使得视觉和语言特征在相同空间
        self.vision_proj = nn.Linear(embed_dim, embed_dim)
        self.text_proj = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, vision_feat, text_feat):
        """
        计算视觉-语言对齐损失并返回对齐后的特征
        
        Args:
            vision_feat: (B, embed_dim) 视觉特征
            text_feat: (B, embed_dim) 文本特征
        
        Returns:
            aligned_feat: (B, embed_dim) 对齐后的特征
            loss: 对齐损失
        """
        # 投影到对齐空间
        vision_proj = self.vision_proj(vision_feat)  # (B, embed_dim)
        text_proj = self.text_proj(text_feat)  # (B, embed_dim)
        
        # 归一化
        vision_proj_norm = F.normalize(vision_proj, dim=-1)
        text_proj_norm = F.normalize(text_proj, dim=-1)
        
        # 计算相似度矩阵
        similarity = torch.matmul(vision_proj_norm, text_proj_norm.t()) / self.temperature
        
        # 对比损失（让正对接近，负对远离）
        batch_size = vision_proj.shape[0]
        labels = torch.arange(batch_size, device=vision_proj.device)
        
        # 双向对比损失
        loss_v2t = F.cross_entropy(similarity, labels)
        loss_t2v = F.cross_entropy(similarity.t(), labels)
        loss = (loss_v2t + loss_t2v) / 2
        
        # 对齐特征（融合视觉和语言）
        aligned_feat = 0.5 * vision_proj + 0.5 * text_proj
        
        return aligned_feat, loss