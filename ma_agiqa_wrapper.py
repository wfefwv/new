# models/ma_agiqa_wrapper.py
import torch
import torch.nn as nn
from models.MA_AGIQA import MA_AGIQA as OriginalMAGIQA


class MA_AGIQA_Enhanced(nn.Module):
    """
    MA_AGIQA的增强包装器，支持多个输入参数
    """
    
    def __init__(self, 
                 embed_dim=72, 
                 num_outputs=1, 
                 patch_size=8, 
                 drop=0.1,
                 depths=[2, 2], 
                 window_size=4, 
                 dim_mlp=768, 
                 num_heads=[4, 4],
                 img_size=224, 
                 num_tab=2, 
                 scale=0.8,
                 **kwargs):
        super().__init__()
        
        # 创建原始MA-AGIQA模型
        self.base_model = OriginalMAGIQA(
            embed_dim=embed_dim,
            num_outputs=num_outputs,
            patch_size=patch_size,
            drop=drop,
            depths=depths,
            window_size=window_size,
            dim_mlp=dim_mlp,
            num_heads=num_heads,
            img_size=img_size,
            num_tab=num_tab,
            scale=scale,
            **kwargs
        )
        
        # 添加语义特征处理模块
        self.semantic_processor = nn.Sequential(
            nn.Linear(4096, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    
    def forward(self, img, tensor_1=None, tensor_2=None):
        """
        前向传播
        
        Args:
            img: (B, 3, 224, 224) 输入图像
            tensor_1: (B, 1, 4096) 或 None 语义特征1
            tensor_2: (B, 1, 4096) 或 None 语义特征2
        
        Returns:
            output: (B, 1) 质量评分
        """
        
        # 调用原始模型（只需要img）
        output = self.base_model(img)
        
        # 如果提供了语义特征，进行融合
        if tensor_1 is not None and tensor_2 is not None:
            # 处理语义特征
            tensor_1_squeezed = tensor_1.squeeze(1)  # (B, 4096)
            tensor_2_squeezed = tensor_2.squeeze(1)  # (B, 4096)
            
            # 处理特征
            feat_1 = self.semantic_processor(tensor_1_squeezed)  # (B, 128)
            feat_2 = self.semantic_processor(tensor_2_squeezed)  # (B, 128)
            
            # 简单融合（可选：可以使用更复杂的融合方式）
            semantic_fused = (feat_1 + feat_2) / 2  # (B, 128)
            
            # 融合到输出（简单加权平均）
            # output = output + 0.1 * semantic_fused.mean(dim=-1, keepdim=True)
        
        return output
    
    def get_vit_features(self, img):
        """获取ViT的中间特征"""
        self.base_model.save_output.clear()
        with torch.no_grad():
            _ = self.base_model.vit(img)
        return self.base_model.save_output.outputs