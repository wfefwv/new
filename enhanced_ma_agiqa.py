# models/enhanced_ma_agiqa.py（完整修正版）
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.vision_transformer import Block

# 导入三个创新模块
from models.enhancements.vl_consistency import VisionLanguageConsistencyModule
from models.enhancements.diffusion_enhancement import DiffusionMultiScaleEnhancer
from models.enhancements.contrastive_learning import ContrastiveDefectLearning
from models.MA_AGIQA import MA_AGIQA, SaveOutput


class EnhancedMAGIQA(nn.Module):
    """
    融合三大创新的超强AGIQA模型
    
    创新1：Vision-Language Consistency Guided Multi-Modal Prompt Learning
    创新2：Diffusion-Based Multi-Scale Feature Enhancement
    创新3：Lightweight Contrastive Learning for AIGC Defect Discrimination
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
                 enable_vl_consistency=True,
                 enable_diffusion_enhancement=True,
                 enable_contrastive_learning=True,
                 **kwargs):
        
        super().__init__()
        
        self.embed_dim = embed_dim
        self.enable_vl_consistency = enable_vl_consistency
        self.enable_diffusion_enhancement = enable_diffusion_enhancement
        self.enable_contrastive_learning = enable_contrastive_learning
        
        print("\n" + "="*80)
        print("Initializing Enhanced AGIQA Model")
        print("="*80)
        
        # ============ 基础MA-AGIQA主干 ============
        print("\n[1/7] Loading base MA-AGIQA model...")
        self.base_ma_agiqa = MA_AGIQA(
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
        print("✓ Base MA-AGIQA loaded successfully")
        
        # ============ 创新1：视觉-语言一致性模块 ============
        print("[2/7] Loading VL Consistency module...")
        if enable_vl_consistency:
            try:
                self.vl_consistency = VisionLanguageConsistencyModule(
                    embed_dim=embed_dim,
                    text_dim=512,
                    num_prompts=3
                )
                print("✓ VL Consistency module loaded successfully")
            except Exception as e:
                print(f"⚠ Warning: VL Consistency module failed to load: {e}")
                self.vl_consistency = None
                self.enable_vl_consistency = False
        
        # ============ 创新2：扩散多尺度增强模块 ============
        print("[3/7] Loading Diffusion enhancement module...")
        if enable_diffusion_enhancement:
            try:
                self.diffusion_enhancer = DiffusionMultiScaleEnhancer(
                    embed_dim=embed_dim,
                    num_scales=3
                )
                print("✓ Diffusion enhancement module loaded successfully")
            except Exception as e:
                print(f"⚠ Warning: Diffusion enhancement module failed to load: {e}")
                self.diffusion_enhancer = None
                self.enable_diffusion_enhancement = False
        
        # ============ 创新3：对比学习模块 ============
        print("[4/7] Loading Contrastive learning module...")
        if enable_contrastive_learning:
            try:
                self.contrastive_learning = ContrastiveDefectLearning(
                    embed_dim=embed_dim,
                    num_defect_types=4,
                    projection_dim=128
                )
                print("✓ Contrastive learning module loaded successfully")
            except Exception as e:
                print(f"⚠ Warning: Contrastive learning module failed to load: {e}")
                self.contrastive_learning = None
                self.enable_contrastive_learning = False
        
        # ============ 特征融合网络 ============
        print("[5/7] Building feature fusion network...")
        # 计算融合输入维度
        fusion_input_dim = embed_dim
        if enable_vl_consistency and self.vl_consistency is not None:
            fusion_input_dim += embed_dim
        if enable_diffusion_enhancement and self.diffusion_enhancer is not None:
            fusion_input_dim += embed_dim
        
        self.feature_fusion_net = nn.Sequential(
            nn.Linear(fusion_input_dim, embed_dim * 2),
            nn.BatchNorm1d(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        print(f"✓ Feature fusion network built (input_dim={fusion_input_dim}, output_dim={embed_dim})")
        
        # ============ 最终质量预测头 ============
        print("[6/7] Building quality prediction head...")
        self.quality_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_outputs)
        )
        print("✓ Quality prediction head built")
        
        # ============ ViT特征提取器（获取中间特征） ============
        print("[7/7] Registering ViT hooks...")
        self.vit = timm.create_model('vit_base_patch8_224', pretrained=True)
        self.save_output = SaveOutput()
        self.hook_handles = []
        
        # 正确方式：在nn.Module上注册hook
        for layer in self.vit.modules():
            if isinstance(layer, Block):
                handle = layer.register_forward_hook(self.save_output)
                self.hook_handles.append(handle)
        
        print(f"✓ Registered {len(self.hook_handles)} forward hooks for ViT blocks")
        print("="*80 + "\n")
    
    def forward_with_intermediates(self, img, tensor_1, tensor_2):
        """
        获取ViT的中间特征和最终输出
        
        Args:
            img: (B, 3, 224, 224)
            tensor_1: (B, 1, 4096) 语义特征1
            tensor_2: (B, 1, 4096) 语义特征2
        
        Returns:
            base_output: (B, 1) 基础质量评分
            vit_intermediate_features: list of (B, N, 768)
        """
        
        # 获取ViT中间特征
        self.save_output.clear()
        
        # 重要：必须调用模块而非forward方法，这样hooks才会触发
        with torch.no_grad():
            _ = self.vit(img)
        
        vit_intermediate_features = self.save_output.outputs
        
        # 获取基础MA-AGIQA输出
        # ✅ 关键修复：必须正确传递tensor_1和tensor_2
        base_output = self.base_ma_agiqa(img, tensor_1=tensor_1, tensor_2=tensor_2)
        
        return base_output, vit_intermediate_features
    
    def forward(self, img, tensor_1, tensor_2, defect_labels=None, return_all_features=False):
        """
        前向传播：融合三大创新
        
        Args:
            img: (B, 3, 224, 224) 输入图像
            tensor_1: (B, 1, 4096) 语义特征1（内容完整性）
            tensor_2: (B, 1, 4096) 语义特征2（连贯性）
            defect_labels: (B,) 缺陷类型标签 或 None（仅训练时使用）
            return_all_features: bool 是否返回所有中间特征
        
        Returns:
            outputs: 字典，包含质量评分和各项损失
        """
        
        batch_size = img.shape[0]
        device = img.device
        
        # ============ Step 1: 基础MA-AGIQA前向传播 ============
        # ✅ 关键修复：正确传递语义特征
        base_quality = self.base_ma_agiqa(img, tensor_1=tensor_1, tensor_2=tensor_2)
        
        # 获取中间特征用于其他模块
        base_features, vit_intermediate = self.forward_with_intermediates(img, tensor_1, tensor_2)
        
        # 将base_quality转换为特征向量（用于融合）
        base_quality_squeezed = base_quality.squeeze(-1) if base_quality.dim() > 1 else base_quality
        
        # ============ Step 2: 创新1 - 视觉-语言一致性 ============
        vl_outputs = None
        vl_features = None
        vl_loss = torch.tensor(0.0, device=device)
        
        if self.enable_vl_consistency and self.vl_consistency is not None:
            try:
                # 使用ViT最后层特征
                if len(vit_intermediate) > 0:
                    vit_final_features = vit_intermediate[-1]  # (B, N, embed_dim)
                else:
                    vit_final_features = None
                
                vl_outputs = self.vl_consistency(vit_final_features, tensor_1, tensor_2)
                vl_features = vl_outputs['vl_features']  # (B, 768)
                vl_loss = vl_outputs['vl_loss']
            except Exception as e:
                print(f"⚠ Error in VL consistency forward: {e}")
                vl_loss = torch.tensor(0.0, device=device)
        
        # ============ Step 3: 创新2 - 扩散多尺度增强 ============
        diff_outputs = None
        diff_features = None
        
        if self.enable_diffusion_enhancement and self.diffusion_enhancer is not None:
            try:
                diff_outputs = self.diffusion_enhancer(
                    base_quality_squeezed.unsqueeze(-1) if base_quality_squeezed.dim() == 1 
                    else base_quality_squeezed,
                    vit_intermediate if len(vit_intermediate) > 0 else None
                )
                diff_features = diff_outputs['enhanced_features']  # (B, 768)
            except Exception as e:
                print(f"⚠ Error in diffusion enhancement forward: {e}")
                diff_features = None
        
        # ============ Step 4: 创新3 - 对比学习 ============
        contrastive_outputs = None
        contrastive_loss = torch.tensor(0.0, device=device)
        defect_loss = torch.tensor(0.0, device=device)
        
        if self.enable_contrastive_learning and self.contrastive_learning is not None:
            try:
                # 创建与base_quality相同batch size的特征
                contrast_feat = base_quality_squeezed.unsqueeze(-1).repeat(1, self.embed_dim) if self.embed_dim > 1 else base_quality_squeezed.unsqueeze(-1)
                
                contrastive_outputs = self.contrastive_learning(
                    contrast_feat,
                    defect_labels=defect_labels,
                    quality_scores=base_quality
                )
                
                if defect_labels is not None:
                    contrastive_loss = contrastive_outputs.get('contrastive_loss', torch.tensor(0.0, device=device))
                    defect_loss = contrastive_outputs.get('defect_loss', torch.tensor(0.0, device=device))
            except Exception as e:
                print(f"⚠ Error in contrastive learning forward: {e}")
                contrastive_loss = torch.tensor(0.0, device=device)
        
        # ============ Step 5: 特征融合 ============
        # 收集所有特征
        all_features = []
        
        # 基础特征
        base_feat = base_quality_squeezed.unsqueeze(-1).repeat(1, self.embed_dim) if self.embed_dim > 1 else base_quality_squeezed.unsqueeze(-1)
        all_features.append(base_feat)
        
        if self.enable_vl_consistency and vl_features is not None:
            all_features.append(vl_features)
        
        if self.enable_diffusion_enhancement and diff_features is not None:
            all_features.append(diff_features)
        
        # 连接特征
        if len(all_features) > 1:
            concatenated_features = torch.cat(all_features, dim=-1)
        else:
            concatenated_features = all_features[0]
        
        # 确保concatenated_features维度匹配
        expected_dim = self.feature_fusion_net[0].in_features
        if concatenated_features.shape[-1] != expected_dim:
            # 做一个简单的投影
            proj = nn.Linear(concatenated_features.shape[-1], expected_dim).to(device)
            concatenated_features = proj(concatenated_features)
        
        # 融合
        fused_features = self.feature_fusion_net(concatenated_features)
        
        # ============ Step 6: 最终质量预测 ============
        final_quality = self.quality_head(fused_features)
        
        # ============ 加权融合多个预测 ============
        ensemble_quality = 0.4 * base_quality + 0.6 * final_quality
        
        # ============ 编译输出 ============
        outputs = {
            'quality': ensemble_quality,
            'base_quality': base_quality,
            'final_quality': final_quality,
            'fused_features': fused_features,
        }
        
        # 添加来自各创新模块的输出
        if vl_outputs is not None:
            outputs['vl_outputs'] = vl_outputs
            outputs['vl_loss'] = vl_loss
        
        if diff_outputs is not None:
            outputs['diff_outputs'] = diff_outputs
        
        if contrastive_outputs is not None:
            outputs['contrastive_outputs'] = contrastive_outputs
            if isinstance(contrastive_loss, torch.Tensor):
                outputs['contrastive_loss'] = contrastive_loss
            if isinstance(defect_loss, torch.Tensor):
                outputs['defect_loss'] = defect_loss
        
        # 计算总损失
        total_loss = torch.tensor(0.0, device=device)
        loss_components = {}
        
        if isinstance(vl_loss, torch.Tensor) and vl_loss.item() > 0:
            total_loss = total_loss + 0.2 * vl_loss
            loss_components['vl_loss'] = 0.2 * vl_loss
        
        if isinstance(contrastive_loss, torch.Tensor) and contrastive_loss.item() > 0:
            total_loss = total_loss + 0.2 * contrastive_loss
            loss_components['contrastive_loss'] = 0.2 * contrastive_loss
        
        if isinstance(defect_loss, torch.Tensor) and defect_loss.item() > 0:
            total_loss = total_loss + 0.1 * defect_loss
            loss_components['defect_loss'] = 0.1 * defect_loss
        
        outputs['total_loss'] = total_loss
        outputs['loss_components'] = loss_components
        
        if return_all_features:
            outputs['vl_features'] = vl_features
            outputs['diff_features'] = diff_features
        
        return outputs
    
    def __del__(self):
        """析构函数：清理hooks"""
        if hasattr(self, 'hook_handles'):
            for handle in self.hook_handles:
                try:
                    handle.remove()
                except:
                    pass