import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveDefectLearning(nn.Module):
    """
    Lightweight Contrastive Learning for AIGC Defect Discrimination
    轻量级对比学习，专门学习AIGC缺陷的判别能力
    """
    
    def __init__(self, embed_dim=768, num_defect_types=4, projection_dim=128):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_defect_types = num_defect_types
        self.projection_dim = projection_dim
        
        # ============ 对比学习投影头 ============
        # 将高维特征投影到对比学习空间
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, projection_dim)
        )
        
        # ============ 缺陷分类器 ============
        # 分类AIGC的4种缺陷类型
        self.defect_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, num_defect_types)
        )
        
        # ============ 缺陷严重程度评估器 ============
        self.severity_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),  # 0-1之间的严重程度
            nn.Sigmoid()
        )
        
        # ============ 温度参数（对比学习的关键超参数） ============
        self.temperature = nn.Parameter(torch.tensor(0.07))
        
        # 缺陷类型的名称（用于理解）
        self.defect_names = [
            "no_defect",
            "coherence_problem",
            "completeness_issue",
            "other_structural"
        ]
    
    def compute_contrastive_loss_per_type(self, features, defect_labels):
        """
        计算每个缺陷类型的对比损失
        
        Args:
            features: (B, embed_dim) 输入特征
            defect_labels: (B,) 缺陷类型标签 [0, 1, 2, 3]
        
        Returns:
            contrastive_loss: 对比损失
            loss_per_type: 每个类型的损失
        """
        
        # 投影到对比空间
        projections = self.projection_head(features)  # (B, projection_dim)
        
        # 归一化
        projections_norm = F.normalize(projections, dim=-1)
        
        total_loss = 0.0
        loss_per_type = {}
        
        # 对每个缺陷类型计算对比损失
        for defect_type in range(self.num_defect_types):
            mask_positive = (defect_labels == defect_type)
            mask_negative = (defect_labels != defect_type)
            
            num_positive = mask_positive.sum().item()
            
            # 跳过样本数太少的类型
            if num_positive < 2:
                continue
            
            # 正对：相同缺陷类型的样本应该相近
            pos_indices = torch.where(mask_positive)[0]
            neg_indices = torch.where(mask_negative)[0]
            
            if len(neg_indices) == 0:
                continue
            
            # 计算相似度
            pos_projections = projections_norm[pos_indices]  # (num_pos, projection_dim)
            neg_projections = projections_norm[neg_indices]  # (num_neg, projection_dim)
            
            # 相似度矩阵
            sim_pos = torch.matmul(pos_projections, pos_projections.t()) / self.temperature  # (num_pos, num_pos)
            sim_neg = torch.matmul(pos_projections, neg_projections.t()) / self.temperature  # (num_pos, num_neg)
            
            # InfoNCE损失
            logits = torch.cat([sim_pos, sim_neg], dim=1)
            labels = torch.arange(len(pos_indices), device=features.device)
            
            # 对比损失应该使正对高相似度，负对低相似度
            type_loss = F.cross_entropy(logits, labels)
            
            loss_per_type[self.defect_names[defect_type]] = type_loss.item()
            total_loss += type_loss
        
        # 平均损失
        if len(loss_per_type) > 0:
            total_loss = total_loss / len(loss_per_type)
        
        return total_loss, loss_per_type
    
    def compute_full_contrastive_loss(self, features, defect_labels):
        """
        计算全局对比损失（所有样本）
        
        Args:
            features: (B, embed_dim)
            defect_labels: (B,)
        
        Returns:
            global_loss: 全局对比损失
        """
        
        projections = self.projection_head(features)
        projections_norm = F.normalize(projections, dim=-1)
        
        # 计算所有样本对之间的相似度
        similarity_matrix = torch.matmul(projections_norm, projections_norm.t()) / self.temperature
        
        # 创建标签矩阵：相同缺陷类型为正对
        label_matrix = (defect_labels.unsqueeze(0) == defect_labels.unsqueeze(1)).float()
        
        # 移除对角线（自己与自己不算）
        label_matrix = label_matrix - torch.eye(len(defect_labels), device=features.device)
        
        # 加权对比损失
        mask = label_matrix > 0
        
        # 正对和负对的损失
        pos_loss = -torch.log(torch.sigmoid(similarity_matrix) + 1e-8) * mask
        neg_loss = -torch.log(1 - torch.sigmoid(similarity_matrix) + 1e-8) * (1 - mask)
        
        loss = (pos_loss.sum() + neg_loss.sum()) / (mask.sum() + (1-mask).sum())
        
        return loss
    
    def forward(self, features, defect_labels=None, quality_scores=None):
        """
        前向传播
        
        Args:
            features: (B, embed_dim) 输入特征
            defect_labels: (B,) 缺陷类型标签 或 None
            quality_scores: (B, 1) 质量评分 或 None
        
        Returns:
            outputs: 包含各项预测和损失的字典
        """
        
        # ============ 缺陷分类 ============
        defect_logits = self.defect_classifier(features)  # (B, num_defect_types)
        defect_probs = F.softmax(defect_logits, dim=-1)
        
        # ============ 缺陷严重程度 ============
        severity_scores = self.severity_predictor(features)  # (B, 1)
        
        outputs = {
            'defect_logits': defect_logits,
            'defect_probs': defect_probs,
            'severity_scores': severity_scores,
            'contrastive_loss': None,
            'defect_loss': None,
            'severity_loss': None
        }
        
        # ============ 如果提供标签，计算损失 ============
        if defect_labels is not None:
            # 对比学习损失
            contrastive_loss_per_type, loss_per_type = self.compute_contrastive_loss_per_type(
                features, defect_labels
            )
            global_contrastive_loss = self.compute_full_contrastive_loss(features, defect_labels)
            
            outputs['contrastive_loss'] = 0.7 * contrastive_loss_per_type + 0.3 * global_contrastive_loss
            outputs['contrastive_loss_per_type'] = loss_per_type
            
            # 缺陷分类损失
            defect_loss = F.cross_entropy(defect_logits, defect_labels)
            outputs['defect_loss'] = defect_loss
            
            # 如果有质量评分，也可以计算严重程度的回归损失
            if quality_scores is not None:
                # 将质量评分转换为严重程度（反向：高质量=低严重度）
                severity_targets = 1.0 - (quality_scores / 10.0)
                severity_loss = F.mse_loss(severity_scores, severity_targets)
                outputs['severity_loss'] = severity_loss
        
        return outputs
    
    def get_defect_prediction(self, defect_probs):
        """
        获取主要缺陷类型
        
        Args:
            defect_probs: (B, num_defect_types)
        
        Returns:
            predicted_defects: list of str
        """
        predicted_indices = torch.argmax(defect_probs, dim=-1)
        predicted_defects = [self.defect_names[idx.item()] for idx in predicted_indices]
        return predicted_defects


class ContrastiveAugmentation:
    """
    为对比学习生成数据增强
    """
    def __init__(self):
        pass
    
    @staticmethod
    def mixup(features, labels, alpha=0.2):
        """
        Mixup增强
        """
        batch_size = features.shape[0]
        
        # 随机选择另一个样本
        index = torch.randperm(batch_size)
        
        # 生成混合权重
        lam = torch.distributions.Beta(alpha, alpha).sample([batch_size, 1])
        
        # Mixup
        mixed_features = lam * features + (1 - lam) * features[index]
        mixed_labels = labels  # 标签保持原样（或使用混合标签）
        
        return mixed_features, mixed_labels
    
    @staticmethod
    def add_noise(features, noise_std=0.01):
        """
        加入高斯噪声
        """
        noise = torch.randn_like(features) * noise_std
        return features + noise, features  # 返回噪声版本和干净版本