import torch
import time
import pandas as pd
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import Data_Brach as DB
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from Data_Brach import WindForecastDataset, build_static_graph, build_semantic_graph, build_wake_graph, load_data
from Physics_Brach import Phy_model

DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")

GRID_SHAPE = [10,20]
T_in = 12
T_out = 6
batch_size = 128
n_turbines = 134

class BranchProjection(nn.Module):
    def __init__(self, input_dim=1, latent_dim=16):
        super(BranchProjection, self).__init__()
        self.fc = nn.Linear(input_dim, latent_dim).to(DEVICE)
    def forward(self, x):
        x = x.to(DEVICE)
        return self.fc(x) 

class DecayTemporalContrastiveLoss(nn.Module):
    def __init__(self, tau=3, temp=0.1, lambda1=1.0, lambda2=0.8, neg_weight=0.4):
        super(DecayTemporalContrastiveLoss, self).__init__()
        self.tau = tau
        self.register_buffer('temp', torch.tensor(max(temp, 0.01)))
        self.register_buffer('neg_weight', torch.tensor(min(max(neg_weight, 0.0), 0.5)))
        self.register_parameter('log_lambda1', nn.Parameter(torch.log(torch.tensor(lambda1))))
        self.register_parameter('log_lambda2', nn.Parameter(torch.log(torch.tensor(lambda2))))
    
    @property
    def lambda1(self):
        return torch.exp(self.log_lambda1)
    
    @property
    def lambda2(self):
        return torch.exp(self.log_lambda2)
    
    def compute_weight_matrix(self, tau=None):
        if tau is None:
            tau = self.tau
        L = 2 * tau
        device = self.log_lambda1.device
        W = torch.zeros((tau, L), device=device)
        for t in range(tau):
            for j in range(L):
                diff = abs(t - j)
                if diff < tau:
                    W[t, j] = torch.exp(-self.lambda1 * diff)
                else:
                    j_mod = j if j < tau else j - tau
                    W[t, j] = torch.exp(-self.lambda2 * abs(t - j_mod))
       
        row_sums = W.sum(dim=1, keepdim=True)
        W = W / torch.clamp(row_sums, min=1e-10)
        return W
    
    def forward(self, proj1, proj2):
        eps = 1e-8
        fallback = torch.tensor(0.1, device=proj1.device)
        if torch.isnan(proj1).any():
            print("Warning: NaN values detected in inputs1!")
            return fallback
        if torch.isnan(proj2).any():
            print("Warning: NaN values detected in inputs2!")
            return fallback        
        device = proj1.device
        T, B, N, D = proj1.shape
        effective_tau = min(self.tau, T // 2)
        if effective_tau < self.tau:
            print(f"Warning: T={T} < 2*tau={2*self.tau}, adjusting tau to {effective_tau}")
        if effective_tau < 1:
            print("Warning: Sequence too short for contrastive learning")
            return fallback
        L = 2 * effective_tau
        proj1 = F.normalize(proj1, p=2, dim=-1)
        proj2 = F.normalize(proj2, p=2, dim=-1)
        
        z_avg = (proj1 + proj2) / 2.0  # [T, B, N, D]
        z_flat = z_avg.view(T, -1, D)  # [T, M, D], M = B*N
        
        try:
            W_mat = self.compute_weight_matrix(tau=effective_tau).to(device)
        except Exception as e:
            print(f"Error computing weight matrix: {e}")
            return fallback
        
        losses = []
        
        for start in range(min(T - L + 1, 10)):
            window = z_flat[start:start + L]  # [L, M, D]
            
            for t in range(effective_tau):
                anchor = window[t]  # [M, D]
                
                pos_idx = t + effective_tau 
                
                sims = []
                for j in range(L):
                    sim_j = F.cosine_similarity(anchor, window[j], dim=1)  # [M]
                    sims.append(sim_j)
                
                sims = torch.stack(sims, dim=1)  # [M, L]
                
                logits = sims / self.temp
                
                logits = torch.clamp(logits, min=-20.0, max=20.0)
                
                labels = torch.full((logits.shape[0],), pos_idx, 
                                    dtype=torch.long, device=device)
                loss_ce = F.cross_entropy(logits, labels)
                
                weight_correction = 0.0
                
                if t < W_mat.size(0):
                    weights = W_mat[t]  # [L]
                    
                    for j in range(L):
                        if j != pos_idx and j != t:  
                            if j < weights.size(0):
                                w_j = weights[j] * self.neg_weight
                                sim_j = sims[:, j].mean()
                                weight_correction += w_j * sim_j
                
                weight_correction = torch.clamp(weight_correction, max=loss_ce.item() * 0.5)
                
                final_loss = loss_ce + eps - weight_correction
                
                final_loss = torch.clamp(final_loss, min=eps)
                
                if not torch.isnan(final_loss) and not torch.isinf(final_loss):
                    losses.append(final_loss)
        
        if len(losses) > 0:
            avg_loss = torch.stack(losses).mean()
            
            if torch.isnan(avg_loss) or torch.isinf(avg_loss):
                return fallback
                
            return avg_loss
        else:
            print("Warning: No valid losses computed")
            return fallback

class DynamicFusion(nn.Module):
    def __init__(self, latent_dim=16, dropout=0.2):
        super(DynamicFusion, self).__init__()
        self.base_mlp = nn.Sequential( 
            nn.Linear(2 * latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 2)
        ).to(DEVICE)
        self.weight_net = nn.Sequential(
            nn.Linear(2 * latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1)
        ).to(DEVICE)
        self.bias_data = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=DEVICE))
        self.bias_physics = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fusion_temp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(self, proj1, proj2, bias_schedule_value):
        proj1 = proj1.to(DEVICE)
        proj2 = proj2.to(DEVICE)
        T, B, N, D = proj1.shape
        global_context = (proj1.mean(dim=0) + proj2.mean(dim=0) ) / 2.0  # (B, N, D)
        # print("global_context1.shape:",global_context.shape)
        global_context = global_context.mean(dim=1)  # (B, D)
        # print("global_context2.shape:",global_context.shape)
        global_context_exp = global_context.unsqueeze(0).unsqueeze(2).expand(T, B, N, D)
        # print("proj2.shape:",proj2.shape)
        # print("global_context_exp.shape:",global_context_exp.shape)
        w1 = self.weight_net(torch.cat([proj1, global_context_exp], dim=-1))  # (T, B, N, 1)
        w2 = self.weight_net(torch.cat([proj2, global_context_exp], dim=-1))  # (T, B, N, 1)

        cat = torch.cat([proj1, proj2], dim=-1)  # (T, B, N, 3*D)
        base_logits = self.base_mlp(cat)  # (T, B, N, 3)
        # print("base_logits[..., 0] + w1.squeeze(-1)",base_logits[..., 0] + w1.squeeze(-1))
        # print("base_logits[..., 1] + w2.squeeze(-1)",base_logits[..., 1] + w2.squeeze(-1))
        final_logits = torch.stack([
            base_logits[..., 0] + w1.squeeze(-1) + (self.bias_data + bias_schedule_value) ,
            base_logits[..., 1] + w2.squeeze(-1) + self.bias_physics ,
        ], dim=-1)  # (T, B, N, 3)
        # final_logits = self.layer_norm(final_logits)
        final_logits = final_logits / self.fusion_temp
        fusion_weights = F.softmax(final_logits, dim=-1)  # (T, B, N, 3)
        fused = fusion_weights[..., 0:1] * proj1 + fusion_weights[..., 1:2] * proj2 
        #print("fusion_weights.shape:",fusion_weights.shape)#torch.Size([6, 128, 134, 2])
        avg_weights = fusion_weights.mean(dim=(0,1,2))  # (3,)
        # print("avg_weights:",avg_weights)
        return fused, avg_weights
    
class GraphAttentionLayer(nn.Module): 
    def __init__(self, in_features, out_features, dropout=0.2, alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha).to(DEVICE)
        self.dropout = nn.Dropout(dropout).to(DEVICE)
        self.ln = nn.LayerNorm(out_features).to(DEVICE)
        if in_features != out_features:
            self.residual = nn.Linear(in_features, out_features, bias=False).to(DEVICE)
        else:
            self.residual = None
        self.feature_weight = nn.Parameter(torch.ones(in_features))
        if in_features > 2:
            with torch.no_grad():
                self.feature_weight[2] = 1.5

    def forward(self, h, adj):
        h = h.to(DEVICE)
        adj = adj.to(DEVICE)
        if h.dim() == 2:
            h = h.unsqueeze(0)  
            batch_mode = False
        else:
            batch_mode = True
        B, N, _ = h.shape
        h_weighted = h * self.feature_weight
        Wh = self.linear(h_weighted)
        Wh_i = Wh.unsqueeze(2).expand(B, N, N, self.out_features)
        Wh_j = Wh.unsqueeze(1).expand(B, N, N, self.out_features)
        Wh_cat = torch.cat([Wh_i, Wh_j], dim=-1)  
        scores = torch.matmul(Wh_cat, self.a)
        scores = scores.squeeze(-1)   
        scores = self.leakyrelu(scores)
        zero_vec = -9e15 * torch.ones_like(scores)
        alpha = torch.where(adj > 0, scores, zero_vec)
        alpha = F.softmax(alpha, dim=-1)
        alpha = self.dropout(alpha)
        h_prime = torch.bmm(alpha, Wh)
        if self.residual:
            res = self.residual(h)
        else:
            res = h
        out = self.ln(h_prime + res)
        if not batch_mode:
            out = out.squeeze(0)
        return out, alpha
    
class MultiGraphFusionModule(nn.Module):
    def __init__(self, latent_dim=16, out_dim=16, dropout=0.2, alpha=0.2):
        super(MultiGraphFusionModule, self).__init__()
        self.gat_static = GraphAttentionLayer(latent_dim, out_dim, dropout, alpha).to(DEVICE)
        self.gat_dynamic = GraphAttentionLayer(latent_dim, out_dim, dropout, alpha).to(DEVICE)
        self.gat_wake = GraphAttentionLayer(latent_dim, out_dim, dropout, alpha).to(DEVICE)
        self.fusion_fc = nn.Linear(latent_dim + out_dim, 1).to(DEVICE)
        self.wake_linear = nn.Linear(T_in, T_out)

    def forward(self, x, static_adj, dynamic_adj, wake_adj):
        x = x.to(DEVICE) 
        B, n, _ = static_adj.shape
        static_adj = static_adj.to(DEVICE) 
        dynamic_adj = dynamic_adj.to(DEVICE) 
        wake_adj = wake_adj.to(DEVICE)
        static_adj = static_adj.repeat(T_out,1,1) 
        dynamic_adj = dynamic_adj.repeat(T_out,1,1)
        wake_adj = wake_adj.permute(0, 2, 3, 1)
        wake_adj = self.wake_linear(wake_adj)  
        wake_adj = wake_adj.permute(0, 3, 1, 2)
        wake_adj = wake_adj.reshape(B*T_out,n,n)
        h_static, _ = self.gat_static(x, static_adj)
        h_dynamic, _ = self.gat_dynamic(x, dynamic_adj) 
        h_wake, _ = self.gat_wake(x, wake_adj)
        h_static_with_x = torch.cat([h_static, x], dim=-1)  
        h_dynamic_with_x = torch.cat([h_dynamic, x], dim=-1) 
        h_wake_with_x = torch.cat([h_wake, x], dim=-1)
        h_stack = torch.stack([h_static_with_x, h_dynamic_with_x, h_wake_with_x], dim=2)  # torch.Size([24, 134, 3, 32])
        attn_scores = self.fusion_fc(h_stack).squeeze(-1)  # (T*B, N, 3)
        weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)  # (T*B, N, 3, 1)
        fused = torch.sum(h_stack * weights, dim=2)  
        return fused
    
class DynamicsFusionModule(nn.Module):
    def __init__(self, data_model, phy_model, latent_dim=16, gcn_out=16, tau=4, lambda1=1.0, lambda2=0.8, lambda_pred=8, lambda_contrast=1):
        super(DynamicsFusionModule, self).__init__()
        self.proj = BranchProjection(input_dim=1, latent_dim=latent_dim).to(DEVICE)
        self.dynamic_fusion = DynamicFusion(latent_dim=latent_dim).to(DEVICE)
        self.out_fc = nn.Linear(gcn_out*2, 1).to(DEVICE)
        self.multi_graph_fusion = MultiGraphFusionModule(latent_dim=16, out_dim=16, dropout=0.2, alpha=0.2)
        self.temp_contrast_loss = DecayTemporalContrastiveLoss(tau=tau, temp=0.1, lambda1=lambda1, lambda2=lambda2, neg_weight=0.4 ).to(DEVICE)
        #self.lambda_pred = nn.Parameter(torch.tensor(0.5, dtype=torch.float32, device=DEVICE))
        self.lambda_contrast = 0.6 
        self.data_model = data_model.to(DEVICE)
        self.phys_model = phy_model.to(DEVICE)
        
    def forward(self, sample, loc_csv, scada_csv, steps, NX, NY, static_adj, dynamic_adj,wake_adj,wake_feats,bias_schedule_value,
                train_scaler = None ,coords = None,df = None,loc_df = None):
        pred1, data_gate_weight = self.data_model(sample, loc_csv, scada_csv, train_scaler, static_adj, dynamic_adj, wake_adj, wake_feats, coords, loc_df)
        pred1 = pred1.to(DEVICE)
        pred2 = self.phys_model(sample, df_scada = df, df_loc = loc_df , scaler = train_scaler).to(DEVICE) 
        proj1 = self.proj(pred1)  
        proj2 = self.proj(pred2)
        fused_latent, fusion_weights = self.dynamic_fusion(proj1, proj2,bias_schedule_value) 
        T, B, N, L = fused_latent.shape
        fused_flat = fused_latent.view(T * B, N, L)
        multi_graph_out = self.multi_graph_fusion(fused_flat, static_adj, dynamic_adj, wake_adj)
        contrast_loss = self.temp_contrast_loss(proj1, proj2)
        # print("Contrast loss:", contrast_loss.item())
        final_pred = self.out_fc(multi_graph_out)  # (24,134,1)
        final_pred = final_pred.view(T_out,batch_size,n_turbines,-1)
        final_pred = final_pred.permute(1, 0, 2, 3).squeeze(-1)
        final_pred = final_pred.to(DEVICE)
        sample['target'] = sample['target'].to(DEVICE)
        pred_loss = F.mse_loss(final_pred, sample['target'], reduction='mean')
        scale_factor = 0.5 * (pred_loss / (contrast_loss + 1e-8)) + 0.1  
        contrast_loss = contrast_loss * scale_factor
        total_loss = pred_loss + self.lambda_contrast * contrast_loss
        return final_pred, total_loss, fusion_weights, data_gate_weight

def get_bias_schedule(current_epoch, total_epochs, bias_max=0.3):
    return bias_max * (current_epoch / total_epochs)
