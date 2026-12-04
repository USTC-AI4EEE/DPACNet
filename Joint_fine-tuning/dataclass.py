import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.amp as amp
from sklearn.preprocessing import StandardScaler
from Wind_Speed_Evolution.DynamicsFusion import DynamicsFusionModule
from Wind_Power_Estimator.train import DynamicFusionModel

T_in = 12
T_out = 6
n_turbines = 134  
GRID_SHAPE = [10,20]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loc_csv = ""
scada_csv = ""

def load_data(loc_path, scada_path):
    df_loc = pd.read_csv(loc_path)
    df_scada = pd.read_csv(scada_path)
    df_scada['Tmstamp'] = pd.to_datetime(df_scada['Tmstamp'],format="%Y-%m-%d %H:%M:%S",errors='raise')
    df_scada.sort_values(by=['Tmstamp', 'TurbID'], inplace=True)
    turb_ids = df_loc['TurbID'].unique().tolist()
    coords = torch.tensor(df_loc[['x', 'y', 'Ele']].values, dtype=torch.float32, device=DEVICE)
    return df_loc, df_scada, coords

class WindForecastDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, T_in, T_out, scaler=None):
        df = pd.read_csv(csv_path)
        df['Tmstamp'] = pd.to_datetime(df['Tmstamp'], format="%Y-%m-%d %H:%M:%S")
        df.sort_values(by=['Tmstamp', 'TurbID'], inplace=True)
        self.df = df
        self.T_in = T_in
        self.T_out = T_out
        self.timestamps = np.sort(df['Tmstamp'].unique())
        self.num_samples = len(self.timestamps) - (T_in + T_out) + 1
        self.data_by_ts = {ts: group for ts, group in df.groupby('Tmstamp')}

        all_scada_feats = torch.tensor(df.iloc[:, 2:21].values, dtype=torch.float32)
        if scaler is None:
            self.scaler = StandardScaler()
            all_scada_feats = all_scada_feats.cpu().numpy()
            self.scaler.fit(all_scada_feats)
        else:
            self.scaler = scaler
        self.global_mean = torch.tensor(self.scaler.mean_, dtype=torch.float32)
        self.global_std = torch.tensor(self.scaler.scale_, dtype=torch.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        ts_input = self.timestamps[idx: idx + self.T_in]
        ts_target = self.timestamps[idx + self.T_in: idx + self.T_in + self.T_out]

        input_groups = [self.data_by_ts[pd.Timestamp(ts)].sort_values('TurbID') for ts in ts_input]
        
        scada_feats_list = [group.iloc[:, 2:21].values for group in input_groups]
        scada_feats_np = np.stack(scada_feats_list, axis=0)  # (T_in, n_turbines, 19)
        T_in_, n_turbines, feat_dim = scada_feats_np.shape
        
        scada_feats_np_2d = np.ascontiguousarray(scada_feats_np.reshape(-1, feat_dim))
        scada_feats_np_norm = self.scaler.transform(scada_feats_np_2d)
        scada_feats_np_norm = np.ascontiguousarray(scada_feats_np_norm.reshape(T_in_, n_turbines, feat_dim))
        scada_feats_normalized = torch.tensor(scada_feats_np_norm, dtype=torch.float32)
        scada_feats_normalized2 = torch.cat([scada_feats_normalized[:, :, :15],
                                            scada_feats_normalized[:, :, 16:]], dim=-1)

        labels_list = [group.iloc[:, -1].values.astype(np.int64) for group in input_groups]
        labels_batch = torch.tensor(np.stack(labels_list, axis=0), dtype=torch.long)

        historical_power_list = [group.iloc[:, 2:21].values[:, 15] for group in input_groups]
        historical_power_batch = torch.tensor(np.stack(historical_power_list, axis=0), dtype=torch.float32)
        historical_power_normalized_batch = (historical_power_batch - self.global_mean[15]) / (self.global_std[15] + 1e-6)

        turb_ids_list = [group['TurbID'].values.astype(np.int64) - 1 for group in input_groups]
        turb_ids_batch = torch.tensor(np.stack(turb_ids_list, axis=0), dtype=torch.long)

        hours = torch.tensor([pd.Timestamp(ts).hour for ts in ts_input], dtype=torch.float32)
        weekdays = torch.tensor([pd.Timestamp(ts).weekday() for ts in ts_input], dtype=torch.float32)
        hour_norms = (hours / 24.0) * 2 * torch.pi
        weekday_norms = (weekdays / 7.0) * 2 * torch.pi
        
        time_embed = torch.stack([torch.sin(hour_norms), torch.cos(hour_norms),
                                  torch.sin(weekday_norms), torch.cos(weekday_norms)], dim=-1)  # (T_in, 4)
        time_embeds_batch = time_embed.unsqueeze(1).repeat(1, n_turbines, 1)  # (T_in, n_turbines, 4)

        input_feats_batch = torch.cat([scada_feats_normalized, time_embeds_batch], dim=-1)
        input_feats_batch2 = torch.cat([scada_feats_normalized2, time_embeds_batch], dim=-1)

        target_groups = [self.data_by_ts[pd.Timestamp(ts)].sort_values('TurbID') for ts in ts_target]

        target_list1 = [group.iloc[:, 2:21].values[:, 0] for group in target_groups]  
        target_np1 = np.stack(target_list1, axis=0)  # (T_out, n_turbines)
        target_batch1 = torch.tensor(target_np1, dtype=torch.float32)
        target_normalized_batch1 = (target_batch1 - self.global_mean[0]) / (self.global_std[0] + 1e-6)

        target_list2 = [group.iloc[:, 2:21].values[:, 15] for group in target_groups]  
        target_np2 = np.stack(target_list2, axis=0)  # (T_out, n_turbines)
        target_batch2 = torch.tensor(target_np2, dtype=torch.float32)
        target_normalized_batch2 = (target_batch2 - self.global_mean[15]) / (self.global_std[15] + 1e-6)

        future_wind_list = [group.iloc[:, 2:21].values[:, 0] for group in target_groups]  
        future_wind_np = np.stack(future_wind_list, axis=0)  # (T_out, n_turbines)
        future_wind_batch = torch.tensor(future_wind_np, dtype=torch.float32)
        future_wind_normalized_batch = (future_wind_batch - self.global_mean[0]) / (self.global_std[0] + 1e-6)

        labels_target_list = [group.iloc[:, -1].values.astype(np.int64) for group in target_groups]
        labels_target_batch = torch.tensor(np.stack(labels_target_list, axis=0), dtype=torch.long)

        ts_inputd = [str(pd.Timestamp(ts)) for ts in ts_input]
        ts_inputp = [pd.Timestamp(ts) for ts in ts_input]
        ts_target_str = [str(pd.Timestamp(ts)) for ts in ts_target]

        sample = {
            'input_feats': input_feats_batch,       # (T_in, n_turbines, 23) 
            'input_feats2': input_feats_batch2,     # (T_in, n_turbines, 22) 
            'turb_ids': turb_ids_batch,             # (T_in, n_turbines)
            'labels': labels_batch,                 # (T_in, n_turbines)
            'target1': target_normalized_batch1,
            'target2': target_normalized_batch2,      # (T_out, n_turbines)    
            'input_tsd': ts_inputd,
            'input_tsp': str(ts_inputp),
            'historical_power': historical_power_normalized_batch,  
            'future_wind_speed': future_wind_normalized_batch,
            'labels_target':labels_target_batch,
            'target_timestamps': ts_target_str
        }        
        return sample

def pc_grad_update(model, loss_task1, loss_task2, optimizer,
                   max_norm=1.0, gradnorm_alpha=0.5,
                   lambda_task1=1.0, lambda_task2=1.0):

    eps = 1e-6  

    params = [p for p in model.parameters() if p.requires_grad]
    
    grads_task1 = torch.autograd.grad(loss_task1, params, retain_graph=True, allow_unused=True)
    grads_task2 = torch.autograd.grad(loss_task2, params, retain_graph=False, allow_unused=True)
    
    norm1_sq = sum([(g.norm(2)**2).item() for g in grads_task1 if g is not None])
    norm2_sq = sum([(g.norm(2)**2).item() for g in grads_task2 if g is not None])
    g_norm1 = norm1_sq ** 0.5
    g_norm2 = norm2_sq ** 0.5

    normalized_loss1 = lambda_task1 * loss_task1.item()
    normalized_loss2 = lambda_task2 * loss_task2.item()
    
    w1_raw = (1.0 / (g_norm1 + eps)) * (normalized_loss1 ** gradnorm_alpha)
    w2_raw = (1.0 / (g_norm2 + eps)) * (normalized_loss2 ** gradnorm_alpha)
    total_w = w1_raw + w2_raw
    weight_task1 = w1_raw / total_w
    weight_task2 = w2_raw / total_w

    new_grads = []
    for g1, g2 in zip(grads_task1, grads_task2):
        if g1 is None and g2 is None:
            new_grads.append(None)
        elif g1 is None:
            new_grads.append(g2)
        elif g2 is None:
            new_grads.append(g1)
        else:
            g1_flat = g1.view(-1).contiguous()
            g2_flat = g2.view(-1).contiguous()
            dot_product = torch.dot(g1_flat, g2_flat)
            
            if dot_product < 0:
                g2 = g2 - (dot_product / (torch.sum(g1_flat * g1_flat) + eps)) * g1
            
            combined_grad = weight_task1 * g1 + weight_task2 * g2
            new_grads.append(combined_grad)
    
    for p, new_grad in zip(params, new_grads):
        p.grad = new_grad.detach().clone() if new_grad is not None else None

    if max_norm is not None:
        nn.utils.clip_grad_norm_(params, max_norm)
    
    optimizer.step()

class Wind_Power_Model(nn.Module):
    def __init__(self,data_model1,phy_model,data_model2):
        super().__init__()
        self.fusion_model1 = DynamicsFusionModule(data_model = data_model1, phy_model = phy_model, 
                                           latent_dim=16, gcn_out=16,tau=3, lambda1=1.0, lambda2=0.8,
                                           lambda_pred=10, lambda_contrast=0.1).to(DEVICE)

        self.fusion_model2 = DynamicFusionModel(data_model2).to(DEVICE)

    def forward(self,sample,static_adj,dynamic_adj,bias_schedule_value,scaler,df_scada,df_loc,coords,global_mean,global_std,count,frozed ,wake_adj, wake_feats):

        future_wind, loss1, fusion_weights1, data_gate_weight = self.fusion_model1(sample, loc_csv, scada_csv, T_out, 
                                                            GRID_SHAPE[0], GRID_SHAPE[1], static_adj, 
                                                            dynamic_adj, bias_schedule_value, train_scaler = scaler,
                                                            coords = coords,df = df_scada,loc_df = df_loc, wake_adj = wake_adj , wake_feats = wake_feats)

        if frozed :
            future_wind = future_wind.detach().contiguous()

        
        final_pred, data_pred, physical_pred, betz_limit, lambda_physical, lambda_b, lambda_v, lambda_data, lambda_phy = self.fusion_model2(
            sample['input_feats2'], 
            sample['historical_power'], 
            future_wind, 
            sample['turb_ids'], 
            sample['labels'], 
            global_mean, 
            global_std,
            df_loc)
  
        loss2 = F.mse_loss(final_pred, sample['target2'], reduction='mean')

        total_loss = loss1 + loss2
        
        return total_loss, loss1, loss2 , fusion_weights1, lambda_physical, lambda_b, lambda_v, lambda_data, lambda_phy, future_wind, final_pred, data_gate_weight 

