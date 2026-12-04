import torch
import os
import torch.optim as optim
import numpy as np
import pandas as pd
import math
import time
import random
from sklearn.model_selection import KFold
from Data_Estimator import WindForecastDataset , DataDrivenPowerPredictor
import torch.nn.functional as F
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

loc_csv = ".csv"
scada_csv_full = ".csv"

RADIUS = 40.25       
HUB_HEIGHT = 70.0    
RHO = 1.225          
S = math.pi * RADIUS**2  
     
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 100
WEIGHT_DECAY = 1e-3
DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")
BETZ_COEFF = 16/27    
n_turbines = 134
T_in = 12
T_out = 6 
K_FOLD = 9
latent_dim = 16

class BranchProjection(nn.Module):
    def __init__(self, input_dim=1, latent_dim=16):
        super(BranchProjection, self).__init__()
        self.fc = nn.Linear(input_dim, latent_dim).to(DEVICE)
    def forward(self, x):
        x = x.to(DEVICE)
        return self.fc(x)
    
class DynamicFusion(nn.Module):
    def __init__(self, latent_dim=16, dropout=0.2):
        super(DynamicFusion, self).__init__()
        self.base_mlp = nn.Sequential( 
            nn.Linear(2 * latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 2)
        )
        self.weight_net = nn.Sequential(
            nn.Linear(2 * latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1)
        )
        self.bias_data = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.bias_physics = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fusion_temp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(self, proj1, proj2):
        proj1 = proj1.to(DEVICE)
        proj2 = proj2.to(DEVICE)
        T, B, N, D = proj1.shape
        global_context = (proj1.mean(dim=0) + proj2.mean(dim=0) ) / 2.0  # (B, N, D)
        global_context = global_context.mean(dim=1)  # (B, D)
        global_context_exp = global_context.unsqueeze(0).unsqueeze(2).expand(T, B, N, D)
        w1 = self.weight_net(torch.cat([proj1, global_context_exp], dim=-1))  # (T, B, N, 1)
        w2 = self.weight_net(torch.cat([proj2, global_context_exp], dim=-1))  # (T, B, N, 1)
        cat = torch.cat([proj1, proj2], dim=-1)  # (T, B, N, 3*D)
        base_logits = self.base_mlp(cat)  # (T, B, N, 3)
        final_logits = torch.stack([
            base_logits[..., 0] + w1.squeeze(-1) + self.bias_data  ,
            base_logits[..., 1] + w2.squeeze(-1) + self.bias_physics ,
        ], dim=-1)  # (T, B, N, 3)
        final_logits = final_logits / self.fusion_temp
        fusion_weights = F.softmax(final_logits, dim=-1)  # (T, B, N, 3)
        fused = fusion_weights[..., 0:1] * proj1 + fusion_weights[..., 1:2] * proj2 
        avg_weights = fusion_weights.mean(dim=(0,1,2))  # (3,)
        return fused, avg_weights
    
class EarlyStopping:
    def __init__(self, patience=10, delta=0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter +=1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

class PhysicalPowerEstimator: 
    def __init__(self):
        self.S = S

    def compute_moist_density(self, Sp, T2m, RelH, z_elev):
        R_d = 287.058  
        R_v = 461.5   
        g = 9.81
        T_k = T2m + 273.15 
        p_corr = Sp * torch.exp(-g * z_elev / (R_d * T_k))
        e_s = 611.2 * torch.exp((17.67 * T2m) / (T2m + 243.5))
        e = RelH * e_s
        p_dry = p_corr - e
        rho = p_dry / (R_d * T_k) + e / (R_v * T_k)
        return rho     

    def calculate_c_p(self, pitch_avg): 
        beta_rad = torch.deg2rad(pitch_avg)
        cos_beta_cubed = torch.cos(beta_rad) ** 2
        beta_factor = torch.clamp(1 - (pitch_avg - 15) / 30, 0.2, 1.0)
        return  cos_beta_cubed * beta_factor

    def get_theoretical_power(self, wind_speed, pitch_avg, rho):
        cp = self.calculate_c_p(pitch_avg) 
        cp = cp[:, -T_out:, :]
        return 0.5 * cp * rho * self.S  * (wind_speed**3) / 1000    
    
    def get_betz_limit(self, wind_speed, rho):
        return (0.5 * BETZ_COEFF * rho * self.S * (wind_speed**3)) / 1000  
    
    def compute(self, batch, global_mean, global_std,df_loc):
        pitches = batch['input_feats'][:, :, :, 5:8] * global_std[5:8] +  global_mean[5:8]
        pitch_avg = pitches.mean(dim=-1)
        future_wind_speed = batch['future_wind_speed'] * global_std[0] +  global_mean[0]
        T2m = batch['input_feats'][:, :, :, 9] * global_std[9] +  global_mean[9]
        Sp = batch['input_feats'][:, :, :, 10] * global_std[10] +  global_mean[10]
        RelH = batch['input_feats'][:, :, :, 11] * global_std[11] +  global_mean[11]
        Sp = Sp.clone().detach().to(DEVICE)
        T2m = T2m.clone().detach().to(DEVICE)
        RelH = RelH.clone().detach().to(DEVICE)
        Sp = Sp[:, -T_out:, :]
        T2m = T2m[:, -T_out:, :]
        RelH = RelH[:, -T_out:, :]
        Z = df_loc[['Ele']].values
        Z = Z.squeeze()
        Z = torch.tensor(Z.squeeze(), dtype=torch.float32).to(DEVICE)
        Z = Z + HUB_HEIGHT
        lapse_km = Z / 1000.0               
        lapse_km = lapse_km.view(1, 1, -1)  
        T2m = T2m - 6.5 * lapse_km          # (B, T_in, n)   
        rho = self.compute_moist_density(Sp, T2m, RelH, Z)
        betz_limit = self.get_betz_limit(future_wind_speed, rho) 
        betz_limit_norm = (betz_limit -  global_mean[15]) / (global_std[15] + 1e-6)
        theoretical_power = self.get_theoretical_power(future_wind_speed, pitch_avg, rho) 
        theoretical_power_norm = (theoretical_power -  global_mean[15]) / (global_std[15] + 1e-6)                                                                                                #原始物理单位的功率输出
        return theoretical_power_norm, betz_limit_norm
    
class DynamicFusionModel(nn.Module):
    def __init__(self, data_model, noise_std=0.08):
        super().__init__()
        self.data_model = data_model
        self.physical_estimator = PhysicalPowerEstimator() 
        self.proj = BranchProjection(input_dim=1, latent_dim=latent_dim).to(DEVICE)
        self.dynamic_fusion = DynamicFusion(latent_dim=latent_dim).to(DEVICE)
        self.out_fc = nn.Linear(latent_dim, 1)
        self.lambda_physical = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))  
        self.lambda_betz = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))  
        self.lambda_vorticity = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))  
        self.corr_blender = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Dropout(p=0.3),  
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        self.noise_std = noise_std  
        
    def add_noise(self, input_feats):
        noise = torch.randn_like(input_feats) * self.noise_std
        return input_feats + noise  

    def forward(self, input_feats, historical_power, future_wind_speed, turb_ids, labels, global_mean, global_std,df_loc):             
        input_feats = self.add_noise(input_feats) 
        data_pred = self.data_model(input_feats, historical_power,turb_ids,labels,future_wind_speed).squeeze(-1).to(DEVICE)  # 数据驱动预测
        physical_pred, betz_limit = self.physical_estimator.compute( {'input_feats': input_feats, 'future_wind_speed': future_wind_speed},global_mean, global_std,df_loc)# 物理机理预测
        data_pred = data_pred.unsqueeze(-1)
        physical_pred = physical_pred.unsqueeze(-1)
        data_pred = data_pred.permute(1,0,2,3)
        physical_pred = physical_pred.permute(1,0,2,3)
        proj1 = self.proj(data_pred)  # (T, B, N, latent_dim)
        proj2 = self.proj(physical_pred)
        fused_latent, fusion_weights = self.dynamic_fusion(proj1, proj2) 
        T, B, N, L = fused_latent.shape
        fused_flat = fused_latent.view(T * B, N, L)
        final_pred = self.out_fc(fused_flat)  # (24,134,1)
        final_pred = final_pred.view(T_out,B,n_turbines,-1)
        final_pred = final_pred.permute(1, 0, 2, 3).squeeze(-1)
        lambda_data = fusion_weights[0].mean().item()
        lambda_phy = fusion_weights[1].mean().item()
        lambda_physical = torch.nn.functional.softplus(self.lambda_physical)  + 1e-3 
        lambda_values = torch.stack([self.lambda_betz, self.lambda_vorticity])
        lambda_values = torch.nn.functional.softplus(lambda_values)  + 1e-3 
        lambda_betz, lambda_vorticity = torch.softmax(lambda_values, dim=0)   
        return final_pred, data_pred, physical_pred, betz_limit, lambda_physical, lambda_betz, lambda_vorticity,lambda_data,lambda_phy

def compute_train_scaler(csv_path):
    df = pd.read_csv(csv_path)
    df['Tmstamp'] = pd.to_datetime(df['Tmstamp'], format="%Y-%m-%d %H:%M:%S")
    df.sort_values(by=['Tmstamp', 'TurbID'], inplace=True)
    all_scada_feats = df.iloc[:, 2:21].values.astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(all_scada_feats)  
    global_mean = scaler.mean_ 
    global_std = scaler.scale_  
    return scaler,global_mean,global_std

def train():
    count = 0
    print(f"Training on device: {DEVICE}")
    df_loc = pd.read_csv(loc_csv) 
    data_model = DataDrivenPowerPredictor(input_dim=22,hidden_dim=64,n_turbines=n_turbines,T_out=T_out,batch_size=BATCH_SIZE).to(DEVICE)
    fusion_model = DynamicFusionModel(data_model).to(DEVICE)
    optimizer = optim.AdamW(fusion_model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    early_stopping = EarlyStopping()
    best_val_loss = float('inf')
    train_losses = []  
    val_losses = []    
    lambda_physical_values = []
    lambda_betz_values = []
    lambda_vorticity_values = []
    lambda_data_values = []
    lambda_phy_values = []
    start_total_time = time.time()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    train_csv_path = ''
    val_csv_path = ''

    train_scaler, global_mean, global_std = compute_train_scaler(train_csv_path)
    global_mean = torch.tensor(global_mean, dtype=torch.float32).to(DEVICE)
    global_std = torch.tensor(global_std, dtype=torch.float32).to(DEVICE)

    train_dataset = WindForecastDataset(train_csv_path, T_in=T_in, T_out=T_out, scaler=train_scaler)
    val_dataset = WindForecastDataset(val_csv_path, T_in=T_in, T_out=T_out, scaler=train_scaler)
    
    train_len = len(train_dataset) // BATCH_SIZE * BATCH_SIZE
    val_len = len(val_dataset) // BATCH_SIZE * BATCH_SIZE
                
    train_indices = list(range(train_len))
    val_indices = list(range(val_len))

    train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(val_dataset, val_indices)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        print(f"Epoch {count+1}: —— Training start:")
        count = count + 1
        fusion_model.train()
        fusion_model.noise_std = 0.1
        train_loss = 0.0
        for batch in train_loader:
            inputs = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(DEVICE)
                elif isinstance(v, (list, tuple)):
                    if len(v) > 0 and isinstance(v[0], (int, float, np.number)):
                        inputs[k] = torch.tensor(v).to(DEVICE)
                    else:
                        inputs[k] = v
                elif isinstance(v, (int, float, np.number)):
                    inputs[k] = torch.tensor(v).to(DEVICE)
                else:
                    inputs[k] = v
            optimizer.zero_grad()

            pred, data_pred, physical_pre, betz_limit, lambda_physical, lambda_b, lambda_v, lambda_data, lambda_phy = fusion_model(
                inputs['input_feats'], 
                inputs['historical_power'], 
                inputs['future_wind_speed'], 
                inputs['turb_ids'], 
                inputs['labels'], 
                global_mean, 
                global_std,
                df_loc
            )
            data_loss = F.mse_loss(pred, inputs['target'], reduction='mean')
            total_loss = data_loss 
            total_loss.backward()
            # nn.utils.clip_grad_norm_(fusion_model.parameters(), 1.0)
            optimizer.step()
            train_loss += total_loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        lambda_physical_values.append(fusion_model.lambda_physical.item())
        lambda_betz_values.append(fusion_model.lambda_betz.item())
        lambda_vorticity_values.append(fusion_model.lambda_vorticity.item())
        lambda_data_values.append(lambda_data)
        lambda_phy_values.append(lambda_phy)
        
        fusion_model.noise_std = 0
        fusion_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                # r=r+1
                # print("r:",r)
                inputs = {}
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        inputs[k] = v.to(DEVICE)
                    elif isinstance(v, (list, tuple)):
                        if len(v) > 0 and isinstance(v[0], (int, float, np.number)):
                            inputs[k] = torch.tensor(v).to(DEVICE)
                        else:
                            inputs[k] = v
                    elif isinstance(v, (int, float, np.number)):
                        inputs[k] = torch.tensor(v).to(DEVICE)
                    else:
                        inputs[k] = v
                pred, _, _, _, _, _, _, _, _ = fusion_model(
                    inputs['input_feats'], 
                    inputs['historical_power'], 
                    inputs['future_wind_speed'], 
                    inputs['turb_ids'], 
                    inputs['labels'], 
                    global_mean, 
                    global_std,
                    df_loc
                )
                val_loss += F.mse_loss(pred, inputs['target'], reduction='mean').item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)  

        if count == 1:  
            best_val_loss = avg_val_loss
            torch.save(fusion_model.state_dict(), 'best_fusion_model_val_loss.pth')
            print(f"Initial model saved with Val Loss: {avg_val_loss:.4f}")
        elif avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(fusion_model.state_dict(), 'best_fusion_model_val_loss.pth')
            print(f"Model saved at epoch {count} with Val Loss: {avg_val_loss:.4f}")

        fusion_model.noise_std = 0
        test_dataset = WindForecastDataset('', T_in=T_in, T_out=T_out, scaler=train_scaler)
        test_len = len(test_dataset) // BATCH_SIZE * BATCH_SIZE
        test_indices = list(range(test_len))
        test_dataset = torch.utils.data.Subset(test_dataset, test_indices)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        test_loss = 0.0
        fusion_model.eval()
        all_test_preds = []
        all_test_targets = []
        all_test_labels_target = []
        with torch.no_grad():
            for batch in test_loader:
                # rr = rr+1
                # print("rr:",rr)
                inputs = {}
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        inputs[k] = v.to(DEVICE)
                    elif isinstance(v, (list, tuple)):
                        if len(v) > 0 and isinstance(v[0], (int, float, np.number)):
                            inputs[k] = torch.tensor(v).to(DEVICE)
                        else:
                            inputs[k] = v
                    elif isinstance(v, (int, float, np.number)):
                        inputs[k] = torch.tensor(v).to(DEVICE)
                    else:
                        inputs[k] = v
                pred, _, _, _, _, _, _, _, _ = fusion_model(
                    inputs['input_feats'], 
                    inputs['historical_power'], 
                    inputs['future_wind_speed'], 
                    inputs['turb_ids'], 
                    inputs['labels'], 
                    global_mean, 
                    global_std,
                    df_loc
                )
                test_loss += F.mse_loss(pred, inputs['target'], reduction='mean').item()
                all_test_preds.append(pred.cpu().numpy())
                all_test_targets.append(inputs['target'].cpu().numpy())
                all_test_labels_target.append(inputs['labels_target'].cpu().numpy())

        test_preds = np.concatenate(all_test_preds, axis=0)
        test_targets = np.concatenate(all_test_targets, axis=0)
        test_labels_target = np.concatenate(all_test_labels_target, axis=0)
        
        std_value = global_std[15].clone().detach().to(DEVICE)
        mean_value = global_mean[15].clone().detach().to(DEVICE)

        test_preds = torch.tensor(test_preds, dtype=torch.float32).to(DEVICE)
        test_targets = torch.tensor(test_targets, dtype=torch.float32).to(DEVICE)

        test_preds = test_preds * std_value + mean_value
        test_targets = test_targets * std_value + mean_value

        test_preds = test_preds.cpu().numpy()
        test_targets = test_targets.cpu().numpy()

        test_preds = test_preds.reshape(-1)  
        test_targets = test_targets.reshape(-1)  
        test_labels_target = test_labels_target.reshape(-1)

        abnormal_mask = (test_labels_target != 0) & (test_labels_target != 1)
        test_preds[abnormal_mask] = test_targets[abnormal_mask]

        test_loss = test_loss / len(test_loader)
        test_mae = mean_absolute_error(test_targets, test_preds)
        test_rmse = np.sqrt(mean_squared_error(test_targets, test_preds))
        test_r2 = r2_score(test_targets, test_preds)
        print(f"Epoch {count} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Test Loss: {test_loss:.4f}")

        epoch_time = (time.time() - start_time) / 60  
        total_time = (time.time() - start_total_time) / 60
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) 
        print(f"Epoch Time: {epoch_time:.2f} minutes | Total Time: {total_time:.2f} minutes | Current Time: {current_time}")

        with open('train_val_test_losses.txt', 'a') as f:
            f.write(f"Epoch {count} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Test Loss: {test_loss:.4f} |"
                    f"Epoch Time: {epoch_time:.2f} minutes | Total Time: {total_time:.2f} minutes | Current Time: {current_time}\n")

        with open('data_phy_weights_per_epoch.txt', 'w') as f:
            for epoch_idx in range(len(lambda_data_values)):
                data_weight = lambda_data_values[epoch_idx]
                physical_weight = lambda_phy_values[epoch_idx]
                f.write(f"Epoch {epoch_idx + 1} | Data Weight: {data_weight:.4f} | Physical Weight: {physical_weight:.4f}\n")

        with open('test_metrics_per_epoch.txt', 'a') as f:
            f.write(f"Epoch {count} | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f} | R2: {test_r2:.4f} | \n")
            
        # early_stopping(avg_val_loss)
        
        # if early_stopping.early_stop:
            # print("Early stopping triggered")
            # break

        scheduler.step(avg_val_loss)

if __name__ == "__main__":
    train()