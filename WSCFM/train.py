import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd
import torch.nn.functional as F
import os
import time
import DynamicsFusion as DF
import math
import numpy as np
import random
from torch.utils.data import DataLoader
from Data_Brach import WindForecastDataset, build_static_graph, build_semantic_graph, build_wake_graph,load_data, Data_model
from Physics_Brach import Phy_model
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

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

BATCH_SIZE = 128
LEARNING_RATE = 6e-5
EPOCHS = 12
WEIGHT_DECAY = 1e-3
BETZ_COEFF = 16/27    
n_turbines = 134
T_in = 12
T_out = 6
K_FOLD = 9
GRID_SHAPE = [10,20]

DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")

MIN_LR = 1e-6
lambda_contrast_initial = 0.5
lambda_contrast_min = 0.05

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

def get_bias_schedule(current_epoch, total_epochs, bias_max=0.5):
    return bias_max * (current_epoch / total_epochs)

def adjust_lambda_contrast_cosine(initial_value, min_value, current_epoch, total_epochs):
    half_point = total_epochs / 2
    if current_epoch <= half_point:
        ratio = current_epoch / half_point
        cosine_factor = 0.5 * (1 + math.cos(math.pi * ratio))
        value = min_value + (initial_value - min_value) * cosine_factor
    else:
        ratio = (current_epoch - half_point) / half_point
        cosine_factor = 0.5 * (1 - math.cos(math.pi * ratio)) 
        value = min_value * (1 + cosine_factor)  
    return value

def train():
    data_model = Data_model().to(DEVICE)
    phy_model = Phy_model().to(DEVICE)
    fusion_model = DF.DynamicsFusionModule(data_model = data_model, phy_model = phy_model, 
                                           latent_dim=16, gcn_out=16,tau=3, lambda1=1.0, lambda2=0.8,
                                           lambda_pred=10, lambda_contrast=0.1).to(DEVICE)
    optimizer = optim.AdamW(fusion_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    #early_stopping = EarlyStopping()
    train_losses = []  
    val_losses = []  
    lambda_contrast_values = []
    count = 0 
    start_total_time = time.time()
    best_val_loss = float('inf')
    df_loc, df_scada , coords = load_data(loc_csv, scada_csv_full)
    static_adj_np = build_static_graph(df_loc)
    static_adj = static_adj_np.clone().detach().to(DEVICE).float()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=6, factor=0.5)

    train_csv_path = ""
    val_csv_path = ""

    train_scaler, global_mean, global_std = compute_train_scaler(train_csv_path)
    global_mean = torch.tensor(global_mean, dtype=torch.float32).to(DEVICE)
    global_std = torch.tensor(global_std, dtype=torch.float32).to(DEVICE)
    
    train_dataset = WindForecastDataset(train_csv_path, T_in, T_out, scaler = train_scaler)
    val_dataset = WindForecastDataset(val_csv_path, T_in, T_out, scaler = train_scaler)
    
    train_len = len(train_dataset) // BATCH_SIZE * BATCH_SIZE
    val_len = len(val_dataset) // BATCH_SIZE * BATCH_SIZE

    train_indices = list(range(train_len))
    val_indices = list(range(val_len))

    train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(val_dataset, val_indices)

    train_dataloader = DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle=True, num_workers=1)
    val_dataloader = DataLoader(val_dataset, batch_size = BATCH_SIZE, shuffle=False, num_workers=1)

    for epoch in range(108):

        start_time = time.time()
        count = count + 1
        print(f"Epoch {count} : Training start:")
        
        current_lambda = adjust_lambda_contrast_cosine(
            lambda_contrast_initial, 
            lambda_contrast_min, 
            count, 
            108 
        )

        bias_schedule_value = get_bias_schedule(count, 216 , bias_max = 1)  

        fusion_model.lambda_contrast = current_lambda

        fusion_model.train()
        train_loss = 0.0
        for batch in train_dataloader:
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
            dynamic_adj_np = build_semantic_graph(inputs['input_feats'])
            dynamic_adj = dynamic_adj_np.clone().detach().to(DEVICE).float()
            wake_adj_np,wake_feats = build_wake_graph(df_scada, df_loc, inputs['input_tsd'])
            wake_adj = wake_adj_np.clone().detach().to(DEVICE).float()
            
            
            final_pred, total_loss, fusion_weights, data_gate_weight = fusion_model(inputs, loc_csv, scada_csv_full, T_out, 
                                                        GRID_SHAPE[0], GRID_SHAPE[1], static_adj, 
                                                        dynamic_adj, wake_adj, wake_feats, bias_schedule_value, train_scaler = train_scaler,
                                                        coords = coords,df = df_scada,loc_df = df_loc)
            total_loss.backward()
            
            nn.utils.clip_grad_norm_(fusion_model.parameters(), 1.0)
            optimizer.step()
            train_loss += total_loss.item()
        avg_train_loss = train_loss / len(train_dataloader)
        train_losses.append(avg_train_loss)

        with open('fusion_weights_per_epoch.txt', 'a') as f:
            f.write(f"Epoch {count} | ")
            f.write(f"Data_Branch  weight: {fusion_weights[0].mean().item():.4f}, ")
            f.write(f"Physics_Brach weight: {fusion_weights[1].mean().item():.4f}\n")

        with open('fusion_data_weights_per_epoch.txt', 'a') as f:
            f.write(f"Epoch {count} | ")
            f.write(f"ori_features weight: {data_gate_weight[0].mean().item():.4f}, ")
            f.write(f"wake_features weight: {data_gate_weight[1].mean().item():.4f}\n")

        lambda_contrast_values.append(fusion_model.lambda_contrast)

        fusion_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dataloader:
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
                dynamic_adj_np = build_semantic_graph(inputs['input_feats'])
                dynamic_adj = dynamic_adj_np.clone().detach().to(DEVICE).float()
                wake_adj_np,wake_feats = build_wake_graph(df_scada, df_loc, inputs['input_tsd'])
                wake_adj = wake_adj_np.clone().detach().float()
                wake_feats = wake_feats.clone().detach().float()
                final_pred, total_loss, fusion_weights, data_gate_weight = fusion_model(inputs, loc_csv, scada_csv_full, T_out, 
                                                        GRID_SHAPE[0], GRID_SHAPE[1], static_adj, 
                                                        dynamic_adj, wake_adj, wake_feats, bias_schedule_value, train_scaler = train_scaler,
                                                        coords = coords,df = df_scada,loc_df = df_loc)
                                                                    
                val_loss += total_loss.item()
        avg_val_loss = val_loss / len(val_dataloader)
        val_losses.append(avg_val_loss)  

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(data_model.state_dict(), f'best_model_val_loss.pth')
            print(f"Model saved at epoch {count} with Val Loss: {avg_val_loss:.4f}")
            
        test_dataset = WindForecastDataset('.csv', T_in=T_in, T_out=T_out, scaler=train_scaler)
        test_len = len(test_dataset) // BATCH_SIZE * BATCH_SIZE
        test_indices = list(range(test_len))
        test_dataset = torch.utils.data.Subset(test_dataset, test_indices)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
        test_loss = 0.0
        fusion_model.eval()
        all_test_preds = []
        all_test_targets = []
        all_test_labels_target = []
        with torch.no_grad():
            for batch in test_loader:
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
                dynamic_adj_np = build_semantic_graph(inputs['input_feats'])
                dynamic_adj = dynamic_adj_np.clone().detach().to(DEVICE).float()
                wake_adj_np,wake_feats = build_wake_graph(df_scada, df_loc, inputs['input_tsd'])
                wake_adj = wake_adj_np.clone().detach().float()
                wake_feats = wake_feats.clone().detach().float()
                final_pred, total_loss, fusion_weights, data_gate_weight = fusion_model(inputs, loc_csv, scada_csv_full, T_out, 
                                                        GRID_SHAPE[0], GRID_SHAPE[1], static_adj, 
                                                        dynamic_adj, wake_adj, wake_feats, bias_schedule_value, train_scaler = train_scaler,
                                                        coords = coords,df = df_scada,loc_df = df_loc)
                                                                    
                test_loss += total_loss.item()
                all_test_preds.append(final_pred.cpu().numpy())
                all_test_targets.append(inputs['target'].cpu().numpy())
                all_test_labels_target.append(inputs['labels_target'].cpu().numpy())

        avg_test_loss = test_loss / len(test_loader)
        test_preds = np.concatenate(all_test_preds, axis=0)
        test_targets = np.concatenate(all_test_targets, axis=0)
        test_labels_target_d = np.concatenate(all_test_labels_target, axis=0)
        
        std_value = global_std[0].clone().detach().to(DEVICE)
        mean_value = global_mean[0].clone().detach().to(DEVICE)

        test_preds = torch.tensor(test_preds, dtype=torch.float32).to(DEVICE)
        test_targets = torch.tensor(test_targets, dtype=torch.float32).to(DEVICE)

        test_preds = test_preds * std_value + mean_value
        test_targets = test_targets * std_value + mean_value

        test_preds_d = test_preds.cpu().numpy()
        test_targets_d = test_targets.cpu().numpy()

        test_preds = test_preds_d.reshape(-1)  
        test_targets = test_targets_d.reshape(-1)
        test_labels_target = test_labels_target_d.reshape(-1)
        
        abnormal_mask = (test_labels_target != 0) & (test_labels_target != 1)
        test_preds[abnormal_mask] = test_targets[abnormal_mask]

        test_mae = mean_absolute_error(test_targets, test_preds)
        test_rmse = np.sqrt(mean_squared_error(test_targets, test_preds))
        test_r2 = r2_score(test_targets, test_preds)

        metrics_by_horizon = []
        for t in range(T_out):
            current_preds = test_preds_d[:, t, :].reshape(-1)
            current_targets = test_targets_d[:, t, :].reshape(-1)
            current_labels = test_labels_target_d[:, t, :].reshape(-1)
            
            abnormal_mask = (current_labels != 0) & (current_labels != 1)
            current_preds[abnormal_mask] = current_targets[abnormal_mask]
            
            horizon_mae = mean_absolute_error(current_targets, current_preds)
            horizon_rmse = np.sqrt(mean_squared_error(current_targets, current_preds))
            horizon_mse = mean_squared_error(current_targets, current_preds)
            try:
                horizon_r2 = r2_score(current_targets, current_preds)
            except Exception as e:
                print(f"ERROR!")
                horizon_r2 = float('nan')
                
            metrics_by_horizon.append({
                'horizon': t + 1, 
                'mae': horizon_mae,
                'rmse': horizon_rmse,
                'r2': horizon_r2,
                'mse': horizon_mse,
            })
            
            if t == 0:
                with open("metrics_results.txt", 'a') as f:
                    f.write(f"Epoch {count}--{bias_schedule_value}\n")
                    f.write("{:<10s}{:<12s}{:<12s}{:<12s}{:<12s}\n".format("时间步", "MAE", "MSE", "RMSE", "R2"))
            
            with open("metrics_results.txt", 'a') as f:
                f.write("{:<10d}{:<12.4f}{:<12.4f}{:<12.4f}{:<12.4f}\n".format(
                    t+1, horizon_mae, horizon_mse, horizon_rmse, horizon_r2
                ))

        with open("metrics_results.txt", 'a') as f:
            f.write("-" * 50 + "\n")  
        print(f"Epoch {count} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

        epoch_time = (time.time() - start_time) / 60  
        total_time = (time.time() - start_total_time) / 60
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) 
        print(f"Epoch Time: {epoch_time:.2f} minutes | Total Time: {total_time:.2f} minutes | Current Time: {current_time}")

        with open('train_val_losses.txt', 'a') as f:
            f.write(f"Epoch {count} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Test Loss: {avg_test_loss:.4f}  "
                    f"Epoch Time: {epoch_time:.2f} minutes | Total Time: {total_time:.2f} minutes | Current Time: {current_time}\n")
                
        with open('lambda_values_per_epoch.txt', 'a') as f: 
            f.write(f"Epoch {count} | lambda_pred: {1.0:.4f} | "
                    f"lambda_contrast: {lambda_contrast_values[-1]:.4f} \n")

        with open('test_metrics_per_epoch.txt', 'a') as f:
            f.write(f"Epoch {count} | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f} | R2: {test_r2:.4f} | \n")

        # early_stopping(avg_val_loss)
        # if early_stopping.early_stop:
            # print("Early stopping triggered")
            # break
                    
        scheduler.step(avg_val_loss)
        

if __name__ == "__main__":
    train()