import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd
import torch.nn.functional as F
import os
import time
import math
import numpy as np
import random
import torch.distributed as dist
import inspect
import warnings,traceback
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from dataclass import Wind_Power_Model, load_data, WindForecastDataset, pc_grad_update
from Wind_Speed_Evolution.Data_Brach import Data_model
from Wind_Speed_Evolution.Physics_Brach import Phy_model
from datetime import timedelta
from Wind_Speed_Evolution.train import compute_train_scaler, build_static_graph, build_semantic_graph, build_wake_graph
from Wind_Power_Estimator.Data_Estimator import DataDrivenPowerPredictor 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

T_in = 12
T_out = 6
n_turbines = 134
BATCH_SIZE = 64 
EPOCHS = 50

np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

loc_csv = ".csv"
scada_csv = ".csv"

def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False

def unfreeze_module(module):
    for param in module.parameters():
        param.requires_grad = True

def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    DEVICE = torch.device(f"cuda:{local_rank}")
    if local_rank == 0:
        print(f"[{local_rank}] bind CUDA device {DEVICE}")

    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.environ["NCCL_IB_DISABLE"]   = "1"

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=timedelta(hours=2)
    )
    
    log_dir = "log"
    if local_rank == 0 and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    def log_path(fname):
        return os.path.join(log_dir, fname)
    
    warnings.filterwarnings(
        "ignore",
        message=".*find_unused_parameters=True was specified in DDP constructor.*"
    )

    warnings.filterwarnings(
        "ignore", 
        message=".*Grad strides do not match bucket view strides.*"
    )

    stage1_model_path = ".pth"
    stage2_model_path = ".pth"
    
    data_model1 = Data_model().to(DEVICE)
    phy_model = Phy_model().to(DEVICE)    
    data_model2 = DataDrivenPowerPredictor(input_dim=22,hidden_dim=64,n_turbines=n_turbines,T_out=T_out,batch_size=BATCH_SIZE).to(DEVICE)
    model = Wind_Power_Model(data_model1,phy_model,data_model2).to(DEVICE)

    stage1_state = torch.load(stage1_model_path, map_location=DEVICE)
    model.fusion_model1.load_state_dict(stage1_state, strict=False)

    stage2_state = torch.load(stage2_model_path, map_location=DEVICE)
    model.fusion_model2.load_state_dict(stage2_state, strict=False)

    dist.barrier()

    model = DDP(
        model, 
        device_ids=[local_rank], 
        output_device=local_rank,
        find_unused_parameters=True,
        broadcast_buffers=False,
        bucket_cap_mb=100,
        gradient_as_bucket_view=True
    )
    
    frozed = False

    total = 0
    count = 9
    bias_schedule_value = 0.26851851851851855
    current_lambda = 0.0507
    best_val_loss = float('inf')  
    
    lambda_contrast_values = []
    lambda_physical_values = []
    lambda_betz_values = []
    lambda_vorticity_values = []
    lambda_data_values = []
    lambda_phy_values = [] 
    
    train_losses = []  
    val_losses = []  
    start_total_time = time.time()

    df_loc, df_scada , coords = load_data(loc_csv, scada_csv)

    static_adj_np = build_static_graph(df_loc)
    static_adj = static_adj_np.clone().detach().to(DEVICE).float()
    

    optimizer = optim.AdamW(
        [
            {'params': model.module.fusion_model1.parameters(), 'lr': 1e-4},
            {'params': model.module.fusion_model2.parameters(), 'lr': 1e-3},
        ],
        weight_decay=1e-3
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=4, factor=0.5)

    train_csv_path = "train.csv"

    train_scaler, global_mean, global_std = compute_train_scaler(train_csv_path)
    global_mean = torch.tensor(global_mean, dtype=torch.float32).to(DEVICE)
    global_std = torch.tensor(global_std, dtype=torch.float32).to(DEVICE)
    
    train_dataset = WindForecastDataset(train_csv_path, T_in, T_out, scaler = train_scaler)
    train_len = len(train_dataset) // BATCH_SIZE * BATCH_SIZE

    train_indices = list(range(train_len))

    train_dataset = torch.utils.data.Subset(train_dataset, train_indices)

    train_sampler = DistributedSampler(train_dataset, num_replicas=dist.get_world_size(), rank=local_rank)

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=1)

    if local_rank == 0:

        val_csv_path = "val.csv"
        val_dataset = WindForecastDataset(val_csv_path, T_in, T_out, scaler = train_scaler)
        val_len = len(val_dataset) // BATCH_SIZE * BATCH_SIZE
        val_indices = list(range(val_len))
        val_dataset = torch.utils.data.Subset(val_dataset, val_indices)
        val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)

        test_dataset = WindForecastDataset('scada_csv_test.csv', T_in=T_in, T_out=T_out, scaler=train_scaler)
        test_len = len(test_dataset) // BATCH_SIZE * BATCH_SIZE
        test_indices = list(range(test_len))
        test_dataset = torch.utils.data.Subset(test_dataset, test_indices)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)

    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)
        start_time = time.time()
        total = total + 1
    
        if local_rank == 0:
            print(f"Epoch {total} : start:")
            
        train_sampler.set_epoch(total)

        count = count + 1
        model.module.fusion_model1.lambda_contrast = current_lambda
        model.train()
        train_loss = 0.0
        train_loss1 = 0.0
        train_loss2 = 0.0
        for batch in train_dataloader:
            optimizer.zero_grad()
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
            dynamic_adj_np = build_semantic_graph(inputs['input_feats'])
            dynamic_adj = dynamic_adj_np.clone().detach().to(DEVICE).float()

            wake_adj_np,wake_feats = build_wake_graph(df_scada, df_loc, inputs['input_tsd'])
            wake_adj = wake_adj_np.clone().detach().float()
            wake_feats = wake_feats.clone().detach().float()

            total_loss, loss1, loss2_total, fusion_weights1, lambda_physical, lambda_b, \
            lambda_v, lambda_data, lambda_phy, final_pred1, final_pred2, data_gate_weight  = model(
                        inputs,static_adj,dynamic_adj,bias_schedule_value,train_scaler,df_scada,
                        df_loc,coords,global_mean,global_std,count,frozed,wake_adj, wake_feats
            )          

            pc_grad_update(model, loss1, loss2_total, optimizer, max_norm=1.0)   

            train_loss += total_loss.item()
            train_loss1 += loss1.item()
            train_loss2 += loss2_total.item()

        avg_train_loss = train_loss / len(train_dataloader)
        avg_train_loss1 = train_loss1 / len(train_dataloader)
        avg_train_loss2 = train_loss2 / len(train_dataloader)

        train_losses.append(avg_train_loss)
        lambda_contrast_values.append(model.module.fusion_model1.lambda_contrast)
        lambda_physical_values.append(model.module.fusion_model2.lambda_physical.item())
        lambda_betz_values.append(model.module.fusion_model2.lambda_betz.item())
        lambda_vorticity_values.append(model.module.fusion_model2.lambda_vorticity.item())
        lambda_data_values.append(lambda_data)
        lambda_phy_values.append(lambda_phy)

        if local_rank == 0:
            with open(os.path.join(log_dir, 'fusion_weights_stage1_per_epoch.txt'), 'a') as f:
                f.write(f"Epoch {total} | ")
                f.write(f"Data_Branch  weight: {fusion_weights1[0].mean().item():.4f}, ")
                f.write(f"Physics_Brach weight: {fusion_weights1[1].mean().item():.4f}\n")

            with open(os.path.join(log_dir, 'fusion_weights_stage2_per_epoch.txt'), 'a') as f:
                for epoch_idx in range(len(lambda_data_values)):
                    data_weight = lambda_data_values[epoch_idx]
                    physical_weight = lambda_phy_values[epoch_idx]
                    f.write(f"Epoch {epoch_idx + 1} | Data Weight: {data_weight:.4f} | Physical Weight: {physical_weight:.4f}\n")

            with open(os.path.join(log_dir, 'fusion_data_weights_per_epoch.txt'), 'a') as f:
                f.write(f"Epoch {total} | ")
                f.write(f"ori_features weight: {data_gate_weight[0].mean().item():.4f}, ")
                f.write(f"wake_features weight: {data_gate_weight[1].mean().item():.4f}\n")

        if local_rank == 0:
            model.eval()
            val_loss = 0.0
            val_loss1 = 0.0
            val_loss2 = 0.0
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
                    
                    total_loss, loss1, loss2_total, fusion_weights1, lambda_physical, lambda_b, \
                    lambda_v, lambda_data, lambda_phy, final_pred1, final_pred2, data_gate_weight  = model(
                                inputs,static_adj,dynamic_adj,bias_schedule_value,train_scaler,df_scada,
                                df_loc,coords,global_mean,global_std,count,frozed,wake_adj, wake_feats
                    )
                    val_loss += total_loss.item()
                    val_loss1 += loss1.item()
                    val_loss2 += loss2_total.item()

            avg_val_loss = val_loss / len(val_dataloader)
            avg_val_loss1 = val_loss1 / len(val_dataloader)
            avg_val_loss2 = val_loss2 / len(val_dataloader)

            val_losses.append(avg_val_loss)  
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                
                if isinstance(model, torch.nn.DataParallel) or isinstance(model, DDP):
                    torch.save(model.module.fusion_model1.state_dict(), 
                            os.path.join(save_dir, 'best_fusion_model1_val_loss.pth'))
                    torch.save(model.module.fusion_model2.state_dict(), 
                            os.path.join(save_dir, 'best_fusion_model2_val_loss.pth'))
                else:
                    torch.save(model.fusion_model1.state_dict(), 
                            os.path.join(save_dir, 'best_fusion_model1_val_loss.pth'))
                    torch.save(model.fusion_model2.state_dict(), 
                            os.path.join(save_dir, 'best_fusion_model2_val_loss.pth'))
                
                print(f"✓ Best model saved at epoch {total} with Val Loss: {avg_val_loss:.4f}")

            test_loss = 0.0
            test_loss1 = 0.0
            test_loss2 = 0.0
            model.eval()
            all_test_preds1 = []
            all_test_targets1 = []     

            all_test_preds2 = []
            all_test_targets2 = []

            all_test_labels_target = []

            std_value = global_std[15].clone().detach().to(DEVICE)
            mean_value = global_mean[15].clone().detach().to(DEVICE)

            std_value1 = global_std[0].clone().detach().to(DEVICE)
            mean_value1 = global_mean[0].clone().detach().to(DEVICE)
            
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
                    dynamic_adj_np = build_semantic_graph(inputs['input_feats'])
                    dynamic_adj = dynamic_adj_np.clone().detach().to(DEVICE).float()
                    wake_adj_np,wake_feats = build_wake_graph(df_scada, df_loc, inputs['input_tsd'])
                    wake_adj = wake_adj_np.clone().detach().float()
                    wake_feats = wake_feats.clone().detach().float()
                    
                    total_loss, loss1, loss2_total, fusion_weights1, lambda_physical, lambda_b, \
                    lambda_v, lambda_data, lambda_phy, final_pred1, final_pred2, data_gate_weight  = model(
                                inputs,static_adj,dynamic_adj,bias_schedule_value,train_scaler,df_scada,
                                df_loc,coords,global_mean,global_std,count,frozed,wake_adj, wake_feats
                    )
                    test_loss += total_loss.item()
                    test_loss1 += loss1.item()
                    test_loss2 += loss2_total.item()

                    all_test_preds1.append(final_pred1.cpu().numpy())
                    all_test_targets1.append(inputs['target1'].cpu().numpy())                      
                    all_test_preds2.append(final_pred2.cpu().numpy())
                    all_test_targets2.append(inputs['target2'].cpu().numpy())
            
                    all_test_labels_target.append(inputs['labels_target'].cpu().numpy())

            avg_test_loss = test_loss / len(test_loader)
            avg_test_loss1 = test_loss1 / len(test_loader)
            avg_test_loss2 = test_loss2 / len(test_loader)
            test_preds1 = np.concatenate(all_test_preds1, axis=0)
            test_targets1 = np.concatenate(all_test_targets1, axis=0)

            test_preds = np.concatenate(all_test_preds2, axis=0)
            test_targets = np.concatenate(all_test_targets2, axis=0)

            test_labels_target_d = np.concatenate(all_test_labels_target, axis=0)

            test_preds1 = torch.tensor(test_preds1, dtype=torch.float32).to(DEVICE)
            test_targets1 = torch.tensor(test_targets1, dtype=torch.float32).to(DEVICE)

            test_preds1 = test_preds1 * std_value1 + mean_value1
            test_targets1 = test_targets1 * std_value1 + mean_value1

            test_preds_d1 = test_preds1.cpu().numpy()
            test_targets_d1 = test_targets1.cpu().numpy()

            test_preds1 = test_preds_d1.reshape(-1)  
            test_targets1 = test_targets_d1.reshape(-1) 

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
            test_preds1[abnormal_mask] = test_targets1[abnormal_mask]

            test_mae1 = mean_absolute_error(test_targets1, test_preds1)
            test_rmse1 = np.sqrt(mean_squared_error(test_targets1, test_preds1))
            test_r21 = r2_score(test_targets1, test_preds1)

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
                    with open(os.path.join(log_dir, "metrics_results.txt"), 'a') as f:
                        f.write(f"Epoch {total}--{bias_schedule_value}\n")
                        f.write("{:<10s}{:<12s}{:<12s}{:<12s}{:<12s}\n".format("时间步", "MAE", "MSE", "RMSE", "R2"))
                
                with open(os.path.join(log_dir, "metrics_results.txt"), 'a') as f:
                    f.write("{:<10d}{:<12.4f}{:<12.4f}{:<12.4f}{:<12.4f}\n".format(
                        t+1, horizon_mae, horizon_mse, horizon_rmse, horizon_r2
                    ))

            with open(os.path.join(log_dir, "metrics_results.txt"), 'a') as f:
                f.write("-" * 50 + "\n")  
            print(f"Epoch {total} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

            with open(os.path.join(log_dir, 'separated_losses.txt'), 'a') as f:
                f.write(f"Epoch {total} | "
                        f"Train Loss1: {avg_train_loss1:.4f} | Train Loss2: {avg_train_loss2:.4f} | "
                        f"Val Loss1: {avg_val_loss1:.4f} | Val Loss2: {avg_val_loss2:.4f} | "
                        f"Test Loss1: {avg_test_loss1:.4f} | Test Loss2: {avg_test_loss2:.4f}\n")
                
            epoch_time = (time.time() - start_time) / 60  
            total_time = (time.time() - start_total_time) / 60
            current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) 
            print(f"Epoch Time: {epoch_time:.2f} minutes | Total Time: {total_time:.2f} minutes | Current Time: {current_time}")
            
            save_dir = "model"
            os.makedirs(save_dir, exist_ok=True)
            result_dir = "result"
            os.makedirs(result_dir, exist_ok=True)

            # 保存损失
            with open(os.path.join(log_dir, 'train_val_test_losses.txt'), 'a') as f:
                f.write(f"Epoch {total} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Test Loss: {avg_test_loss:.4f}  "
                        f"Epoch Time: {epoch_time:.2f} minutes | Total Time: {total_time:.2f} minutes | Current Time: {current_time}\n")
                    
            with open(os.path.join(log_dir, 'test_metrics_per_epoch1.txt'), 'a') as f:
                f.write(f"Epoch {total} | MAE: {test_mae1:.4f} | RMSE: {test_rmse1:.4f} | R2: {test_r21:.4f} | \n")

            with open(os.path.join(log_dir, 'test_metrics_per_epoch2.txt'), 'a') as f:
                f.write(f"Epoch {total} | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f} | R2: {test_r2:.4f} | \n")

            scheduler.step(avg_val_loss)
    
if __name__ == "__main__":
    main()
