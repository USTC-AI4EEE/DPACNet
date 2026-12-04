import pandas as pd
import numpy as np
import torch
import time
from math import pi

T_in = 12
T_out = 6
n_turbines = 134 

k = 0.06         
r0 = 40.25       
S = pi * r0**2 
rho = 1.225
hub_height = 70.0

threshold = 16 / 27
mu = 0.39
sigma = 0.05

DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")
 
def compute_a(Cp):
    return 0.5 * (1 - torch.sqrt(torch.clamp(1 - Cp, min=1e-6)))

def u_r(r, u0, C_T, factor):
    return u0 * torch.exp(-factor * r)

def approximate_integral(lower, upper, u0, C_T, factor, dist_xy, r_p):
    r_mid = (lower + upper) / 2.0  
    denom = 2 * r_mid * dist_xy
    denom = torch.where(denom == 0, torch.ones_like(denom), denom)
    cos_val = (r_mid**2 + dist_xy**2 - r_p**2) / (denom + 1e-6)
    cos_val = torch.clamp(cos_val, -1.0, 1.0)
    angle_mid = torch.acos(cos_val)
    u_r_mid = u_r(r_mid, u0, C_T, factor)
    integral = u_r_mid * angle_mid * r_mid * (upper - lower)
    return integral

_static_coords_cache = {}

def get_static_coords(df_loc, device=DEVICE):
    key = id(df_loc)
    if key in _static_coords_cache:
        return _static_coords_cache[key]
    else:
        df_final = df_loc.sort_values('TurbID')
        coords = torch.tensor(
            df_final[['x', 'y', 'Ele']].values,
            dtype=torch.float32, device=device
        )
        _static_coords_cache[key] = coords
        return coords

def compute_wake_features(agg_data, static_coords):
    B, T, n, _ = agg_data.shape

    Wspd = agg_data[..., 0]                          
    Ndir_rad = torch.deg2rad(agg_data[..., 1])          
    Wdir_rad = torch.deg2rad(agg_data[..., 2])       
    theta_abs = Ndir_rad + Wdir_rad              

    theta_avg = torch.atan2(torch.mean(torch.sin(theta_abs), dim=2),
                            torch.mean(torch.cos(theta_abs), dim=2))  # [B, T]

    x = static_coords[:, 0]   # [n]
    y = static_coords[:, 1]   # [n]
    ele = static_coords[:, 2] # [n]
    x_mean = torch.mean(x)
    y_mean = torch.mean(y)

    x_static = (x - x_mean).unsqueeze(0).unsqueeze(0)   # [1, 1, n]
    y_static = (y - y_mean).unsqueeze(0).unsqueeze(0)     # [1, 1, n]
    cos_theta = torch.cos(theta_avg).unsqueeze(-1)        # [B, T, 1]
    sin_theta = torch.sin(theta_avg).unsqueeze(-1)        # [B, T, 1]
    x_rot = x_static * cos_theta + y_static * sin_theta    # [B, T, n]
    y_rot = -x_static * sin_theta + y_static * cos_theta   # [B, T, n]

    z_center = ele + hub_height   # [n]

    T_hub = agg_data[..., 6] - 6.5 * (z_center / 1000.0) + 273.15  # [B, T, n]
    rho = agg_data[..., 7] / (287.0 * T_hub)                        # [B, T, n]

    Patv = agg_data[..., 8]
    Cp = (2 * Patv * 1000) / (rho * S * (Wspd ** 3))
    mask = (Cp > threshold) | torch.isnan(Cp)
    if mask.any():
        replacements = torch.randn(mask.sum(), dtype=Cp.dtype, device=Cp.device) * sigma + mu
        Cp[mask] = replacements
    a = compute_a(Cp)              # [B, T, n]
    C_T = 4 * a * (1 - a)            # [B, T, n]

    x_rot_i = x_rot.unsqueeze(-1)    # [B, T, n, 1]
    x_rot_j = x_rot.unsqueeze(-2)    # [B, T, 1, n]
    y_rot_i = y_rot.unsqueeze(-1)
    y_rot_j = y_rot.unsqueeze(-2)
    dx = x_rot_j - x_rot_i           # [B, T, n, n]
    dy = y_rot_j - y_rot_i           # [B, T, n, n]
    L_h = torch.sqrt(torch.clamp(dx**2 + dy**2, min=0))  # [B, T, n, n]

    theta_fwt = torch.atan2(dy, dx)  # [B, T, n, n]

    Ndir_rad_up = Ndir_rad.unsqueeze(-1)               # [B, T, n, 1]
    C_T_up = C_T.unsqueeze(-1)                         # [B, T, n, 1]
    theta_avg_exp = theta_avg.unsqueeze(-1).unsqueeze(-1)  # [B, T, 1, 1]
    k_gamma = 0.25
    theta_l = (theta_fwt - theta_avg_exp) + k_gamma * C_T_up * (Ndir_rad_up - theta_avg_exp)
    theta_l = torch.atan2(torch.sin(theta_l), torch.cos(theta_l))  # [B, T, n, n]

    L_w = L_h * torch.cos(theta_l)                  # [B, T, n, n]
    dist_xy = torch.abs(L_h * torch.sin(theta_l))     # [B, T, n, n]

    R_w = k * L_w + r0                               # [B, T, n, n]
    Ndir_rad_down = Ndir_rad.unsqueeze(-2)           # [B, T, 1, n]
    r_p = r0 * torch.cos(0.3 * C_T_up * Ndir_rad_up + Ndir_rad_down)  # [B, T, n, n]

    lower_int = torch.clamp(dist_xy - r_p, min=0)     # [B, T, n, n]
    upper_int = torch.minimum(R_w, dist_xy + r_p)       # [B, T, n, n]

    z_center_up = z_center.unsqueeze(0).unsqueeze(0).unsqueeze(-1)    # [1, 1, n, 1]
    z_center_down = z_center.unsqueeze(0).unsqueeze(0).unsqueeze(-2)  # [1, 1, 1, n]
    no_vertical = ((z_center_down + r0) < (z_center_up - R_w)) | ((z_center_down - r0) > (z_center_up + R_w))
    no_horizontal = (dist_xy - r_p > R_w)
    in_wake = ~(no_vertical | no_horizontal)         # [B, T, n, n]
    
    safe_dist = torch.where(dist_xy > 1e-6, dist_xy, torch.ones_like(dist_xy))
    arg1 = (R_w**2 + dist_xy**2 - r_p**2) / (2 * R_w * safe_dist + 1e-6)
    arg1 = torch.clamp(arg1, -1.0, 1.0)
    theta1 = torch.acos(arg1)
    arg2 = (r_p**2 + dist_xy**2 - R_w**2) / (2 * r_p * safe_dist + 1e-6)
    arg2 = torch.clamp(arg2, -1.0, 1.0)
    theta2 = torch.acos(arg2)
    S_ij = 0.5 * (R_w**2 * (2 * theta1 - torch.sin(2 * theta1)) +
                  r_p**2 * (2 * theta2 - torch.sin(2 * theta2)))  # [B, T, n, n]
    S_ij_safe = torch.clamp(S_ij, min=1e-6)

    S_p = torch.pi * (r_p**2)
    overlap_ratio = S_ij / torch.clamp(S_p, min=1e-6)  # [B, T, n, n]

    u0_up_approx = Wspd.unsqueeze(-1).expand(B, T, n, n)  # [B, T, n, n]
    C_T_up_approx = C_T.unsqueeze(-1).expand(B, T, n, n)    # [B, T, n, n]
    factor_val = (k * L_w / r0) + 1                          # [B, T, n, n]
    integral = approximate_integral(lower_int, upper_int, u0_up_approx, C_T_up_approx, factor_val, dist_xy, r_p)

    u0_down = Wspd.unsqueeze(-2).expand(B, T, n, n)  # [B, T, n, n]
    u_w = torch.where(in_wake, (2 / S_ij_safe) * integral, u0_down)

    TurbID = torch.arange(n, dtype=torch.float32, device=agg_data.device)
    TurbID_i = TurbID.view(1, 1, n, 1).expand(B, T, n, n)
    TurbID_j = TurbID.view(1, 1, 1, n).expand(B, T, n, n)

    if torch.isnan(L_h).any():
        print("Warning: NaN values detected in L_h!")

    if torch.isnan(L_w).any():
        print("Warning: NaN values detected in L_w!")

    if torch.isnan(R_w).any():
        print("Warning: NaN values detected in R_w!")

    if torch.isnan(r_p).any():
        print("Warning: NaN values detected in r_p!")

    if torch.isnan(theta_l).any():
        print("Warning: NaN values detected in theta_l!")

    if torch.isnan(dist_xy).any():
        print("Warning: NaN values detected in dist_xy!")

    if torch.isnan(u_w).any():
        print("Warning: NaN values detected in u_w!")

    if torch.isnan(Cp.unsqueeze(-1).expand(B, T, n, n)).any():
        print("Warning: NaN values detected in Cp.unsqueeze(-1).expand(B, T, n, n)!")

    if torch.isnan(C_T.unsqueeze(-1).expand(B, T, n, n)).any():
        print("Warning: NaN values detected in C_T.unsqueeze(-1).expand(B, T, n, n)!")

    if torch.isnan(in_wake.float()).any():
        print("Warning: NaN values detected in in_wake!")
        
    Cp_up = Cp.unsqueeze(-1).expand(B, T, n, n)
    C_T_up_full = C_T.unsqueeze(-1).expand(B, T, n, n)
    wake_features = torch.stack([
        TurbID_i,          
        TurbID_j,          
        L_h,               
        L_w,             
        R_w,              
        r_p,             
        theta_l,           
        overlap_ratio,     
        u_w,               
        Cp_up,             
        C_T_up_full,       
        in_wake.float()    
    ], dim=-1)  

    upstream_mask = (x_rot.unsqueeze(-1) < x_rot.unsqueeze(-2)).unsqueeze(-1)  # [B, T, n, n, 1]
    wake_features = torch.where(upstream_mask, wake_features, torch.zeros_like(wake_features))

    return wake_features

def build_wake_graph_from_features(wake_features, threshold=0.5):
    in_wake_flag = wake_features[..., -1]            
    wake_graph = (in_wake_flag > 0.5).int()  
    return wake_graph

def aggregate_wake_features(wake_features, df_loc):
    D = 10
    coords = get_static_coords(df_loc, device=DEVICE)  
    B, T, n, _, total_features = wake_features.shape
    eps = 1e-6
    wake_features_flat = wake_features.view(B * T, n, n, total_features)  # [B*T, n, n, 12]
    triu_idx = torch.triu_indices(n, n, offset=1, device=wake_features.device)
    wf_valid = wake_features_flat[:, triu_idx[0], triu_idx[1], :]
    turb_ids_up = wf_valid[..., 0].long()    # [B*T, M]
    turb_ids_down = wf_valid[..., 1].long()    # [B*T, M]

    if turb_ids_down.min() < 0 or turb_ids_down.max() >= n:
        raise ValueError(f"Invalid turbine indices encountered: min={turb_ids_down.min().item()}, "
                         f"max={turb_ids_down.max().item()}, expected in [0, {n-1}].")
    
    features_batch = wf_valid[..., 2:2 + D]        # [B*T, M, D]
    coords_up = coords[turb_ids_up]     # [B*T, M, 3]
    coords_down = coords[turb_ids_down] # [B*T, M, 3]
    distances = torch.norm(coords_down - coords_up, dim=-1)  # [B*T, M]
    inv_distances = 1.0 / (distances + eps)  # [B*T, M]
    weighted_feats = features_batch / (distances.unsqueeze(-1) + eps)  # [B*T, M, D]
    weighted_sum = torch.zeros(B * T, n, D, dtype=weighted_feats.dtype, device=weighted_feats.device)
    index_expand = turb_ids_down.unsqueeze(-1).expand(-1, -1, D)
    weighted_sum = weighted_sum.scatter_add(1, index_expand, weighted_feats)
    denom_sum = torch.zeros(B * T, n, dtype=weighted_feats.dtype, device=weighted_feats.device)
    denom_sum = denom_sum.scatter_add(1, turb_ids_down, inv_distances)
    weighted_avg = weighted_sum / (denom_sum.unsqueeze(-1) + eps)  # [B*T, n, D]
    init_val = -1e9
    init_tensor = torch.full((B * T, n, D), init_val, dtype=features_batch.dtype, device=features_batch.device)
    max_pool = init_tensor.scatter_reduce(1, index_expand, features_batch, reduce='amax', include_self=False)
    agg_features_flat = torch.cat([weighted_avg, max_pool], dim=-1)
    agg_features = agg_features_flat.view(B, T, n, 2 * D)
    return agg_features

def aggregate_scada_data(df_scada, df_loc, input_ts_arr, device=DEVICE):
    batch_lengths = [len(batch) for batch in input_ts_arr]
    batch_ids = np.concatenate([np.full(length, idx) for idx, length in enumerate(batch_lengths)])
    all_timestamps = np.concatenate(input_ts_arr)
    all_timestamps = pd.to_datetime(all_timestamps, format="%Y-%m-%d %H:%M:%S")
    df_mapping = pd.DataFrame({
        'Tmstamp': all_timestamps,
        'batch_id': batch_ids
    })
    batch_mapping = df_mapping.groupby('Tmstamp')['batch_id'].agg(list).to_dict()

    df_scada_sync = df_scada[df_scada['Tmstamp'].isin(batch_mapping.keys())].copy()
    df_scada_sync['batch_id'] = df_scada_sync['Tmstamp'].map(batch_mapping)
    df_scada_sync = df_scada_sync.explode('batch_id')

    df_scada_sync = pd.merge(df_scada_sync, df_loc[['TurbID', 'x', 'y', 'Ele']], on='TurbID', how='left')
    
    agg_funcs = {col: 'mean' for col in ['Wspd', 'Ndir', 'Wdir', 'T2m', 'Sp', 'Patv']}
    agg_funcs.update({'x': 'first', 'y': 'first', 'Ele': 'first'})
    
    df_group = df_scada_sync.groupby(['batch_id', 'Tmstamp', 'TurbID'], as_index=False).agg(agg_funcs)
    df_group.sort_values(['batch_id', 'Tmstamp', 'TurbID'], inplace=True)

    features = ['Wspd', 'Ndir', 'Wdir', 'x', 'y', 'Ele', 'T2m', 'Sp', 'Patv']
    multi_idx_df = df_group.set_index(['batch_id', 'Tmstamp', 'TurbID'])[features]
    pivot_df = multi_idx_df.unstack('TurbID')

    batch_ids = pivot_df.index.get_level_values('batch_id').unique()
    T_in_batches = pivot_df.groupby('batch_id').size().values
    T_in_batch = T_in_batches[0]
    n = len(pivot_df.columns.levels[1])
    np_data = pivot_df.values
    aggregated_array = np_data.reshape(len(batch_ids), T_in_batch, 9, n).transpose(0, 1, 3, 2)
    aggregated_tensor = torch.tensor(aggregated_array, dtype=torch.float32, device=device)

    return aggregated_tensor

def build_wake_graph(df_scada, df_loc, input_ts):
    start = time.perf_counter()
    static_coords = get_static_coords(df_loc, device=DEVICE)
    input_ts_arr = np.array(input_ts).T 
    agg_data = aggregate_scada_data(df_scada, df_loc, input_ts_arr, device=DEVICE) # torch.Size([64, 12, 134, 9])

    #end = time.perf_counter()
    #print("agg_data:",end - start)  
    
    wake_features = compute_wake_features(agg_data, static_coords) # torch.Size([64, 12, 134, 134, 12])
    
    #end = time.perf_counter()
    #print("wake_features:",end - start)  

    wake_graph = build_wake_graph_from_features(wake_features, threshold=0.5)

    #end = time.perf_counter()
    #print("wake_graph:",end - start)  

    return wake_graph, wake_features