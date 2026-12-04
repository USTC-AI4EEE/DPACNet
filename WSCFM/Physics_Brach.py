import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import math
import time
from sklearn.preprocessing import StandardScaler

loc_csv = ".csv"
scada_csv = ".csv"

T_in = 12
T_out = 6
batch_size = 128
dt_sec = 600   
max_iter = 100
tol = 1e-4
hub_height = 70.0
DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")
GRID_SHAPE = [10,20] 
n_turbines = 134

kernel_1st = torch.tensor([1, -8, 0, 8, -1], dtype=torch.float32) / 12.0
kernel_2nd = torch.tensor([-1, 16, -30, 16, -1], dtype=torch.float32) / 12.0

kernel_1st_x = kernel_1st.view(1, 1, 1, 5).to(DEVICE)  
kernel_1st_y = kernel_1st.view(1, 1, 5, 1).to(DEVICE)  

kernel_2nd_x = kernel_2nd.view(1, 1, 1, 5).to(DEVICE)
kernel_2nd_y = kernel_2nd.view(1, 1, 5, 1).to(DEVICE)

class DynamicWeighting(nn.Module): 
    def __init__(self, spatial_shape, in_channels=1, hidden_size=16, num_layers=2, dropout=0.2, num_heads=4):
        super(DynamicWeighting, self).__init__()
        NX, NY = spatial_shape
        self.NY = NY
        self.NX = NX
        self.in_channels = in_channels
        self.input_dim =  NX * NY
        self.lstm = nn.LSTM(input_size=self.input_dim, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout).to(DEVICE)
        self.layer_norm = nn.LayerNorm(hidden_size).to(DEVICE)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True).to(DEVICE)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size)).to(DEVICE)
        self.fc = nn.Linear(hidden_size, self.NX * NY).to(DEVICE)
    
    def forward(self, history): 
        batch_size = history.size(0)  
        T = history.size(1)
        # print("batch_size:",batch_size)
        # print("T:",T)
        history = history.view(batch_size,T,-1)
        lstm_out, _ = self.lstm(history)
        lstm_out = self.layer_norm(lstm_out)
        query = self.query.expand(batch_size, -1, -1)
        # print("lstm_out.shape:",lstm_out.shape)
        # print("self.query.shape:",query.shape)
        attn_output, _ = self.attention(query, lstm_out, lstm_out)
        # print("attn_output.shape:",attn_output.shape)
        out = self.fc(attn_output)
        out = out.view(batch_size, 1, self.NX , self.NY)
        return out
    
class GridDataProcessor(nn.Module):
    def __init__(self, grid_shape = GRID_SHAPE, device = DEVICE):
        super(GridDataProcessor, self).__init__()
        self.NX, self.NY = grid_shape
        self.device = device 
        self.var_names = ["Wspd", "u", "v", "Sp", "T2m", "RelH"]
        self.n_vars = len(self.var_names)
        self.low_res_factor = 4
        self.low_NX = math.ceil(self.NX / self.low_res_factor)
        self.low_NY = math.ceil(self.NY / self.low_res_factor)
        self._init_upsampler()
        self.global_x_min = None
        self.global_x_max = None
        self.global_y_min = None
        self.global_y_max = None
        self.global_mean = None
        self.global_std = None
        self.grid_x = None
        self.grid_y = None
        self.Xg = None
        self.Yg = None
        self.dx = None
        self.dy = None

    def _init_upsampler(self):
        kernel_size = (3, 3)
        stride = (self.low_res_factor, self.low_res_factor)
        padding = (1, 1)
        
        output_padding_H = self.NX - ((self.low_NX - 1) * stride[0] - 2 * padding[0] + kernel_size[0])
        output_padding_W = self.NY - ((self.low_NY - 1) * stride[1] - 2 * padding[1] + kernel_size[1])
        output_padding = (output_padding_H, output_padding_W)
        
        self.upsampler = nn.ConvTranspose2d(
            in_channels=self.n_vars,
            out_channels=self.n_vars,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=self.n_vars,
            bias=False
        ).to(self.device)
        
        bil_kernel = self.bilinear_kernel(kernel_size[0])
        for i in range(self.n_vars):
            self.upsampler.weight.data[i, 0].copy_(bil_kernel)

    @staticmethod
    def preprocess_timestamps(timestamps):
        s = pd.Series(timestamps)
        found = s.str.findall(r"Timestamp\('([^']+)'\)")
        exploded = found.explode()
        dt = pd.to_datetime(exploded, format="%Y-%m-%d %H:%M:%S")
        result = dt.groupby(dt.index).apply(list).tolist()
        return result
    
    @staticmethod
    def bilinear_kernel(kernel_size):
        factor = (kernel_size + 1) // 2
        center = factor - 1 if (kernel_size % 2 == 1) else factor - 0.5
        og = torch.arange(kernel_size, dtype=torch.float32)
        kernel_1d = (1 - torch.abs(og - center) / factor)
        kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)
        return kernel_2d
    
    def setup_grid(self, loc_df, filtered_df):
        merged_all = pd.merge(loc_df, filtered_df, on="TurbID", how="inner")
        self.global_x_min, self.global_x_max = merged_all["x"].min(), merged_all["x"].max()
        self.global_y_min, self.global_y_max = merged_all["y"].min(), merged_all["y"].max()
        self.grid_x = torch.linspace(self.global_x_min, self.global_x_max, self.NX, 
                                        dtype=torch.float32, device=self.device)
        self.grid_y = torch.linspace(self.global_y_min, self.global_y_max, self.NY, 
                                        dtype=torch.float32, device=self.device)
        self.Xg, self.Yg = torch.meshgrid(self.grid_x, self.grid_y, indexing='ij')
        self.dx = self.grid_x[1] - self.grid_x[0] if self.NX > 1 else torch.tensor(1.0, device=self.device)
        self.dy = self.grid_y[1] - self.grid_y[0] if self.NY > 1 else torch.tensor(1.0, device=self.device)

    def process_data(self, loc_file, scada_file, timestamps, scaler=None, df=None, loc_df=None):
        processed_timestamps = self.preprocess_timestamps(timestamps)
        if df is None:
            df = pd.read_csv(scada_file)
        if loc_df is None:
            loc_df = pd.read_csv(loc_file)
        
        all_flat_timestamps = [ts for batch in processed_timestamps for ts in batch]
        filtered_df = df[df["Tmstamp"].isin(all_flat_timestamps)].copy()
        self.setup_grid(loc_df, filtered_df)
        all_raw_grid_states, all_Xg, all_Yg, all_dx, all_dy = \
            self._process_timestamp_batches(processed_timestamps, filtered_df, loc_df)
        if scaler is not None:
            self.global_mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=self.device)
            self.global_std = torch.tensor(scaler.scale_, dtype=torch.float32, device=self.device)
        return all_raw_grid_states, all_Xg, all_Yg, all_dx, all_dy, self.global_mean, self.global_std
    
    def _process_timestamp_batches(self, all_timestamp_batches, filtered_df, loc_df):
        def process_group(g):
            merged = pd.merge(loc_df, g, on="TurbID", how="inner")
            x_tensor = torch.tensor(merged["x"].values, dtype=torch.float32, device=self.device)
            y_tensor = torch.tensor(merged["y"].values, dtype=torch.float32, device=self.device)
            vals_tensor = torch.tensor(merged[self.var_names].values, dtype=torch.float32, device=self.device)
            vmean = torch.mean(vals_tensor, dim=0)
            return (x_tensor, y_tensor, vals_tensor, vmean)
        
        grouped = filtered_df.groupby("Tmstamp", group_keys=False)
        ts_data_map = grouped.apply(lambda g: process_group(g), include_groups=False).to_dict()
        
        all_batched_grids = []
        all_batched_Xg = []
        all_batched_Yg = []
        all_batched_dx = []
        all_batched_dy = []
        
        for ts_batch in all_timestamp_batches:
            if isinstance(ts_batch[0], list):
                ts_batch = ts_batch[0]
            batch_size = len(ts_batch)
            lengths = [ts_data_map[ts][0].size(0) for ts in ts_batch]
            batch_lengths = torch.tensor(lengths, device=self.device)
            max_points = int(batch_lengths.max().item())
            
            batch_x = torch.zeros(batch_size, max_points, dtype=torch.float32, device=self.device)
            batch_y = torch.zeros(batch_size, max_points, dtype=torch.float32, device=self.device)
            batch_vals = torch.zeros(batch_size, max_points, self.n_vars, dtype=torch.float32, device=self.device)
            batch_vmeans = torch.zeros(batch_size, self.n_vars, dtype=torch.float32, device=self.device)
            batch_masks = torch.zeros(batch_size, max_points, dtype=torch.bool, device=self.device)
            
            for i, ts in enumerate(ts_batch):
                data = ts_data_map[ts]  # (x, y, vals, vmean)
                count = data[0].size(0)
                batch_x[i, :count] = data[0]
                batch_y[i, :count] = data[1]
                batch_vals[i, :count] = data[2]
                batch_vmeans[i] = data[3]
                batch_masks[i, :count] = True
            
            norm_x = ((batch_x - self.global_x_min) / (self.global_x_max - self.global_x_min + 1e-8)) * (self.low_NX - 1)
            norm_y = ((batch_y - self.global_y_min) / (self.global_y_max - self.global_y_min + 1e-8)) * (self.low_NY - 1)
            grid_x_idx = norm_x.round().long().clamp(0, self.low_NX - 1)
            grid_y_idx = norm_y.round().long().clamp(0, self.low_NY - 1)
            linear_indices = grid_x_idx * self.low_NY + grid_y_idx  # (B, max_points)
            
            low_res_grid = torch.zeros(batch_size, self.n_vars, self.low_NX * self.low_NY, device=self.device)
            count_grid = torch.zeros(batch_size, 1, self.low_NX * self.low_NY, device=self.device)
            values_reshaped = batch_vals.transpose(1, 2)  # (B, n_vars, max_points)
            expanded_indices = linear_indices.unsqueeze(1).expand(-1, self.n_vars, -1)  # (B, n_vars, max_points)
            expanded_mask = batch_masks.unsqueeze(1).expand(-1, self.n_vars, -1)        # (B, n_vars, max_points)
            masked_values = values_reshaped * expanded_mask.float()
            low_res_grid.scatter_add_(2, expanded_indices, masked_values)
            count_grid.scatter_add_(2, linear_indices.unsqueeze(1), batch_masks.float().unsqueeze(1))
            
            normalized_grid = low_res_grid / count_grid.clamp(min=1.0)
            vmean_expanded = batch_vmeans.unsqueeze(2)  # (B, n_vars, 1)
            mask_grid = (count_grid == 0).float()         # (B, 1, low_NX*low_NY)
            expanded_mask_grid = mask_grid.expand(-1, self.n_vars, -1)
            final_grid = normalized_grid * (1 - expanded_mask_grid) + vmean_expanded * expanded_mask_grid
            
            low_res_grid_2d = final_grid.view(batch_size, self.n_vars, self.low_NX, self.low_NY)
            high_res_grid = self.upsampler(low_res_grid_2d)
            high_res_grid = high_res_grid[:, :, :self.NX, :self.NY]
            
            Xg_batch = self.Xg.unsqueeze(0).expand(batch_size, self.NX, self.NY)
            Yg_batch = self.Yg.unsqueeze(0).expand(batch_size, self.NX, self.NY)
            dx_batch = self.dx.unsqueeze(0).expand(batch_size)
            dy_batch = self.dy.unsqueeze(0).expand(batch_size)
            
            all_batched_grids.append(high_res_grid)
            all_batched_Xg.append(Xg_batch)
            all_batched_Yg.append(Yg_batch)
            all_batched_dx.append(dx_batch)
            all_batched_dy.append(dy_batch)
        all_raw_grid_states = torch.stack(all_batched_grids, dim=0)
        all_Xg = torch.stack(all_batched_Xg, dim=0)
        all_Yg = torch.stack(all_batched_Yg, dim=0)
        all_dx = torch.stack(all_batched_dx, dim=0)
        all_dy = torch.stack(all_batched_dy, dim=0)
        return all_raw_grid_states, all_Xg, all_Yg, all_dx, all_dy
    
    def forward(self, loc_file, scada_file, timestamps, scaler=None, df=None, loc_df=None):
        return self.process_data(loc_file, scada_file, timestamps, scaler, df, loc_df)

class PhysicsInformedFluidModel(nn.Module):
    def __init__(self, spatial_shape, in_channels=1, hidden_size=16, num_layers=2, 
                 dropout=0.2, num_heads=4, nu=1.5e-5):
        super(PhysicsInformedFluidModel, self).__init__()
        
        self.NX, self.NY = spatial_shape
        self.nu = nu 
                
        self.dynamic_weighting_u = DynamicWeighting(spatial_shape, in_channels, hidden_size, 
                                                   num_layers, dropout, num_heads)
        self.dynamic_weighting_v = DynamicWeighting(spatial_shape, in_channels, hidden_size, 
                                                   num_layers, dropout, num_heads)
        self.dynamic_weighting_p = DynamicWeighting(spatial_shape, in_channels, hidden_size, 
                                                   num_layers, dropout, num_heads)
        
        try:
            from torch.func import scan
            self.has_scan = True
        except ImportError:
            self.has_scan = False
    
    def derivative_x_1st(self, u, dx):
        u_pad = F.pad(u, (2, 2, 0, 0), mode='replicate')
        return F.conv2d(u_pad, kernel_1st_x) / dx

    def derivative_y_1st(self, u, dy):
        u_pad = F.pad(u, (0, 0, 2, 2), mode='replicate')
        return F.conv2d(u_pad, kernel_1st_y) / dy

    def derivative_x_2nd(self, u, dx):
        u_pad = F.pad(u, (2, 2, 0, 0), mode='replicate')
        return F.conv2d(u_pad, kernel_2nd_x) / (dx ** 2)

    def derivative_y_2nd(self, u, dy):
        u_pad = F.pad(u, (0, 0, 2, 2), mode='replicate')
        return F.conv2d(u_pad, kernel_2nd_y) / (dy ** 2)

    def divergence_2d(self, u, v, dx, dy):
        du_dx = self.derivative_x_1st(u, dx)
        dv_dy = self.derivative_y_1st(v, dy)
        return du_dx + dv_dy

    def apply_laplacian(self, u, dx, dy):
        p_xx = self.derivative_x_2nd(u, dx)
        p_yy = self.derivative_y_2nd(u, dy)
        return p_xx + p_yy
    
    def compute_interior_residual(self, p, rhs_inner, dx2, dy2):
        top    = p[:, :, :-2, 1:-1]
        bottom = p[:, :, 2:, 1:-1]
        left   = p[:, :, 1:-1, :-2]
        right  = p[:, :, 1:-1, 2:]
        residual = (top / dx2 + bottom / dx2 + left / dy2 + right / dy2) - rhs_inner
        return residual

    def compute_full_residual(self, p, rhs, dx2, dy2):
        p_pad = F.pad(p, (1, 1, 1, 1), mode='replicate')
        B, C, H, W = p.shape
        interior = p[:, :, 1:-1, 1:-1]
        top    = p_pad[:, :, 1:H-1, 2:W]
        bottom = p_pad[:, :, 3:H+1, 2:W]
        left   = p_pad[:, :, 2:H, 1:W-1]
        right  = p_pad[:, :, 2:H, 3:W+1]

        Lp = (top + bottom) / dx2 + (left + right) / dy2 - 2.0 * (1.0/dx2 + 1.0/dy2) * interior
        return Lp - rhs[:, :, 1:-1, 1:-1]
    
    def build_Mx(self, m, dt_step):
        i = torch.arange(m, device=DEVICE).unsqueeze(1)
        j = torch.arange(m, device=DEVICE).unsqueeze(0)
        diff = j - i
        mask = diff >= 0
        dt_power = dt_step ** diff.float()
        fact = torch.tensor([math.factorial(n) for n in range(m)], device=DEVICE, dtype=torch.float32)
        fact_matrix = fact[diff.clamp(min=0)]
        Mx = torch.where(mask, dt_power / fact_matrix, torch.tensor(0.0, device=DEVICE))
        return Mx
    
    def solve_poisson_pressure(self,div_u, rho, dx, dy, max_iter=1000, tol=1e-6, omega=1.7, check_interval=20):
        device = DEVICE
        p = torch.zeros_like(div_u, device=device)
        rhs = -rho * div_u  
        dx2 = dx * dx
        dy2 = dy * dy
        coef = 1.0 / (2.0 * (1.0/dx2 + 1.0/dy2))
        
        B, C, H, W = p.shape
        H_in, W_in = H - 2, W - 2  
        iy = torch.arange(H_in, device=device)
        ix = torch.arange(W_in, device=device)
        grid_i, grid_j = torch.meshgrid(iy, ix, indexing='ij')
        
        red_mask = ((grid_i + grid_j) % 2 == 0)  # shape: [H_in, W_in]
        red_mask = red_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H_in, W_in)
        black_mask = ~red_mask  
        rhs_inner = rhs[:, :, 1:-1, 1:-1]

        for it in range(max_iter):
            p_old = p.clone()
            p_in = p[:, :, 1:-1, 1:-1]  # shape: [B, C, H_in, W_in]
            residual = self.compute_interior_residual(p, rhs_inner, dx2, dy2)
            
            p_in[red_mask] = (1.0 - omega) * p_in[red_mask] + omega * coef * residual[red_mask]
            
            residual = self.compute_interior_residual(p, rhs_inner, dx2, dy2)
            p_in[black_mask] = (1.0 - omega) * p_in[black_mask] + omega * coef * residual[black_mask]
            
            if (it + 1) % check_interval == 0 or it == max_iter - 1:
                full_res = self.compute_full_residual(p, rhs, dx2, dy2)
                res_norm = torch.norm(full_res)
                rel_change = torch.norm(p - p_old) / (torch.norm(p) + 1e-10)
                # print(f"Iteration {it+1:4d}, PDE Residual norm: {res_norm.item():.6e}, Relative change: {rel_change.item():.6e}")
                if res_norm.item() < tol or rel_change.item() < tol:
                    break

        return p.detach()
    
    def update_uv(self,u, v, p, rho, dx, dy, dt, m=4):
        dt_step = dt / m  
        def f(u_cur, v_cur):
            du_dx = self.derivative_x_1st(u_cur, dx)
            du_dy = self.derivative_y_1st(u_cur, dy)
            dv_dx = self.derivative_x_1st(v_cur, dx)
            dv_dy = self.derivative_y_1st(v_cur, dy)
            #print("self.derivative_x_2nd(u_cur, dx).shape:",self.derivative_x_2nd(u_cur, dx).shape)
            #print("self.derivative_y_2nd(u_cur, dy).shape:",self.derivative_y_2nd(u_cur, dy).shape)
            lap_u = self.derivative_x_2nd(u_cur, dx) + self.derivative_y_2nd(u_cur, dy)
            lap_v = self.derivative_x_2nd(v_cur, dx) + self.derivative_y_2nd(v_cur, dy)
            dp_dx = self.derivative_x_1st(p, dx)
            dp_dy = self.derivative_y_1st(p, dy)
            
            adv_u = -(u_cur * du_dx + v_cur * du_dy)
            adv_v = -(u_cur * dv_dx + v_cur * dv_dy)
            visc_u = self.nu * lap_u
            visc_v = self.nu * lap_v
            gradp_u = - dp_dx / rho
            gradp_v = - dp_dy / rho
            return adv_u + gradp_u + visc_u, adv_v + gradp_v + visc_v
        
        if self.has_scan:
            from torch.func import scan
            def euler_step(state, _):
                u_state, v_state = state
                k_u, k_v = f(u_state, v_state)
                new_state = (u_state + dt_step * k_u, v_state + dt_step * k_v)
                
                return new_state, (k_u, k_v)
            initial_state = (u, v)
            xs = torch.arange(m, device=DEVICE) 
            final_state, (k_stack_u, k_stack_v) = scan(euler_step, xs, initial_state)
           
        else:
            k_list_u = []
            k_list_v = []
            u_temp = u
            v_temp = v
            for i in range(m):
                k_u, k_v = f(u_temp, v_temp)
                k_list_u.append(k_u)
                k_list_v.append(k_v)
                u_temp = u_temp + dt_step * k_u
                v_temp = v_temp + dt_step * k_v
            k_stack_u = torch.stack(k_list_u, dim=0)
            k_stack_v = torch.stack(k_list_v, dim=0)

        Mx = self.build_Mx(m, dt_step)  # shape (m, m)
        weight = Mx[0, :].view(m, 1, 1, 1, 1)  # shape (m, 1, 1, 1)

        update_u = (weight * k_stack_u).sum(dim=0)
        update_v = (weight * k_stack_v).sum(dim=0)

        u_new = u + update_u
        v_new = v + update_v
        return u_new, v_new
    
    def forward(self, u_history, v_history , p_history ,rho_avg , dx, dy):        
        composite_preds = []
        
        #print("u_history.shape:",u_history.shape)
        #print("v_history.shape:",v_history.shape)
        #print("p_history.shape:",p_history.shape)
        #print("rho_avg.shape:",rho_avg.shape)

        for n in range(T_out):
            u_avg = self.dynamic_weighting_u(u_history)
            v_avg = self.dynamic_weighting_v(v_history)
            p_avg = self.dynamic_weighting_p(p_history)
            
            #print("u_avg.shape:",u_avg.shape)
            #print("v_avg.shape:",v_avg.shape)
            #print("p_avg.shape:",p_avg.shape)

            u_pred, v_pred = self.update_uv(u_avg, v_avg, p_avg, rho_avg, dx, dy, dt_sec)
            
            div_pred = self.divergence_2d(u_pred, v_pred, dx, dy)
            phi = self.solve_poisson_pressure(div_pred, rho_avg, dx, dy)
            
            grad_phi_x = self.derivative_x_1st(phi, dx)
            grad_phi_y = self.derivative_y_1st(phi, dy)
            
            u_final = u_pred - grad_phi_x / rho_avg
            v_final = v_pred - grad_phi_y / rho_avg
            
            new_speed = torch.sqrt(u_final**2 + v_final**2)
            
            u_history = u_history[:, 1:, :, :]
            v_history = v_history[:, 1:, :, :]
            p_history = p_history[:, 1:, :, :]
            
            u_history = torch.cat([u_history, u_final], dim=1)
            v_history = torch.cat([v_history, v_final], dim=1)
            p_history = torch.cat([p_history, (p_avg + phi)], dim=1)
            
            stacked = torch.cat([new_speed, u_final, v_final], dim=1)
            composite_preds.append(stacked)
        
        composite_preds = torch.stack(composite_preds, dim=0)
        composite_preds = composite_preds.permute(1, 0, 2, 3, 4)
        return composite_preds

class _ComplexMapping(nn.Module): 
    def __init__(self, hidden_dim=32, grid_shape=(GRID_SHAPE[0], GRID_SHAPE[1]), in_channels=19, loc_file = None):
        super(_ComplexMapping, self).__init__()
        self.hidden_dim = hidden_dim
        self.grid_shape = grid_shape
        NX, NY = grid_shape

        self.conv3 = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1).to(DEVICE)
        self.conv5 = nn.Conv2d(in_channels, hidden_dim, kernel_size=5, padding=2).to(DEVICE)
        self.conv7 = nn.Conv2d(in_channels, hidden_dim, kernel_size=7, padding=3).to(DEVICE)
        self.bn = nn.BatchNorm2d(hidden_dim).to(DEVICE)
        self.relu = nn.ReLU().to(DEVICE)
        self.fuse_conv = nn.Conv2d(hidden_dim * 3, hidden_dim, kernel_size=1).to(DEVICE)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True).to(DEVICE)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2).to(DEVICE)
        self.pos_encoding = nn.Parameter(torch.randn(NX * NY, hidden_dim)).to(DEVICE)

        self.query_proj = nn.Linear(2, hidden_dim).to(DEVICE)
        self.cross_attn1 = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True).to(DEVICE)
        self.cross_attn2 = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True).to(DEVICE)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ).to(DEVICE)
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(DEVICE)

        df_loc = pd.read_csv(loc_file)
        points = df_loc[['x', 'y']].values
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        norm_x = 2 * (points[:, 0] - x_min) / (x_max - x_min + 1e-8) - 1 
        norm_y = 2 * (points[:, 1] - y_min) / (y_max - y_min + 1e-8) - 1
        norm_coords = np.stack([norm_x, norm_y], axis=1)  # shape [N, 2]
        self.register_buffer("norm_coords_tensor", torch.tensor(norm_coords, dtype=torch.float32))
    
    def forward(self, wind_speed):
        B1, T1, C1, H1, W1 = wind_speed.shape
        grid = wind_speed.reshape(B1 * T1, C1, H1, W1).to(DEVICE)
        station_coords = self.norm_coords_tensor.unsqueeze(0).repeat(B1 * T1, 1, 1).to(DEVICE)
        B, C, H, W = grid.shape
        feat3 = self.relu(self.bn(self.conv3(grid))).to(DEVICE)
        feat5 = self.relu(self.bn(self.conv5(grid))).to(DEVICE)
        feat7 = self.relu(self.bn(self.conv7(grid))).to(DEVICE)
        multi_feat = torch.cat([feat3, feat5, feat7], dim=1)
        multi_feat = multi_feat.to(DEVICE)
        fused_feat = self.relu(self.fuse_conv(multi_feat))
        feat_flat = fused_feat.view(B, self.hidden_dim, -1).permute(0, 2, 1)
        feat_flat = feat_flat + self.pos_encoding.unsqueeze(0)
        feat_flat = self.transformer(feat_flat)
        queries = self.query_proj(station_coords).to(DEVICE)
        attn_out1, _ = self.cross_attn1(query=queries, key=feat_flat, value=feat_flat)
        queries = queries + attn_out1 
        attn_out2, _ = self.cross_attn2(query=queries, key=feat_flat, value=feat_flat)
        queries = queries + attn_out2
        ffn_out = self.ffn(queries)
        queries = queries + ffn_out
        out = self.out_mlp(queries)
        return out.view(B1, T1, n_turbines, 1)
    
def compute_moist_density(Sp, T2m, RelH):
    R_d = 287.058  
    R_v = 461.5    
    g = 9.81
    T_k = T2m + 273.15
    p_corr = Sp * torch.exp(-g * 1500 / (R_d * T_k))
    e_s = 611.2 * torch.exp((17.67 * T2m) / (T2m + 243.5))
    e = RelH  * e_s
    p_dry = p_corr - e
    rho = p_dry / (R_d * T_k) + e / (R_v * T_k)
    return rho, p_corr

class GaussianBlur(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0):
        super(GaussianBlur, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.padding = kernel_size // 2
        x = torch.arange(-(kernel_size // 2), (kernel_size // 2) + 1, dtype=torch.float32)
        y = torch.arange(-(kernel_size // 2), (kernel_size // 2) + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        kernel = torch.exp(-(xx.pow(2) + yy.pow(2)) / (2 * sigma**2))
        self.base_kernel = kernel / kernel.sum()
    
    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        reshape_back = lambda o: o.reshape(B, T, C, H, W)  # [B, T, C, H, W]
        base_kernel = self.base_kernel.to(DEVICE)
        weight = base_kernel.expand(C, 1, self.kernel_size, self.kernel_size).to(DEVICE)
        output = F.conv2d(
            x, 
            weight, 
            padding=self.padding,
            groups=C 
        )
        output = reshape_back(output)
        return output
    
class Phy_model(nn.Module): 
    def __init__(self):
        super(Phy_model, self).__init__()
        self.grid_model = GridDataProcessor(GRID_SHAPE,DEVICE).to(DEVICE)
        self.mapping_model = _ComplexMapping(hidden_dim=32,grid_shape=(GRID_SHAPE[0], GRID_SHAPE[1]),in_channels=1,loc_file=loc_csv).to(DEVICE)
        self.physical_model = PhysicsInformedFluidModel(GRID_SHAPE, in_channels=1, hidden_size=16, num_layers=2,dropout=0.2, num_heads=4, nu=1.5e-5).to(DEVICE)
        self.gaussian_blur = GaussianBlur(kernel_size=5, sigma=1.0).to(DEVICE)

    def forward(self, sample, df_scada, df_loc, scaler):
        raw_grid_state, Xg, Yg, dx, dy, global_mean, global_std = self.grid_model(loc_csv, scada_csv, sample["input_tsp"], scaler=scaler, df=df_scada, loc_df=df_loc)
        dx = dx.clone().detach().to(DEVICE).float()
        dy = dy.clone().detach().to(DEVICE).float()
        dx = torch.mean(dx)
        dy = torch.mean(dy)
        
        #branch1_start = time.perf_counter()

        smoothed_raw_grid_state = self.gaussian_blur(raw_grid_state)
        
        #branch1_end = time.perf_counter()
        #print("gauss:",branch1_end - branch1_start)

        u0 = smoothed_raw_grid_state[:,:,1,:,:]
        v0 = smoothed_raw_grid_state[:,:,2,:,:]
        Sp0 = smoothed_raw_grid_state[:,:,3,:,:]
        T2m0 = smoothed_raw_grid_state[:,:,4,:,:] - 9
        RelH0 = smoothed_raw_grid_state[:,:,5,:,:]
        rho0, pz0 = compute_moist_density(Sp0, T2m0, RelH0)

        u_history = u0
        v_history = v0
        p_history = pz0
        rho_avg = torch.mean(rho0, dim=1)

        rho_avg = rho_avg.unsqueeze(1)

        composite_preds = self.physical_model(u_history,v_history,p_history,rho_avg,dx,dy).to(DEVICE)

        mean_std_mapping = {
            0: (0, 0),
            1: (17, 17),
            2: (18, 18)
        }
        
        for c in range(composite_preds.shape[2]):
            if c in mean_std_mapping:
                mean_idx, std_idx = mean_std_mapping[c]
                composite_preds[:, :, c, :, :] = (composite_preds[:, :, c, :, :] - global_mean[mean_idx]) / (global_std[std_idx] + 1e-6)
        
        wind_img = composite_preds[ :, :, 0 , : , :]  
        wind_img = wind_img.unsqueeze(2).to(DEVICE)
        # print("wind_img.shape:",wind_img.shape)
        fused_pred = self.mapping_model(wind_img).to(DEVICE)
        return fused_pred.permute(1,0,2,3)

