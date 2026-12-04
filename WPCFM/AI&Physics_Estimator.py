import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math
from sklearn.preprocessing import StandardScaler
DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")
NUM_LABELS = 5     
n_turbines = 134  
T_in = 12
T_out = 6 
batch_size = 64

class WindForecastDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, T_in, T_out, scaler=None):
        df = pd.read_csv(csv_path)
        df['Tmstamp'] = pd.to_datetime(df['Tmstamp'], format="%Y-%m-%d %H:%M:%S")
        df.sort_values(by=['Tmstamp', 'TurbID'], inplace=True)
        self.df = df
        self.T_in = T_in
        self.T_out = T_out
        self.timestamps = np.sort(df['Tmstamp'].unique())  
        self.data_by_ts = {ts: group for ts, group in df.groupby('Tmstamp')}  
        self.num_samples = len(self.timestamps) - (T_in + T_out) + 1
        
        all_scada_feats = df.iloc[:, 2:21].values.astype(np.float32)
        if scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(all_scada_feats) 
        else:
            self.scaler = scaler  
        self.global_mean = self.scaler.mean_  
        self.global_std = self.scaler.scale_  
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):

        ts_input = self.timestamps[idx: idx+self.T_in]
        ts_target = self.timestamps[idx+self.T_in: idx+self.T_in+self.T_out]
        ts_input = [pd.Timestamp(ts) for ts in ts_input]
        ts_target = [pd.Timestamp(ts) for ts in ts_target]
        input_features = [] 
        turb_ids_list = []
        label_list = []
        label_target_list = []
        historical_power_list = [] 
        future_wind_speed_list = []
        for ts in ts_input:
            group = self.data_by_ts[ts].sort_values('TurbID')
            scada_feats = group.iloc[:, 2:21].values.astype(np.float32) 
            scada_feats = self.scaler.transform(scada_feats) 
            scada_feats = np.delete(scada_feats, 15, axis=1)  
            labels = group.iloc[:, -1].values.astype(np.int64) 
            hour = ts.hour 
            weekday = ts.weekday()
            hour_norm = hour / 24.0 * 2 * math.pi
            weekday_norm = weekday / 7.0 * 2 * math.pi
            time_embed = np.array([math.sin(hour_norm), math.cos(hour_norm),
                                   math.sin(weekday_norm), math.cos(weekday_norm)], dtype=np.float32)
            time_embed = np.tile(time_embed, (n_turbines, 1))  
            feat = np.concatenate([scada_feats, time_embed], axis=1)  
            input_features.append(torch.tensor(feat, dtype=torch.float32))
            turb_ids_list.append(torch.tensor(group['TurbID'].values.astype(np.int64) - 1, dtype=torch.long))
            label_list.append(torch.tensor(labels, dtype=torch.long))
            historical_power = group.iloc[:, 17].values.astype(np.float32)  
            historical_power_norm = (historical_power - self.global_mean[15]) / (self.global_std[15] + 1e-6)
            historical_power_list.append(torch.tensor(historical_power_norm, dtype=torch.float32)) 
            
        target_values = []
        for ts in ts_target:
            group = self.data_by_ts[ts].sort_values('TurbID')
            target = group.iloc[:, 17].values.astype(np.float32)  
            target_norm = (target - self.global_mean[15]) / (self.global_std[15] + 1e-6) 
            target_values.append(torch.tensor(target_norm, dtype=torch.float32))
            future_wind_speed = group.iloc[:, 2].values.astype(np.float32)  
            future_wind_speed_norm = (future_wind_speed - self.global_mean[0]) / (self.global_std[0] + 1e-6)  
            future_wind_speed_list.append(torch.tensor(future_wind_speed_norm, dtype=torch.float32))
            labels = group.iloc[:, -1].values.astype(np.int64) 
            label_target_list.append(torch.tensor(labels, dtype=torch.long))

        input_feats_seq = torch.stack(input_features, dim=0)  
        turb_ids_seq = torch.stack(turb_ids_list, dim=0)        
        label_seq = torch.stack(label_list, dim=0)              
        target_seq = torch.stack(target_values, dim=0)           
        future_wind_speed_seq = torch.stack(future_wind_speed_list, dim=0) 
        historical_power_seq = torch.stack(historical_power_list, dim=0)  
        label_target_seq = torch.stack(label_target_list, dim=0)
        sample = {
            'input_feats': input_feats_seq, 
            'turb_ids': turb_ids_seq,       
            'labels': label_seq,           
            'target': target_seq,         
            'target_ts': str(ts_input[-1]),
            'future_wind_speed': future_wind_speed_seq,
            'historical_power': historical_power_seq, 
            'labels_target': label_target_seq  
        }
        return sample

class Encoder(nn.Module): 
    def __init__(self, input_dim, hidden_dim, num_layers=1, transformer_layers=1, nhead=4, dropout=0.3):
        super(Encoder, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dropout=0.2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.layernorm = nn.LayerNorm(hidden_dim)
        self.fusion_layer = nn.Linear(2 * hidden_dim, hidden_dim)  
        self.dropout_layer = nn.Dropout(dropout) 

    def forward(self, x):
        gru_out, hidden = self.gru(x)  # (B, T, hidden_dim)
        trans_in = gru_out.permute(1, 0, 2)  # (T, B, hidden_dim)
        trans_out = self.transformer(trans_in)  # (T, B, hidden_dim)
        trans_out = trans_out.permute(1, 0, 2)  # (B, T, hidden_dim)
        combined_out = torch.cat([gru_out, trans_out], dim=-1)  # (B, T, 2*hidden_dim)
        fused_out = self.fusion_layer(combined_out)  # (B, T, hidden_dim)
        final_out = self.layernorm(gru_out + fused_out)
        final_out = self.dropout_layer(final_out)
        return final_out, hidden

class TCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None, dilation=1, dropout=0.2):
        super(TCNLayer, self).__init__()
        if padding is None:
            padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation
        )
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x):
        x = x.to(DEVICE)
        residual = x
        out = self.conv(x)
        out = self.relu(out)
        out = self.norm(out)
        if self.skip is not None:
            residual = self.skip(residual)
        out = out + residual  
        out = self.dropout(out)
        return out

class TCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, num_layers=2, dropout=0.2):
        super(TCN, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(
                TCNLayer(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=2**i,
                    dropout=dropout  
                )
            )
            in_channels = out_channels
        self.tcn = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim() == 3:
            x = x.permute(0, 2, 1).contiguous()
        x = self.tcn(x)
        x = self.dropout(x)
        if x.dim() == 3:
            x = x.permute(0, 2, 1).contiguous()
        return x
    
class CrossAttentionFusion(nn.Module):
    def __init__(self, query_dim, hidden_dim, num_heads=4, dropout=0.1):
        super(CrossAttentionFusion, self).__init__()
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query, key_value):
        B, T, n, _ = query.shape
        query_reshape = query.reshape(B, T * n, -1)      # (B, T*n, query_dim)
        key_value_reshape = key_value.reshape(B, T * n, -1)  # (B, T*n, hidden_dim)
        query_proj = self.query_proj(query_reshape)     # (B, T*n, hidden_dim)
        attn_out, _ = self.cross_attn(query_proj, key_value_reshape, key_value_reshape)
        attn_out = self.norm(query_proj + attn_out)  # (B, T*n, hidden_dim)
        attn_out = attn_out.reshape(B, T, n, -1)
        return attn_out
    
class ConditionEnhancementModule(nn.Module):
    def __init__(self, feature_dim, condition_dim, output_dim, num_heads=4, dropout=0.2):
        super(ConditionEnhancementModule, self).__init__()
        self.feature_projection = nn.Linear(feature_dim, output_dim)
        self.condition_projection = nn.Linear(condition_dim, output_dim)
        self.film_gamma = nn.Linear(condition_dim, output_dim)
        self.film_beta = nn.Linear(condition_dim, output_dim)
        self.self_attention = nn.MultiheadAttention(
            embed_dim=output_dim, 
            num_heads=num_heads, 
            dropout=dropout
        )
        self.ffn = nn.Sequential(
            nn.Linear(output_dim, output_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 4, output_dim)
        )
        self.norm1 = nn.LayerNorm(output_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.norm3 = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(output_dim * 2, output_dim)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, features, conditions):
        B, T_out, n, _ = features.shape
        _, T_in, _, _ = conditions.shape
        features_flat = features.reshape(B*T_out*n, -1)
        projected_features = self.feature_projection(features_flat)  # [B*T_out*n, output_dim]
        if T_in != T_out:
            if T_in >= T_out:
                conditions = conditions[:, -T_out:, :, :] 
        conditions_flat = conditions.reshape(B*T_out*n, -1)
        projected_conditions = self.condition_projection(conditions_flat)  # [B*T_out*n, output_dim]
        gamma = self.film_gamma(conditions_flat)  # [B*T_out*n, output_dim]
        beta = self.film_beta(conditions_flat)  # [B*T_out*n, output_dim]
        modulated_features = (1 + gamma) * projected_features + beta  # [B*T_out*n, output_dim]
        gate_input = torch.cat([modulated_features, projected_conditions], dim=-1)  # [B*T*n, output_dim*2]
        gate_value = self.sigmoid(self.gate(gate_input))  # [B*T*n, output_dim]
        fused_features = gate_value * modulated_features + (1 - gate_value) * projected_conditions  # [B*T*n, output_dim]
        fused_features = self.norm1(fused_features)  # [B*T*n, output_dim]
        fused_features = fused_features.reshape(B, T_out, n, -1)
        fused_features_n = fused_features.permute(0, 1, 3, 2).reshape(B*T_out, -1, n).permute(2, 0, 1)  
        attn_output_n, _ = self.self_attention(fused_features_n, fused_features_n, fused_features_n)
        attn_output = attn_output_n.permute(1, 2, 0).reshape(B, T_out, -1, n).permute(0, 1, 3, 2)
        fused_features = fused_features + self.dropout(attn_output)
        fused_features_flat = fused_features.reshape(B*T_out*n, -1)
        fused_features_flat = self.norm2(fused_features_flat)
        ffn_output = self.ffn(fused_features_flat)  # [B*T*n, output_dim]
        enhanced_features = fused_features_flat + self.dropout(ffn_output)  # [B*T*n, output_dim]
        enhanced_features = self.norm3(enhanced_features)  # [B*T*n, output_dim]
        enhanced_features = enhanced_features.reshape(B, T_out, n, -1)  # [B, T_out, n, output_dim]
        return enhanced_features

class TemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(TemporalPositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        self.d_model = d_model
        
    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len]
        return x

class SpatioTemporalAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, dropout=0.2):
        super(SpatioTemporalAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.spatial_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.norm_temporal = nn.LayerNorm(hidden_dim)
        self.norm_spatial = nn.LayerNorm(hidden_dim)
        self.cross_temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.gate_layer = nn.Linear(2 * hidden_dim, hidden_dim)
        self.norm_cross_temporal = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, history_x=None):
        x_processed = self._apply_temporal_attention(x)
        x_processed = self._apply_spatial_attention(x_processed)
        x_processed = self._apply_cross_temporal_fusion(x_processed, history_x)
        return x_processed
    
    def _apply_temporal_attention(self, x):
        B, T, N, D = x.shape
        x_time = x.permute(0, 2, 1, 3).contiguous().reshape(B * N, T, D)
        x_time = x_time.permute(1, 0, 2)  # (T, B*N, D)
        temp_attn, _ = self.temporal_attention(x_time, x_time, x_time)
        temp_out = self.norm_temporal(x_time + temp_attn)
        temp_out = temp_out.permute(1, 0, 2).reshape(B, N, T, D).permute(0, 2, 1, 3)
        return temp_out
    
    def _apply_spatial_attention(self, x):
        B, T, N, D = x.shape
        x_space = x.reshape(B * T, N, D).permute(1, 0, 2)  # (N, B*T, D)
        spat_attn, _ = self.spatial_attention(x_space, x_space, x_space)
        spat_out = self.norm_spatial(x_space + spat_attn) 
        spat_out = spat_out.permute(1, 0, 2).reshape(B, T, N, D)
        return spat_out
    
    def _apply_cross_temporal_fusion(self, current_x, history_x):
        B, T_curr, N, D = current_x.shape
        _, T_hist, _, _ = history_x.shape
        query = current_x.permute(1, 0, 2, 3).reshape(T_curr, B * N, D)
        key_value = history_x.permute(1, 0, 2, 3).reshape(T_hist, B * N, D)
        cross_attn, _ = self.cross_temporal_attention(
            query=query, key=key_value, value=key_value
        )
        cross_attn = cross_attn.reshape(T_curr, B, N, D).permute(1, 0, 2, 3)
        fusion_input = torch.cat([current_x, cross_attn], dim=-1)  # [B, T, N, 2*D]
        gate = torch.sigmoid(self.gate_layer(fusion_input))  # [B, T, N, D]
        fused_output = gate * cross_attn + (1 - gate) * current_x
        output = current_x + self.dropout(fused_output)
        output = self.norm_cross_temporal(output)
        return output

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim, context_dim):
        super(AttentionLayer, self).__init__()
        self.attn_fc = nn.Linear(hidden_dim, context_dim)
        self.device = DEVICE
        self.dropout = nn.Dropout(0.2)

    def forward(self, hidden_state, context):#[B*n_turbines, hidden_dim],[B, n_turbines, hidden_dim] , [4, 134, 23]
        hidden_state = hidden_state.to(DEVICE)
        context = context.to(DEVICE)
        B, hidden_dim = hidden_state.shape
        if context.device != self.device:
            context = context.to(self.device)
        _, _, context_dim = context.shape
        hidden_state = hidden_state.reshape(batch_size, n_turbines, hidden_dim)#[32,134,128]
        if hidden_dim != context_dim:
            hidden_state = self.attn_fc(hidden_state)
        attn_scores = torch.bmm(hidden_state, context.permute(0, 2, 1))  # (B, n_turbines, n_turbines)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, n_turbines, n_turbines)
        weighted_context = torch.bmm(attn_weights, context)  # (B, n_turbines, context_dim)
        weighted_context = self.dropout(weighted_context) 
        return weighted_context
    
class DataDrivenPowerPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_turbines, T_out, batch_size):
        super(DataDrivenPowerPredictor, self).__init__()    
        self.tcnx = TCN(in_channels=input_dim, out_channels=input_dim, kernel_size=3, num_layers=2, dropout=0.2).to(DEVICE)
        self.tcnp = TCN(in_channels=1, out_channels=1, kernel_size=3, num_layers=2, dropout=0.2).to(DEVICE)
        self.tcnw = TCN(in_channels=1, out_channels=1, kernel_size=3, num_layers=2, dropout=0.2).to(DEVICE)
        self.encoder_x = Encoder(input_dim, hidden_dim, num_layers=2, transformer_layers=1, nhead=4).to(DEVICE)
        self.encoder_p = Encoder(1, hidden_dim, num_layers=2, transformer_layers=1, nhead=4).to(DEVICE)
        self.encoder_w = Encoder(1, hidden_dim, num_layers=2, transformer_layers=1, nhead=4).to(DEVICE)       
        self.decoder = nn.LSTM(hidden_dim * T_in // T_out, hidden_dim, num_layers=3, batch_first=True, bidirectional=True).to(DEVICE)
        self.fc = nn.Linear(2 * hidden_dim, 1).to(DEVICE)
        self.turb_id_embedding = nn.Embedding(n_turbines, hidden_dim).to(DEVICE)
        self.label_embedding = nn.Embedding(NUM_LABELS, hidden_dim).to(DEVICE)
        self.cross_attn_fusion = CrossAttentionFusion(query_dim=192, hidden_dim=64, num_heads=4, dropout=0.2).to(DEVICE)
        self.spatio_temporal_attention = SpatioTemporalAttention(64, num_heads=4, dropout=0.2).to(DEVICE)
        self.hidden_dim = hidden_dim  
        self.condition_dim = 128
        self.condition_module_hist = ConditionEnhancementModule(
            feature_dim=self.hidden_dim,
            condition_dim=self.condition_dim,
            output_dim=self.hidden_dim,
            num_heads=4,
            dropout=0.2
        )
        self.condition_module_wind = ConditionEnhancementModule(
            feature_dim=self.hidden_dim,
            condition_dim=self.condition_dim,
            output_dim=self.hidden_dim,
            num_heads=4,
            dropout=0.2
        )
        self.temporal_encoding_hist = TemporalPositionalEncoding(
            d_model=self.hidden_dim,
            max_len=T_in
        )
        self.temporal_encoding_wind = TemporalPositionalEncoding(
            d_model=self.hidden_dim,
            max_len=T_out
        )
        self.fusion_norm_hist = nn.LayerNorm(self.hidden_dim)
        self.fusion_norm_wind = nn.LayerNorm(self.hidden_dim)
        self.cross_temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,  
            num_heads=4,  
            dropout=0.2  
        )
        self.context_processing = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        )
        self.final_integration = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim)
        )
        self.hist_encoder = Encoder(23, hidden_dim, num_layers=2, transformer_layers=1, nhead=4).to(DEVICE)
        self.attn_layer = AttentionLayer(hidden_dim=2 * self.decoder.hidden_size, context_dim=self.decoder.hidden_size).to(DEVICE)
        self.n_turbines = n_turbines
        self.T_out = T_out
        self.batch_size = batch_size
        self.skip_linear = nn.Linear(hidden_dim, 64)
        self.input_dim_reduction = nn.Linear(192, 128)
        self.device = DEVICE
        
    def forward(self, input_feats, historical_power, turb_ids, labels, future_wind_speed):
        input_feats = input_feats.to(DEVICE)
        historical_power = historical_power.to(DEVICE)
        future_wind_speed = future_wind_speed.to(DEVICE)
        B, T, n_turbines, _ = input_feats.shape  # (B, T_in, n, feat_dim)
        def flatten_batch(tensor):
            return tensor.permute(0,2,1,3).contiguous().reshape(B*n_turbines, T, -1) 
        input_feats_flat = flatten_batch(input_feats)
        hp_flat = flatten_batch(historical_power.unsqueeze(-1))
        B, T, n_turbines = future_wind_speed.shape
        hw_flat = flatten_batch(future_wind_speed.unsqueeze(-1))  
        x_tcn_input_feats = self.tcnx(input_feats_flat)
        conv_feats_flat = x_tcn_input_feats.reshape(B * n_turbines, T_in,-1)
        x_tcn_hp_feats = self.tcnp(hp_flat)
        conv_hp_flat = x_tcn_hp_feats.reshape(B * n_turbines, T_in,-1)
        x_tcn_hw_feats = self.tcnw(hw_flat)
        conv_hw_flat = x_tcn_hw_feats.reshape(B * n_turbines, T_out,-1)
        output_x, _ = self.encoder_x(conv_feats_flat)  
        output_p, _ = self.encoder_p(conv_hp_flat) 
        output_w, _ = self.encoder_w(conv_hw_flat) 
        def unflatten(tensor, T):
            return tensor.reshape(B, n_turbines, T, -1).permute(0,2,1,3)
        output_x = unflatten(output_x, T_in)      
        output_p = unflatten(output_p, T_in) 
        output_w = unflatten(output_w, T_out)    
        turb_ids = turb_ids.to(DEVICE)
        turb_id_embeds = self.turb_id_embedding(turb_ids).to(DEVICE) 
        labels = labels.to(DEVICE)
        label_embeds = self.label_embedding(labels)         
        historical_power = historical_power.unsqueeze(-1)
        future_wind_speed = future_wind_speed.unsqueeze(-1)
        hist_context = torch.cat([historical_power, input_feats], dim=-1) 
        hist_context = hist_context.permute(0,2,1,3).contiguous().reshape(B*n_turbines, T_in, -1) 
        hist_features = self.hist_encoder(hist_context)
        hist_features = hist_features[0].to(DEVICE)
        turb_condition = torch.cat([turb_id_embeds, label_embeds], dim=-1).to(DEVICE)
        output_w = output_w.permute(0,2,1,3).contiguous().reshape(B*n_turbines, T_out, -1) 
        hist_features_with_time = self.temporal_encoding_hist(hist_features)
        output_w_with_time = self.temporal_encoding_wind(output_w)
        hist_features_with_time = hist_features_with_time.reshape(B,n_turbines, T_in, -1).permute(0,2,1,3) 
        output_w_with_time = output_w_with_time.reshape(B,n_turbines,T_out, -1).permute(0,2,1,3) 
        conditioned_hist = self.condition_module_hist(hist_features_with_time, turb_condition)
        conditioned_wind = self.condition_module_wind(output_w_with_time, turb_condition)
        conditioned_hist = self.fusion_norm_hist(conditioned_hist)#[64, 4, 134, 64]
        conditioned_wind = self.fusion_norm_wind(conditioned_wind)
        conditioned_hist_reshaped = conditioned_hist.permute(1, 0, 2, 3).reshape(T_in, B * n_turbines, self.hidden_dim)
        conditioned_wind_reshaped = conditioned_wind.permute(1, 0, 2, 3).reshape(T_out, B * n_turbines, self.hidden_dim)
        context_output, _ = self.cross_temporal_attention(
            query=conditioned_hist_reshaped,
            key=conditioned_wind_reshaped,
            value=conditioned_wind_reshaped
        )
        context = context_output.reshape(B, n_turbines, T_in, self.hidden_dim).permute(0, 2, 1, 3)
        hist_features = hist_features.reshape(B, n_turbines, T_in, -1).permute(0, 2, 1, 3)
        context_processed = self.context_processing(context)
        context_with_residual = context_processed + hist_features
        final_features = torch.cat([
            hist_features,               
            conditioned_hist,            
            context_with_residual         
        ], dim=-1)
        integrated_features = self.final_integration(final_features)
        context = integrated_features.reshape(B, n_turbines, T_in, -1).permute(0, 2, 1, 3)
        combined_history = torch.cat([output_x, turb_id_embeds, label_embeds], dim=-1)
        combined_history = self.cross_attn_fusion(combined_history,output_p)
        skip_x = self.skip_linear(output_x)
        combined_history = combined_history + skip_x
        output_w = output_w.reshape(B, n_turbines, T_out, -1).permute(0,2,1,3).contiguous() 
        attn_history = self.spatio_temporal_attention(combined_history, output_w)
        decoder_input = attn_history.permute(0,2,1,3).reshape(B * n_turbines, self.T_out, -1)  # (B*n, T_out, 64)
        h = torch.zeros(self.decoder.num_layers * 2, B * n_turbines, self.decoder.hidden_size).to(self.device)
        c = torch.zeros(self.decoder.num_layers * 2, B * n_turbines, self.decoder.hidden_size).to(self.device)
        decoder_output, (h, c) = self.decoder(decoder_input)  # (B*n, T_out, 2 * hidden_dim)
        decoder_output = decoder_output.to(DEVICE)
        predictions = []
        for t in range(self.T_out):
            weighted_context = self.attn_layer(decoder_output[:, t, :], context[:, t, :]).to(DEVICE)  # (B, context_dim)
            weighted_context = weighted_context.reshape(B * n_turbines, -1)
            decoder_input_t = torch.cat([decoder_output[:, t, :], weighted_context], dim=-1).to(self.device)  # (B*n, 2*hidden_dim + context_dim)
            decoder_input_t_reduced = self.input_dim_reduction(decoder_input_t)  # (B*n, 128)
            decoder_output_t, (h, c) = self.decoder(decoder_input_t_reduced.unsqueeze(1), (h.to(self.device), c.to(self.device)))  # (B*n, 1, 2*hidden_dim)
            pred = self.fc(decoder_output_t.squeeze(1))  # (B*n, 1)
            predictions.append(pred)
        pred_tensor = torch.stack(predictions, dim=1)
        output = pred_tensor.reshape(B, n_turbines, self.T_out, 1).permute(0, 2, 1, 3)
        return output

