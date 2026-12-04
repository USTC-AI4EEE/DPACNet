import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from math import pi
from wakegraph import build_wake_graph,aggregate_wake_features

T_in = 12
T_out = 6
batch_size = 128
n_turbines = 134 

K_static = 15      
K_dynamic = 15     
k = 0.06           
r0 = 40.25       
S = pi * r0**2 
rho = 1.225
hub_height = 70.0

DEVICE = torch.device("cuda:" if torch.cuda.is_available() else "cpu")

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
        scada_feats_np = np.stack(scada_feats_list, axis=0)  
        T_in_, n_turbines, feat_dim = scada_feats_np.shape
        
        scada_feats_np_2d = scada_feats_np.reshape(-1, feat_dim)
        scada_feats_np_norm = self.scaler.transform(scada_feats_np_2d)
        scada_feats_np_norm = scada_feats_np_norm.reshape(T_in_, n_turbines, feat_dim)
        scada_feats_normalized = torch.tensor(scada_feats_np_norm, dtype=torch.float32)
        labels_list = [group.iloc[:, -1].values.astype(np.int64) for group in input_groups]
        labels_batch = torch.tensor(np.stack(labels_list, axis=0), dtype=torch.long)

        historical_power_list = [group.iloc[:, 2:21].values[:, 15] for group in input_groups]
        historical_power_batch = torch.tensor(np.stack(historical_power_list, axis=0), dtype=torch.float32)

        turb_ids_list = [group['TurbID'].values.astype(np.int64) - 1 for group in input_groups]
        turb_ids_batch = torch.tensor(np.stack(turb_ids_list, axis=0), dtype=torch.long)

        hours = torch.tensor([pd.Timestamp(ts).hour for ts in ts_input], dtype=torch.float32)
        weekdays = torch.tensor([pd.Timestamp(ts).weekday() for ts in ts_input], dtype=torch.float32)
        hour_norms = (hours / 24.0) * 2 * torch.pi
        weekday_norms = (weekdays / 7.0) * 2 * torch.pi
        
        time_embed = torch.stack([torch.sin(hour_norms), torch.cos(hour_norms),
                                  torch.sin(weekday_norms), torch.cos(weekday_norms)], dim=-1)  
        time_embeds_batch = time_embed.unsqueeze(1).repeat(1, n_turbines, 1)  

        input_feats_batch = torch.cat([scada_feats_normalized, time_embeds_batch], dim=-1)

        target_groups = [self.data_by_ts[pd.Timestamp(ts)].sort_values('TurbID') for ts in ts_target]
        target_list = [group.iloc[:, 2:21].values[:, 0] for group in target_groups]  
        
        target_np = np.stack(target_list, axis=0)  
        target_batch = torch.tensor(target_np, dtype=torch.float32)
        target_normalized_batch = (target_batch - self.global_mean[0]) / (self.global_std[0] + 1e-6)
        
        labels_target_list = [group.iloc[:, -1].values.astype(np.int64) for group in target_groups]
        labels_target_batch = torch.tensor(np.stack(labels_target_list, axis=0), dtype=torch.long)
        
        ts_inputd = [str(pd.Timestamp(ts)) for ts in ts_input]
        ts_inputp = [pd.Timestamp(ts) for ts in ts_input]
        
        sample = {
            'input_feats': input_feats_batch,     
            'turb_ids': turb_ids_batch,             
            'labels': labels_batch,                
            'target': target_normalized_batch,      
            'input_tsd': ts_inputd,
            'input_tsp': str(ts_inputp),
            'historical_power': historical_power_batch,  
            'labels_target':labels_target_batch
        }
        return sample
        
def build_static_graph(df_loc):
    coords = torch.tensor(df_loc[['x', 'y', 'Ele']].values, dtype=torch.float32, device=DEVICE)  
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    dist_matrix = torch.norm(diff, dim=-1)  
    dist_matrix.fill_diagonal_(float('inf'))
    adj_static = torch.zeros_like(dist_matrix, dtype=torch.int32, device=DEVICE)
    topk_indices = torch.topk(dist_matrix, K_static, largest=False).indices  
    adj_static.scatter_(1, topk_indices, 1)
    adj_statics = adj_static.unsqueeze(0).repeat(batch_size , 1, 1)
    return adj_statics.to(DEVICE)

def build_semantic_graph(input_feats):
    wind_speed_seq = input_feats[:, :, :, 0]  
    diffs = wind_speed_seq[:, 1:, :] - wind_speed_seq[:, :-1, :]  
    norms = torch.norm(diffs, dim=1, keepdim=True) + 1e-8  
    normalized_diffs = diffs / norms  
    sim_matrix = torch.matmul(normalized_diffs.transpose(1, 2), normalized_diffs) 
    adj_semantic = torch.zeros_like(sim_matrix, dtype=torch.int32, device=DEVICE)  
    topk_indices = torch.topk(sim_matrix, K_dynamic, dim=-1, largest=True).indices  
    adj_semantic.scatter_(2, topk_indices, 1).to(DEVICE)  
    return adj_semantic.to(DEVICE)

class DMST(nn.Module):
    def __init__(self, n_turbines, input_dim, hidden_dim, output_dim, turbine_embedding_dim=5, other_feature_dim=22, wake_feature_dim=20, dropout_p=0.2):
        super(DMST, self).__init__()
        self.dropout_p = dropout_p
        self.dropout = nn.Dropout(dropout_p)
        self.n_turbines = n_turbines
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.turbine_embedding = nn.Embedding(n_turbines, turbine_embedding_dim)
        self.pos_encoding = nn.Linear(3, hidden_dim // 2) 
        feat_dim = input_dim * 3 + turbine_embedding_dim + hidden_dim + 1
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        self.gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(2*hidden_dim, hidden_dim)
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=8, 
            dropout=dropout_p
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),  
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.gru_encoder = nn.GRU(
            hidden_dim, 
            hidden_dim, 
            num_layers=4, 
            dropout=dropout_p, 
            bidirectional=True,  
            batch_first=True
        )
        self.bidir_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.long_term_memory = nn.Linear(hidden_dim, hidden_dim)
        self.short_term_memory = nn.Linear(hidden_dim, hidden_dim)
        self.memory_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gru_decoder = nn.GRU(
            hidden_dim + input_dim + turbine_embedding_dim + hidden_dim + 1 + hidden_dim // 2 , 
            hidden_dim, 
            num_layers=4, 
            dropout=dropout_p, 
            batch_first=True
        )
        self.correction_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.seasonal_encoder = nn.Linear(hidden_dim, hidden_dim)
        self.trend_encoder = nn.Linear(hidden_dim, hidden_dim)
        self.fusion_layer = nn.Linear(hidden_dim * 3, hidden_dim)
        self.other_encoder = nn.Sequential(
            nn.Linear(other_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        self.wake_encoder = nn.Sequential(
            nn.Linear(wake_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        self.gate_layer = nn.Linear(hidden_dim * 2, 2)

    def forward(self, wind_feats, adj_static, adj_semantic, adj_wake, turb_ids, other_features, wake_features,labels, coords):
        batch_size, seq_len, n_turbines, input_dim = wind_feats.size()
        pos_encoded = self.pos_encoding(coords) 
        pos_encoded = pos_encoded.unsqueeze(0).expand(batch_size * seq_len, -1, -1)  
        turbine_embeddings = self.turbine_embedding(turb_ids) 
        turbine_embeddings = turbine_embeddings.view(batch_size * seq_len, n_turbines, -1) 
        wind_feats_flat = wind_feats.view(batch_size * seq_len, n_turbines, input_dim)  
        other_features_flat = other_features.view(batch_size * seq_len, n_turbines, -1)
        wake_features_flat  = wake_features.view(batch_size * seq_len, n_turbines, -1)

        encoded_other = self.other_encoder(other_features_flat) 
        encoded_wake  = self.wake_encoder(wake_features_flat)     

        gate_input = torch.cat([encoded_other, encoded_wake], dim=-1)  # [B*seq, n_turbines, 2*hidden_dim]
        gate_logits = self.gate_layer(gate_input)  
        bias_value = 0.1
        bias = torch.tensor([bias_value, 0.0], device=gate_logits.device, dtype=gate_logits.dtype)
        gate_logits = gate_logits + bias  

        gate_weights = torch.softmax(gate_logits, dim=-1) 

        fused_features = gate_weights[..., 0:1] * encoded_other + gate_weights[..., 1:2] * encoded_wake
        gate_weight = gate_weights.mean(dim=(0,1))

        labels_flat = labels.view(batch_size * seq_len, n_turbines, 1)        
    
        adj_static_expanded = adj_static.repeat(seq_len, 1, 1)  # [batch_size*seq_len, n_turbines, n_turbines]
        adj_static_expanded = adj_static_expanded.float()
        adj_semantic_expanded = adj_semantic.repeat(seq_len, 1, 1)  # [batch_size*seq_len, n_turbines, n_turbines]
        adj_semantic_expanded = adj_semantic_expanded.float()
        adj_wake = adj_wake.view(batch_size*seq_len,n_turbines, n_turbines)
        adj_wake_expanded = adj_wake.float()        
        wind_feats_permuted = wind_feats_flat.permute(0, 2, 1).float()  # [batch_size*seq_len, input_dim, n_turbines]
        h_enc_static = torch.matmul(wind_feats_permuted, adj_static_expanded)  # [batch_size*seq_len, input_dim, n_turbines]
        h_enc_static = h_enc_static.permute(0, 2, 1)  # [batch_size*seq_len, n_turbines, input_dim]
        h_enc_semantic = torch.matmul(wind_feats_permuted, adj_semantic_expanded)  # [batch_size*seq_len, input_dim, n_turbines]
        h_enc_semantic = h_enc_semantic.permute(0, 2, 1)  # [batch_size*seq_len, n_turbines, input_dim]
        h_enc_wake = torch.matmul(wind_feats_permuted, adj_wake_expanded)  # [batch_size*seq_len, input_dim, n_turbines]
        h_enc_wake = h_enc_wake.permute(0, 2, 1)  # [batch_size*seq_len, n_turbines, input_dim]
        combined_features = torch.cat([
            h_enc_static, 
            h_enc_semantic, 
            h_enc_wake, 
            turbine_embeddings, 
            fused_features, 
            labels_flat
        ], dim=-1)  # [batch_size*seq_len, n_turbines, feat_dim]
        fused_features = fused_features.view(batch_size,seq_len,n_turbines,-1).to(DEVICE)
        h_proj = self.dropout(self.input_proj(combined_features))
        adj_combined = adj_static_expanded + adj_semantic_expanded  
        adj_combined = F.normalize(adj_combined, p=1, dim=2)  
        h_gcn1 = F.relu(self.gcn1(h_proj))  
        h_gcn1 = torch.bmm(adj_combined, h_gcn1) 
        h_gcn1 = self.dropout(h_gcn1)
        h_gcn2 = F.relu(self.gcn2(h_gcn1))
        h_gcn2 = torch.bmm(adj_combined, h_gcn2)
        h_gcn2 = h_gcn2 + h_proj 
        h_gcn2 = self.dropout(h_gcn2)
        h_merged = h_gcn2.view(batch_size, seq_len, n_turbines, -1)  # [batch_size, seq_len, n_turbines, hidden_dim]
        h_merged = h_merged.permute(0, 2, 1, 3)  # [batch_size, n_turbines, seq_len, hidden_dim]
        h_merged = h_merged.contiguous().view(batch_size * n_turbines, seq_len, -1)  # [batch_size*n_turbines, seq_len, hidden_dim]
        queries = self.query_proj(h_merged)
        keys = self.key_proj(h_gcn2.view(batch_size * n_turbines, seq_len, -1))
        values = self.value_proj(torch.cat([h_merged, h_merged.mean(dim=1, keepdim=True).expand_as(h_merged)], dim=-1))
        queries = queries.transpose(0, 1)  # [seq_len, batch_size*n_turbines, hidden_dim]
        keys = keys.transpose(0, 1)
        values = values.transpose(0, 1)
        attn_output, _ = self.multihead_attn(queries, keys, values)
        attn_output = attn_output.transpose(0, 1)  # [batch_size*n_turbines, seq_len, hidden_dim]
        h_attn = h_merged + self.dropout(attn_output)
        h_attn = self.norm1(h_attn)
        ffn_output = self.ffn(h_attn)
        h_ffn = h_attn + self.dropout(ffn_output)
        h_ffn = self.norm2(h_ffn)
        h_gru, _ = self.gru_encoder(h_ffn)  # [batch_size*n_turbines, seq_len, hidden_dim*2]
        h_bidir = self.bidir_proj(h_gru)  # [batch_size*n_turbines, seq_len, hidden_dim]
        h_bidir = self.dropout(h_bidir)
        h_long_term = self.long_term_memory(torch.mean(h_bidir, dim=1, keepdim=True).expand_as(h_bidir))
        h_short_term = self.short_term_memory(h_bidir)
        gate = torch.sigmoid(self.memory_gate(torch.cat([h_long_term, h_short_term], dim=-1)))
        h_memory = gate * h_short_term + (1 - gate) * h_long_term
        h_enc = h_bidir + h_memory
        h_enc = self.norm3(h_enc)
        h_seasonal = self.seasonal_encoder(h_enc)
        h_trend = self.trend_encoder(h_enc)
        h_fused = self.fusion_layer(torch.cat([h_enc, h_seasonal, h_trend], dim=-1))
        outputs = []
        h_last = h_fused[:, -1:, :]  # [batch_size*n_turbines, 1, hidden_dim]
        h_last = h_last.view(batch_size, n_turbines, -1)  # [batch_size, n_turbines, hidden_dim]
        last_wind = wind_feats[:, -1:, :, :].squeeze(1)  # [batch_size, n_turbines, input_dim]
        last_emb = turbine_embeddings.view(batch_size, seq_len, n_turbines, -1)[:, -1:, :, :].squeeze(1)  # [batch_size, n_turbines, emb_dim]
        last_other = fused_features[:, -1:, :, :].squeeze(1)  # [batch_size, n_turbines, other_dim]
        last_label = labels[:, -1, :].unsqueeze(-1)   # [batch_size, n_turbines, 1]
        pos_enc_reshaped = pos_encoded.view(batch_size, seq_len, n_turbines, -1)[:, 0, :, :]  # [batch_size, n_turbines, hidden_dim//2]
        prev_hidden = None
        prev_pred = last_wind

        for t in range(T_out):
            decoder_input = torch.cat([
                prev_pred,           
                h_last,              
                last_emb,           
                last_other,         
                last_label,         
                pos_enc_reshaped   
            ], dim=-1)
            if prev_hidden is None:
                h_dec, hidden = self.gru_decoder(decoder_input)
            else:
                h_dec, hidden = self.gru_decoder(decoder_input, prev_hidden)
            prev_hidden = hidden
            if t > 0:
                correction = self.correction_net(torch.cat([h_dec, h_last], dim=-1))
                h_dec = h_dec + correction
            predicted_wind = self.fc_out(h_dec)
            outputs.append(predicted_wind)    
            prev_pred = predicted_wind
            h_last = h_dec
        outputs = torch.stack(outputs, dim=1)  # [batch_size, T_out, n_turbines, output_dim]
        return outputs,gate_weight

class Data_model(nn.Module): 
    def __init__(self):
        super(Data_model, self).__init__()
        self.Dmodel = DMST(
            n_turbines=n_turbines, 
            input_dim=1, 
            hidden_dim=64, 
            output_dim=1, 
            turbine_embedding_dim=5, 
            other_feature_dim=22, 
            wake_feature_dim=20
        ).to(DEVICE)

    def forward(self,sample, loc_csv, scada_csv_full, train_scaler,static_graph,semantic_graph,wake_graph,wake_feats,coords,df_loc):
        input_feats = sample['input_feats']  
        turb_ids = sample['turb_ids']  
        wind_feats = input_feats[:, :, :, 0:1]  
        other_features = input_feats[:, :, :, 1:]  
        labels = sample['labels'] 
        wind_feats = wind_feats.to(DEVICE)
        static_graph = static_graph.to(DEVICE)
        semantic_graph = semantic_graph.to(DEVICE)
        wake_graph = wake_graph.to(DEVICE)
        turb_ids = turb_ids.to(DEVICE)
        labels = labels.to(DEVICE)
        other_features = other_features.to(DEVICE)
        wake_feats = aggregate_wake_features(wake_feats, df_loc).to(DEVICE)

        if torch.isnan(wake_feats).any():
            print("Warning: NaN values detected in wake_feats!")

        if torch.isnan(wake_feats).any():
            print("Warning: NaN values detected in wake_feats!")

        output, gate_weight = self.Dmodel(
            wind_feats, static_graph, semantic_graph, wake_graph,
            turb_ids, other_features, wake_feats, labels, coords
        )
        return output.permute(1,0,2,3).to(DEVICE),gate_weight