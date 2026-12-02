import math
import torch
from torch import nn
from rms_norm import RMSNorm
import torch.nn.functional as F
from utils import outputActivation

class AI(nn.Module):
    def __init__(self, args):
        super(AI, self).__init__()
        self.dataset = args['dataset']
        if self.dataset == 'ngsim':
            self.dim = 5
        elif self.dataset == 'highd':
            self.dim = 7
        self.histencoder = HistEncoder(self.dim)
        self.futencoder = FutEncoder(self.dim)
        self.layernorm = nn.LayerNorm(192)
        self.glu = GLU(192, 64, 0.2)
        self.decoder = Generator()

    def forward(self, tgt_hist, nbr_hist, nbr_fut, node_mask):
        if self.dataset == 'ngsim':
            tgt_hist = tgt_hist[:, :, [0, 1, 3, 4, 5]]
            nbr_hist = nbr_hist[:, :, :, [0, 1, 3, 4, 5]]
            nbr_fut = nbr_fut[:, :, :, [0, 1, 3, 4, 5]]
        elif self.dataset == 'highd':
            tgt_hist = tgt_hist[:, :, [0, 1, 4, 5, 6, 7, 9]]
            nbr_hist = nbr_hist[:, :, :, [0, 1, 4, 5, 6, 7, 9]]
            nbr_fut = nbr_fut[:, :, :, [0, 1, 4, 5, 6, 7, 9]]
        # historical branch
        hist_context, target = self.histencoder(tgt_hist, nbr_hist)
        # future branch
        fut_context = self.futencoder(target, nbr_fut, node_mask)
        # full context
        context = self.glu(self.layernorm(torch.cat((hist_context, fut_context), dim=-1)))
        # predict trajectory
        traj, lat_pred, lon_pred = self.decoder(context)
        return traj, lat_pred, lon_pred
    
class HistEncoder(nn.Module):
    def __init__(self, dim):
        super(HistEncoder, self).__init__()
        self.dim = dim
        self.linear = nn.Linear(self.dim, 32)
        self.activation = nn.ELU()
        self.lstm = nn.LSTM(32, 64, batch_first=True)
        self.qff = nn.Linear(64, 192)
        self.kff = nn.Linear(64, 192)
        self.vff = nn.Linear(64, 192)
        self.first_glu = GLU(192, 64, 0)
        self.addAndNorm = AddAndNorm(64)
        self.qt = nn.Linear(64, 192)
        self.kt = nn.Linear(64, 192)
        self.vt = nn.Linear(64, 192)
        self.second_glu = GLU(192, 64, 0)
        
    def forward(self, histdata, nbrsdata):
        hist = histdata.clone()
        nbrs = nbrsdata.clone()
        # self agent
        hist_enc = self.activation(self.linear(hist))
        hist_hidden_enc, (_, _) = self.lstm(hist_enc)
        last = hist_hidden_enc[:,-1,:].clone()
        # nbrs agent
        nbrs = nbrs.reshape(-1, nbrs.size(2), nbrs.size(3))
        nbrs_enc = self.activation(self.linear(nbrs))
        nbrs_hidden_enc, (_, _) = self.lstm(nbrs_enc)
        soc_enc = nbrs_hidden_enc.reshape(hist.size(0), -1, 16, 64).permute(2, 0, 1, 3)
        # spatial attention pooling
        query = self.qff(hist_hidden_enc)
        _, _, embed_size = query.shape
        query = torch.cat(torch.split(torch.unsqueeze(query, 2), int(embed_size / 4), -1), 1)
        keys = torch.cat(torch.split(self.kff(soc_enc), int(embed_size / 4), -1), 0).permute(1, 0, 3, 2)
        values = torch.cat(torch.split(self.vff(soc_enc), int(embed_size / 4), -1), 0).permute(1, 0, 2, 3)
        a = torch.matmul(query, keys)
        a /= math.sqrt(64) 
        a = torch.softmax(a, -1)
        values = torch.matmul(a, values)
        values = torch.cat(torch.split(values, int(hist.shape[1]), 1), -1)
        values = values.squeeze(2)
        # gate
        spa_values = self.first_glu(values)
        # Residual connection
        values = self.addAndNorm(hist_hidden_enc, spa_values)
        # temporal attention pooling
        qt = torch.cat(torch.split(self.qt(values), int(embed_size / 4), -1), 0)
        kt = torch.cat(torch.split(self.kt(values), int(embed_size / 4), -1), 0).permute(0, 2, 1)
        vt = torch.cat(torch.split(self.vt(values), int(embed_size / 4), -1), 0)
        a = torch.matmul(qt, kt)
        a /= math.sqrt(64) 
        a = torch.softmax(a, -1)
        values = torch.matmul(a, vt)
        values = torch.cat(torch.split(values, int(hist.shape[0]), 0), -1)
        # gate
        time_values = self.second_glu(values)
        # Residual connection
        values = self.addAndNorm(hist_hidden_enc, time_values)
        return values, last
    
class FutEncoder(nn.Module):
    def __init__(self, dim):
        super(FutEncoder, self).__init__()
        self.raw_dim = dim
        self.linear = nn.Linear(self.raw_dim, 32)
        self.lstm = nn.LSTM(32, 64, num_layers=2, batch_first=True)
        self.proj = nn.Linear(64,128)
        self.attention = MultiheadDiffAttn(embed_dim=128, depth=0, num_heads=2)
        self.layernorm = nn.LayerNorm(128)

    def sample_random_timestep(self, x: torch.Tensor) -> torch.Tensor:
        """
        Randomly samples one timestep for each sample in the batch.
        Args:
            x (torch.Tensor): Input tensor of shape (B, N, T, D),
                            where B = batch size (e.g. 512),
                                    N = number of nodes (e.g. 39),
                                    T = number of timesteps (e.g. 25),
                                    D = feature dimension (e.g. 64)
        Returns:
            torch.Tensor: Output tensor of shape (B, N, D) with one random timestep selected per sample.
        """
        B, N, T, D = x.shape
        # Generate a random timestep index for each sample in the batch, shape (B,)
        t_idx = torch.randint(low=0, high=T, size=(B,), device=x.device)
        # Expand to match shape for gather: (B, 1, 1) to (B, N, D)
        t_idx_expanded = t_idx.view(B, 1, 1).expand(-1, N, D)
        # Use gather to select the timestep along dimension 2 (time), result shape: (B, N, 1, D)
        out = x.gather(dim=2, index=t_idx_expanded.unsqueeze(2)).squeeze(2)  # Final shape: (B, N, D)
        return out

    def forward(self, target, futdata, mask):
        fut = futdata.clone()
        batchsize = fut.shape[0]
        timestep = fut.shape[2]
        data = fut.reshape(-1, timestep, self.raw_dim)
        lstm_feature, (_,_) = self.lstm(self.linear(data))
        lstm_feature = lstm_feature.reshape(batchsize,-1,timestep,64)
        sample_feature = self.sample_random_timestep(lstm_feature)
        spatial_data = torch.cat((target.unsqueeze(1), sample_feature), dim=1)
        spatial_proj = self.proj(spatial_data)
        spatial_feature = self.attention(spatial_proj, key_padding_mask=mask)[:,0,:]
        spatial_feature = self.layernorm(spatial_feature).unsqueeze(1).expand(-1, 16, -1)
        return spatial_feature

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__() 
        self.mu_fc1 = torch.nn.Linear(64, 192)
        self.mu_fc2 = torch.nn.Linear(192, 64)
        self.activation = nn.ELU()
        self.normalize = nn.LayerNorm(64)
        self.op_lat = torch.nn.Linear(64, 3)
        self.op_lon = torch.nn.Linear(64, 3)
        self.mapping = torch.nn.Parameter(torch.Tensor(16, 25, 6))
        nn.init.xavier_uniform_(self.mapping, gain=1.414)
        self.Decoder = Decoder()

    def forward(self, values):
        maneuver_state = self.activation(self.mu_fc1(values[:, -1, :]))
        maneuver_state = self.activation(self.normalize(self.mu_fc2(maneuver_state)))
        lat_pred = F.softmax(self.op_lat(maneuver_state), dim=-1)
        lon_pred = F.softmax(self.op_lon(maneuver_state), dim=-1)
        lat_man = torch.argmax(lat_pred.detach(), dim=-1).unsqueeze(1)
        lon_man = torch.argmax(lon_pred.detach(), dim=-1).unsqueeze(1)
        lat_enc_tmp = torch.zeros_like(lat_pred)
        lon_enc_tmp = torch.zeros_like(lon_pred)
        lat_man = lat_enc_tmp.scatter_(1, lat_man, 1)
        lon_man = lon_enc_tmp.scatter_(1, lon_man, 1)
        index = torch.cat((lat_man, lon_man), dim=-1).permute(-1, 0)
        mapping = F.softmax(torch.matmul(self.mapping, index).permute(2, 1, 0), dim=-1)
        dec = torch.matmul(mapping, values).permute(1, 0, 2)
        fut_pred = self.Decoder(dec, lat_man, lon_man)
        return fut_pred, lat_pred, lon_pred

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.activation = nn.ELU()
        self.lstm = torch.nn.LSTM(64, 64)
        self.linear = nn.Linear(64, 5)
        self.dec_linear = nn.Linear(70, 64)

    def forward(self, dec, lat_enc, lon_enc):
        lat_enc = lat_enc.unsqueeze(1).repeat(1, 25, 1).permute(1, 0, 2)
        lon_enc = lon_enc.unsqueeze(1).repeat(1, 25, 1).permute(1, 0, 2)
        dec = torch.cat((dec, lat_enc, lon_enc), -1)
        dec = self.dec_linear(dec)
        h_dec, _ = self.lstm(dec)
        fut_pred = self.linear(h_dec)
        return outputActivation(fut_pred)
    
class AddAndNorm(nn.Module):
    def __init__(self, hidden_layer_size):
        super(AddAndNorm, self).__init__()
        self.normalize = nn.LayerNorm(hidden_layer_size)

    def forward(self, x1, x2, x3=None):
        if x3 is not None:
            x = torch.add(torch.add(x1, x2), x3)
        else:
            x = torch.add(x1, x2)
        return self.normalize(x)

class GLU(nn.Module):
    def __init__(self, input_size, hidden_layer_size, dropout_rate):
        super(GLU, self).__init__()
        self.hidden_layer_size = hidden_layer_size
        self.dropout_rate = dropout_rate
        if dropout_rate is not None:
            self.dropout = nn.Dropout(self.dropout_rate)
        self.activation_layer = nn.Linear(input_size, hidden_layer_size)
        self.gated_layer = nn.Linear(input_size, hidden_layer_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if self.dropout_rate is not None:
            x = self.dropout(x)
        activation = self.activation_layer(x)
        gated = self.sigmoid(self.gated_layer(x))
        return torch.mul(activation, gated)
    
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    bs, n_kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return (x[:, :, None, :, :].expand(bs, n_kv_heads, n_rep, slen, head_dim).reshape(bs, n_kv_heads * n_rep, slen, head_dim))
    
def lambda_init_fn(depth):
    return 0.8 - 0.6 * math.exp(-0.3 * depth)
    
class MultiheadDiffAttn(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, num_kv_heads=None):
        super().__init__()
        self.embed_dim = embed_dim
        # arg num_heads set to half of baseline Transformer's num_heads
        # for e.g., to compare with a baseline Transformer with 16 heads, pass in num_heads=8 for DIFF Transformer
        self.num_heads = num_heads
        # arg num_kv_heads set to half of baseline Transformer's num_kv_heads if use GQA
        # for e.g., to compare with a baseline Transformer with 16 heads and 8 kv_heads, 
        # pass in num_heads=8, num_kv_heads=4 for DIFF Transformer
        # if use MHA, pass in num_kv_heads=None
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = embed_dim // num_heads // 2
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim // self.n_rep, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim // self.n_rep, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        # depth means current layer index
        self.lambda_init = lambda_init_fn(depth)
        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.subln = RMSNorm(2 * self.head_dim, eps=1e-5, elementwise_affine=True)
    
    def forward(self, x, key_padding_mask=None):
        bsz, tgt_len, embed_dim = x.size()
        src_len = tgt_len
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = q.view(bsz, tgt_len, 2 * self.num_heads, self.head_dim)
        k = k.view(bsz, src_len, 2 * self.num_kv_heads, self.head_dim)
        v = v.view(bsz, src_len, self.num_kv_heads, 2 * self.head_dim)
        q = q.transpose(1, 2)
        k = repeat_kv(k.transpose(1, 2), self.n_rep)
        v = repeat_kv(v.transpose(1, 2), self.n_rep)
        q *= self.scaling
        attn_weights = torch.matmul(q, k.transpose(-1, -2))
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(~key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(attn_weights)
        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init
        attn_weights = attn_weights.view(bsz, self.num_heads, 2, tgt_len, src_len)
        attn_weights = attn_weights[:, :, 0] - lambda_full * attn_weights[:, :, 1]
        attn = torch.matmul(attn_weights, v)
        attn = self.subln(attn)
        attn = attn * (1 - self.lambda_init)
        attn = attn.transpose(1, 2).reshape(bsz, tgt_len, self.num_heads * 2 * self.head_dim)
        attn = self.out_proj(attn)
        return attn