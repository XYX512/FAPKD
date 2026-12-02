from __future__ import division
import math
import torch
from torch import nn
from rms_norm import RMSNorm
import torch.nn.functional as F
from utils import outputActivation
from timm.models.layers import DropPath

class AIS(nn.Module):
    def __init__(self, args):
        super(AIS, self).__init__()
        self.dim = args['feature_dim']
        self.histencoder = HistEncoder(self.dim)
        self.futencoder = FutEncoder(self.dim)
        self.distwin = DiscreteLengthPredictor()
        self.layernorm = nn.LayerNorm(224)
        self.glu = GLU(224, 64, 0.2)
        self.decoder = Decoder()

    def forward(self, tgt_hist, nbr_hist, node_mask, lat_enc, lon_enc, use_intentionGT):
        tgt_hist = tgt_hist[:, :, :2]
        nbr_hist = nbr_hist[:, :, :, :2]
        # historical branch
        hist_context, target = self.histencoder(tgt_hist, nbr_hist)
        # future branch
        fut_context, fut_temporal_feature = self.futencoder(target, nbr_hist, node_mask)
        # predict time window
        window = self.distwin(hist_context)
        # full context
        context = self.glu(self.layernorm(torch.cat((hist_context, fut_context), dim=-1)))
        # predict trajectory
        traj, lat_pred, lon_pred, lat_s, lon_s = self.decoder(context, lat_enc, lon_enc, use_intentionGT)
        return traj, lat_pred, lon_pred, fut_temporal_feature, fut_context, lat_s, lon_s, window
    
class HistEncoder(nn.Module):
    def __init__(self, dim):
        super(HistEncoder, self).__init__()
        self.dim = dim
        self.ip_emb = torch.nn.Linear(self.dim, 32)
        self.leaky_relu = torch.nn.LeakyReLU(0.1)
        self.enc_lstm = torch.nn.LSTM(32, 64, num_layers=1, batch_first=True)
        self.dyn_emb = torch.nn.Linear(64, 32)
        self.soc_emb = WaveBlock(64)
        
    def forward(self, tgt_hist, nbr_hist):
        hist = tgt_hist.clone()
        nbrs = nbr_hist.clone()
        # Historical features:
        _, (hist_enc, _) = self.enc_lstm(self.leaky_relu(self.ip_emb(hist)))
        last = hist_enc.clone().squeeze(0)
        hist_enc = self.leaky_relu(self.dyn_emb(hist_enc.squeeze(0)))
        # Neighbor features
        B, H, W, C = nbrs.size()
        nbrs = nbrs.reshape(-1, W, C)
        _, (nbrs_enc, _) = self.enc_lstm(self.leaky_relu(self.ip_emb(nbrs)))
        # Masked scatter
        nbrs_enc = nbrs_enc.squeeze(0).reshape(B, H, 64)
        soc_enc = nbrs_enc.reshape(B, 13, 3, 64).permute(0, 3, 1, 2)
        _, (hist_copy, _) = self.enc_lstm(self.leaky_relu(self.ip_emb(hist)))
        soc_enc[:,:,6,1] = hist_copy[0]
        soc_enc = self.soc_emb(soc_enc) 
        fin_enc = soc_enc[:,:,6,1]
        enc = torch.cat((fin_enc, hist_enc), -1)
        return enc, last
    
class FutEncoder(nn.Module):
    def __init__(self, dim):
        super(FutEncoder, self).__init__()
        self.dim = dim
        self.linear1 = nn.Linear(self.dim, 32)
        self.lstm = nn.LSTM(32, 64, num_layers=2, batch_first=True)
        self.linear2 = nn.Linear(64,128)
        self.attention = MultiheadDiffAttn(embed_dim=128, depth=0, num_heads=2)
        self.layernorm = nn.LayerNorm(128)
        self.proj1 = GatedAdapterMLP(64)
        self.proj2 = GatedAdapterMLP(128)

    def forward(self, target, futdata, mask):
        fut = futdata.clone()
        batchsize = fut.shape[0]
        timestep = fut.shape[2]
        data = fut.reshape(-1, timestep, self.dim)
        lstm_feature, (_,_) = self.lstm(self.linear1(data))
        lstm_feature = lstm_feature.reshape(batchsize,-1,timestep,64)
        fut_temporal_feature = self.proj1(lstm_feature[:,:,-1,:])
        spatial_data = torch.cat((target.unsqueeze(1), fut_temporal_feature), dim=1)
        spatial_proj = self.linear2(spatial_data)
        spatial_feature = self.attention(spatial_proj, key_padding_mask=mask)[:,0,:]
        spatial_feature = self.layernorm(self.proj2(spatial_feature))
        return spatial_feature, fut_temporal_feature
    
class DiscreteLengthPredictor(nn.Module):
    def __init__(self, input_dim: int = 96, max_len: int = 25):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, max_len)
        )
        self.temperature = 1.0
        with torch.no_grad():
            final_linear = self.fc[-1]
            bias_init = -torch.abs(torch.arange(max_len) - 5).float()
            final_linear.bias.copy_(bias_init)

    def forward(self, scene_feat):
        logits = self.fc(scene_feat)
        logits = logits.unsqueeze(1).expand(-1, 39, -1)
        probs = F.gumbel_softmax(logits, tau=self.temperature, hard=True, dim=-1)
        return probs

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.op_lat = torch.nn.Linear(64, 3)
        self.op_lon = torch.nn.Linear(64, 3)
        self.softmax = torch.nn.Softmax(dim=-1)
        self.dec_lstm = torch.nn.LSTM(70, 128)
        self.op = torch.nn.Linear(128,5)
        
    def forward(self, context, lat_enc, lon_enc, use_intentionGT):
        lats = self.op_lat(context)
        lons = self.op_lon(context)
        lat_pred = F.softmax(lats, dim=-1)
        lon_pred = F.softmax(lons, dim=-1)
        if use_intentionGT:
            enc = torch.cat((context, lat_enc, lon_enc), -1)
            fut_pred = self.decode(enc)
            return fut_pred, lat_pred, lon_pred, lats, lons
        else:
            lat_man = torch.zeros_like(lat_pred).scatter_(1, lat_pred.argmax(dim=1, keepdim=True), 1)
            lon_man = torch.zeros_like(lon_pred).scatter_(1, lon_pred.argmax(dim=1, keepdim=True), 1)
            enc = torch.cat((context, lat_man, lon_man), -1)
            fut_pred = self.decode(enc)
            return fut_pred, lat_pred, lon_pred, lats, lons

    def decode(self,enc):
        enc = enc.repeat(25, 1, 1)
        h_dec, _ = self.dec_lstm(enc)
        h_dec = h_dec.permute(1, 0, 2)
        fut_pred = self.op(h_dec)
        fut_pred = fut_pred.permute(1, 0, 2)
        fut_pred = outputActivation(fut_pred)
        return fut_pred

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
    
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1)
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x   

class PATM(nn.Module):
    def __init__(self, dim, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.,mode='fc'):
        super().__init__()
        self.fc_h = nn.Conv2d(dim, dim, 1, 1,bias=qkv_bias)
        self.fc_w = nn.Conv2d(dim, dim, 1, 1,bias=qkv_bias) 
        self.fc_c = nn.Conv2d(dim, dim, 1, 1,bias=qkv_bias)
        self.tfc_h = nn.Conv2d(2*dim, dim, (1,7), stride=1, padding=(0,7//2), groups=dim, bias=False) 
        self.tfc_w = nn.Conv2d(2*dim, dim, (7,1), stride=1, padding=(7//2,0), groups=dim, bias=False)  
        self.reweight = Mlp(dim, dim // 4, dim * 3)
        self.proj = nn.Conv2d(dim, dim, 1, 1,bias=True)
        self.proj_drop = nn.Dropout(proj_drop)   
        self.mode=mode
        #Learn phase features along both the height and width dimensions
        if mode=='fc':
            self.theta_h_conv=nn.Sequential(nn.Conv2d(dim, dim, 1, 1,bias=True),nn.BatchNorm2d(dim),nn.ReLU())
            self.theta_w_conv=nn.Sequential(nn.Conv2d(dim, dim, 1, 1,bias=True),nn.BatchNorm2d(dim),nn.ReLU())  
        else:
            self.theta_h_conv=nn.Sequential(nn.Conv2d(dim, dim, 3, stride=1, padding=1, groups=dim, bias=False),nn.BatchNorm2d(dim),nn.ReLU())
            self.theta_w_conv=nn.Sequential(nn.Conv2d(dim, dim, 3, stride=1, padding=1, groups=dim, bias=False),nn.BatchNorm2d(dim),nn.ReLU()) 
                    
    def forward(self, x):
        B, C, H, W = x.shape
        # C, H, W = x.shape
        #Phase
        theta_h=self.theta_h_conv(x)
        theta_w=self.theta_w_conv(x)
        #Extract amplitudes with a channel-wise fully connected layer
        x_h=self.fc_h(x)
        x_w=self.fc_w(x)      
        #Expand the features using Euler's formula
        x_h=torch.cat([x_h*torch.cos(theta_h),x_h*torch.sin(theta_h)],dim=1)
        x_w=torch.cat([x_w*torch.cos(theta_w),x_w*torch.sin(theta_w)],dim=1)
        #Token-FC
        h = self.tfc_h(x_h)
        w = self.tfc_w(x_w)
        c = self.fc_c(x)
        a = F.adaptive_avg_pool2d(h + w + c,output_size=1)
        a = self.reweight(a).reshape(B, C, 3).permute(2, 0, 1).softmax(dim=0).unsqueeze(-1).unsqueeze(-1)
        x = h * a[0] + w * a[1] + c * a[2]
        x = self.proj(x)
        x = self.proj_drop(x)           
        return x
   
class WaveBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.BatchNorm2d, mode='fc'):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = PATM(dim, qkv_bias=qkv_bias, qk_scale=None, attn_drop=attn_drop,mode=mode)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)
        
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x))) 
        x = x + self.drop_path(self.mlp(self.norm2(x))) 
        return x
    
class GatedAdapterMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )
        self.transform = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU()
        )

    def forward(self, z_past):
        return z_past + self.gate(z_past) * self.transform(z_past)