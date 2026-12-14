import torch
import torch.nn as nn

class TemporalEncoder(nn.Module) :
    def __init__(self, d_model=512, num_layers=2, nhead=8, n_frames=16, temporal=True, dropout=0.1) :
        super().__init__()
        self.temporal = temporal
        if temporal :
            self.pos_emb = nn.Parameter(torch.zeros(1, n_frames, d_model)) # allows for ordered frames
            nn.init.normal_(self.pos_emb, std=0.02) # initializing the positional embeddings
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4*d_model, dropout=dropout, batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.null = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.null, std=0.02) # initializing the null slot
            self.pool = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            # zero initialization of the pooling output; this way z_v = mu at step 0
            nn.init.zeros_(self.pool.out_proj.weight) 
            nn.init.zeros_(self.pool.out_proj.bias)

    def forward(self, pooled) :
        mu = pooled.mean(dim=1) # getting the means
        if not self.temporal :
            return mu # returning the average if there is no temporal aspect of the pipeline
        diffs = pooled - mu.unsqueeze(1)
        h = self.transformer(diffs + self.pos_emb) # feeding the transformer motion + positional embeddings
        B = pooled.shape[0]
        kv = torch.cat([h, self.null.expand(B, -1, -1)], dim=1) # adds the null slot
        out, _ = self.pool(mu.unsqueeze(1), kv, kv)
        return mu + out.squeeze(1) # returns the static content + selected dynamics

class MLPMapper(nn.Module) :
    def __init__(self, d_in=512, k=10, d_gpt=768) :
        super().__init__()
        self.k = k
        self.d_gpt = d_gpt
        hidden = (d_in + k * d_gpt) // 2
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), 
                                 nn.GELU(), 
                                 nn.Linear(hidden, k * d_gpt))

    def forward(self, z_v) :
        x = self.mlp(z_v) # passing through the MLP
        x = x.view(-1, self.k, self.d_gpt) # reshaping to go from (B, k * d_gpt) to (B, k, d_gpt)
        return x