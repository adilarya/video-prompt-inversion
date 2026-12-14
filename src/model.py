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

class PatchQFormer(nn.Module) :
    def __init__(self, m=16, d=768, nhead=8, n_frames=16, dropout=0.1) :
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, m, d)) # placeholder for queries
        nn.init.normal_(self.queries, std=0.02) # initializing with values
        self.frame_emb = nn.Parameter(torch.zeros(1, n_frames, 1, d)) # allows for temporal meaning
        nn.init.normal_(self.frame_emb, std=0.02)
        self.ln = nn.LayerNorm(d) # some dimensions have larger outliers, so fixing 
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)

    def forward(self, patches) :
        patches = patches[:, :, 1:, :].float() # dropping the CLS token
        patches = patches + self.frame_emb # allows the patch to know which frame it came from 
        B = patches.shape[0]
        patches = patches.reshape((B, -1, patches.shape[-1])) # flattens into one long sequence 
        x = self.ln(patches) # rescales each token to standard range
        q = self.queries.expand(B, -1, -1) # m learned questions
        out, _ = self.attn(q, x, x)
        return out