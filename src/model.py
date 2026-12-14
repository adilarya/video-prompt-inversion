import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel
import math
import torch.nn.functional as F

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

class VideoPromptModel(nn.Module) :
    def __init__(self, temporal=True, use_patches=False, k=10, m=16) :
        super().__init__()
        self.encoder = TemporalEncoder(temporal=temporal)
        self.mapper = MLPMapper(k=k)
        if use_patches :
            self.qformer = PatchQFormer(m=m)
        else :
            self.qformer = None
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07))) # for the contrastive loss (Noise-Contrastive Estimation)

    def build_prefix(self, pooled, patches=None) :
        z_v = self.encoder(pooled)
        prefix = self.mapper(z_v)
        if self.qformer is not None : # before feeding to GPT-2, must check if patch tokens are used
            prefix = torch.cat([prefix, self.qformer(patches)], dim=1) # if so, concatenate to the prefix 
        return z_v, prefix

    def forward(self, batch) :
        z_v, prefix = self.build_prefix(batch["pooled"], batch.get("patches"))
        tok_emb = self.gpt.transformer.wte(batch["input_ids"]) # GPT-2's word-embedding table
        inputs_embeds = torch.cat([prefix, tok_emb], dim=1) # one sequence per video, every word can attend to the prefix
        B, P = prefix.shape[:2] # batch size and prefix length
        mask = torch.ones(B, P, dtype=batch["attention_mask"].dtype, device=prefix.device) # prefix positions are always real
        full_mask = torch.cat([mask, batch["attention_mask"]], dim=1) # no position attends to padding
        tok_labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100) # labels what GPT-2 should predict at each position
        prefix_labels = torch.full((B, P), -100, dtype=torch.long, device=prefix.device)
        labels = torch.cat([prefix_labels, tok_labels], dim=1)

        hidden = self.gpt.transformer(inputs_embeds=inputs_embeds, attention_mask=full_mask).last_hidden_state
        h = hidden[:, :-1]
        y = labels[:, 1:]

        keep = y != -100 # keep the graded positions
        h = h[keep]
        y = y[keep]

        logits = self.gpt.lm_head(h)
        loss_ce = F.cross_entropy(logits.float(), y)

        return z_v, loss_ce

    @torch.no_grad() # no training, so auto_grad stays off
    def generate(self, pooled, tokenizer, patches=None, num_beams=3, max_new_tokens=77) :
        z_v, prefix = self.build_prefix(pooled, patches)
        attention_mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=prefix.device)
        ids = self.gpt.generate(inputs_embeds=prefix, 
                                attention_mask=attention_mask, 
                                num_beams=num_beams, 
                                max_new_tokens=max_new_tokens, 
                                eos_token_id=tokenizer.eos_token_id, 
                                pad_token_id=tokenizer.eos_token_id, 
                                no_repeat_ngram_size=3, # eliminates repeat words > 3 times
                                repetition_penalty=1.2) # adds a penalty for repeating sequences
        return tokenizer.batch_decode(ids, skip_special_tokens=True)