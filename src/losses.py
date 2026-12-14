import torch.nn.functional as F
import torch

def info_nce(z_v, text_emb, logit_scale) :
    # L2 normalizing both z_v and the text_embedding
    # divides each video vector by its length
    z = F.normalize(z_v, dim=-1)
    t = F.normalize(text_emb, dim=-1)
    scale = logit_scale.exp().clamp(max=100)
    logits = scale * z @ t.T # gives cosine similarity of every video with every prompt
    B = logits.shape[0] # batch size
    targets = torch.arange(B, device=logits.device)
    v2p = F.cross_entropy(logits, targets)
    p2v = F.cross_entropy(logits.T, targets)

    return (v2p + p2v) / 2
