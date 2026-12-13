import torch
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def near_dup_groups(text_embeds, threshold, chunk=1024, device="cuda") : # separating the data into groups since 
    # some prompts may be too close to each other, and having one of many into different splits (train, val, or test)
    # would inflate results
    embeds_gpu = torch.from_numpy(text_embeds.astype(np.float32)).to(device) # moving the embeddings to the gpu
    embeds_gpu = embeds_gpu / embeds_gpu.norm(dim=1, keepdim=True) # L2 normalizing each row
    N = embeds_gpu.shape[0] # getting total number of prompts

    rows = []
    cols = []

    for i in range(0, N, chunk) :
        similarities = embeds_gpu[i:i+chunk] @ embeds_gpu.T # (chunk, 512) x (512, N)
        r, c = torch.nonzero(similarities > threshold, as_tuple=True) # getting the positions where the similarities are above a threshold
        r = r + i # adding i since that would be the actual row in the full embedding
        keep = r < c # only need to keep indices where r < c to avoid duplicate computation
        r = r[keep]
        c = c[keep]
        rows.append(r.cpu())
        cols.append(c.cpu())

    # join the chunks and convert to numpy
    rows = torch.cat(rows).numpy()
    cols = torch.cat(cols).numpy()

    # using scipy to store non-zero entries
    cm = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)) # the full shape
    n_components, labels = connected_components(cm, directed=False) # analyzes the connected components of the graph
    print(f"groups: {n_components}, largest group: {np.bincount(labels).max()}")

    return labels