import os
import json
from src.model import VideoPromptModel
import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from src.extract_features import encode_prompts

def load_run(run_dir, device) :
    args_dir = os.path.join(run_dir, "args.json")
    with open(args_dir, "r", encoding="utf-8") as file :
        args = json.load(file)

    model = VideoPromptModel(temporal=args["temporal"], use_patches=args["patches"]) # initializes the model
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device)) # loads the best weights
    # map_location lets the GPU-saved checkpoint load onto the CPU for testing

    model.to(device).eval()
    splits = dict(np.load(os.path.join(run_dir, "splits.npz")))

    return model, args, splits

@torch.no_grad()
def run_model(model, loader, tokenizer, device, num_beams=3, shuffle_prefix=False) :
    z_vs, preds = [], []

    for batch in tqdm(loader, desc="Generating Results") : # for every batch
        batch = {k: v.to(device) for k, v in batch.items()} # store on the specific device
        pooled = batch["pooled"]
        z_v = model.encoder(pooled).float().cpu()
        patches = batch.get("patches")

        if shuffle_prefix : # used to check whether the model actually uses the video
            pooled = torch.roll(pooled, 1, dims=0)
            if patches is not None :
                patches = torch.roll(patches, 1, dims=0)

        z_vs.append(z_v)

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")) :
            pred = model.generate(pooled, tokenizer, patches=patches, num_beams=num_beams) # getting the generated prompts
            preds.extend(pred)

    return torch.cat(z_vs), preds

def retrieval_metrics(Z, T) :
    # normalizing Z and T
    Z = F.normalize(Z, dim=-1)
    T = F.normalize(T, dim=-1)

    # getting the similarity matrix
    S = Z @ T.T
    true = S.diagonal() # each video's score against its own prompt
    rank = (S > true.unsqueeze(1)).sum(dim=1) + 1 # num prompts that beat the true one
    # returning the r* accs
    r1 = (rank <= 1).float().mean().item()
    r5 = (rank <= 5).float().mean().item() 
    r10 = (rank <= 10).float().mean().item()
    median_rank = rank.float().median().item() # typical position of true prompt

    return {"r1" : r1, "r5" : r5, "r10" : r10, "median_rank" : median_rank}

def text_metrics(preds, refs, model, processor, device) :
    # getting the encoded prompts
    P = encode_prompts(model=model, processor=processor, prompts=preds, device=device, batch_size=256)
    R = encode_prompts(model=model, processor=processor, prompts=refs, device=device, batch_size=256)

    # converting to torch tensors and normalizing
    P = torch.tensor(P, dtype=torch.float32)
    P = F.normalize(P)
    R = torch.tensor(R, dtype=torch.float32)
    R = F.normalize(R)

    # getting per sample similarity
    per_example_array = (P * R).sum(dim=1)
    mean_clip_sim = per_example_array.mean().item()
    
    return mean_clip_sim, np.array(per_example_array)

def nearest_train_prompts(Q, train_text, train_prompts) :
    # normalizing Q and the training text
    Q = F.normalize(Q)
    train_text = F.normalize(train_text)

    # getting similarity
    S = Q @ train_text.T
    idx = S.argmax(dim=1) # getting the best training prompt for each video
    return [train_prompts[i] for i in idx.tolist()]

