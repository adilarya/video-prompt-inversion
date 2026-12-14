import os
import json
from src.model import VideoPromptModel
import torch
import numpy as np
from tqdm import tqdm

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