import os
import json
from src.model import VideoPromptModel
import torch
import numpy as np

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