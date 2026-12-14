import numpy as np
from src.dataset import near_dup_groups, get_split, VideoPromptDataset
import torch

def make_loaders(args, tokenizer) :
    text_embeds = np.load(f"{args.feature_dir}/text.npy")
    groups = near_dup_groups(text_embeds, args.dup_thresh)
    splits = get_split(groups, seed=args.seed)
    if args.limit is not None :
        splits["train"] = splits["train"][:args.limit]

    # making the dataset
    train_ds = VideoPromptDataset(args.feature_dir, args.csv, splits["train"], tokenizer, 77, use_patches=args.patches)
    validation_ds = VideoPromptDataset(args.feature_dir, args.csv, splits["validation"], tokenizer, 77, use_patches=args.patches)

    # building the loaders
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, shuffle=True, drop_last=True)
    validation_loader = torch.utils.data.DataLoader(validation_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)

    return train_loader, validation_loader, splits