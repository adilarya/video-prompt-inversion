import numpy as np
from src.dataset import near_dup_groups, get_split, VideoPromptDataset
import torch
import transformers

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

def make_optimizer(model, args, total_steps) :
    gpt_params = list(model.gpt.parameters())
    other_params = []

    for name, p in model.named_parameters() :
        if not name.startswith("gpt.") :
            other_params.append(p)

    # creating dictionaries for the two sets of parameters
    dict_op = {"params": other_params, "lr": args.lr}
    dict_gptp = {"params": gpt_params, "lr": args.gpt_lr} # since fine-tuning GPT-2, requires much smaller LR

    optimizer = torch.optim.AdamW([dict_op, dict_gptp], weight_decay=args.weight_decay)
    scheduler = transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(args.warmup * total_steps), num_training_steps=total_steps)

    return optimizer, scheduler