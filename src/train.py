import numpy as np
from src.dataset import near_dup_groups, get_split, VideoPromptDataset
import torch
import transformers
import torch.nn.functional as F
from src.losses import info_nce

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

@torch.no_grad()
def evaluate(model, loader, args) :
    model.eval() # turns off dropout; scores are deterministic

    z_vs = []
    text_embs = []
    loss_ces = 0
    count = 0

    for batch in loader :
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()} # moves every tensor in the dict to the GPU
        with torch.autocast("cuda", dtype=torch.bfloat16) : 
            z_v, loss_ce = model(batch) # full forward pass

            z_vs.append(z_v.float().cpu())
            text_embs.append(batch["text_emb"].cpu())

            B = batch["pooled"].shape[0]
            loss_ces += B * loss_ce.item()
            count += B

    Z = torch.cat(z_vs)
    T = torch.cat(text_embs)

    # normalizing
    Z = F.normalize(Z, dim=-1)
    T = F.normalize(T, dim=-1)

    ce = loss_ces / count
    nce = info_nce(Z, T, model.logit_scale.cpu()).item()
    S = Z @ T.T # cosine similarities 

    r1 = S.argmax(dim=1) == torch.arange(len(S)) # whether the guess is in the video's prompt
    r1 = r1.float().mean().item() # becomes 0/1 
    r5 = S.topk(5, dim=1).indices == torch.arange(len(S)).unsqueeze(1) # if it's in top 5
    r5 = r5.any(dim=1)
    r5 = r5.float().mean().item()

    return {"ce" : ce, "nce" : nce, "r1" : r1, "r5" : r5}
