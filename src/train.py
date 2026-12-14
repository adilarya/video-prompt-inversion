import numpy as np
from src.dataset import near_dup_groups, get_split, VideoPromptDataset
import torch
import transformers
import torch.nn.functional as F
from src.losses import info_nce
import argparse
import os
import json
from transformers import GPT2TokenizerFast
from src.model import VideoPromptModel
from tqdm import tqdm
import pandas as pd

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

    return {"val_ce" : ce, "val_nce" : nce, "val_r1" : r1, "val_r5" : r5}

def main() :
    parser = argparse.ArgumentParser(description="Training the model")
    parser.add_argument("--feature_dir", type=str, default="data/features/ms1", help="directory to read features from")
    parser.add_argument("--csv", type=str, default="data/splits/ms1_filtered.csv", help="csv to read filtered video-prompt pairs")
    parser.add_argument("--out_dir", type=str, default="checkpoints", help="where to write the model to")
    parser.add_argument("--run_name", type=str, required=True, help="name of run")
    parser.add_argument("--temporal", action="store_true", help="toggle for whether or not to use temporal block")
    parser.add_argument("--patches", action="store_true", help="toggle for whether or not to feed gpt the patch tokens")
    parser.add_argument("--lam", type=float, default=0.1, help="weight of the contrastive loss (0 = off)")
    parser.add_argument("--epochs", type=int, default=10, help="num epochs to run")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="lr for other parameters")
    parser.add_argument("--gpt_lr", type=float, default=2e-5, help="lr for gpt-2")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay for optimizer (AdamW)")
    parser.add_argument("--warmup", type=float, default=0.05, help="fraction of total steps used for LR warmup")
    parser.add_argument("--dup_thresh", type=float, default=0.95, help="threshold to group prompts (via cosine similarity)")
    parser.add_argument("--seed", type=int, default=0, help="constant seed for reproducibility")
    parser.add_argument("--num_workers", type=int, default=4, help="num workers for the train run")
    parser.add_argument("--limit", type=int, default=None, help="limit for the training dataset")
    args = parser.parse_args()

    # initializing the seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # making the runs directory
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "args.json"), "w", encoding="utf-8") as f :
        json.dump(vars(args), f, indent=2) # dumping the settings into a file in the specific run folder

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    train_loader, validation_loader, splits = make_loaders(args, tokenizer)
    np.savez(os.path.join(run_dir, "splits.npz"), **splits) # saving the splits

    model = VideoPromptModel(temporal=args.temporal, use_patches=args.patches).cuda()
    total_steps = len(train_loader) * args.epochs

    optimizer, scheduler = make_optimizer(model, args, total_steps)

    best_ce = float("inf")
    rows = []

    for epoch in tqdm(range(1, args.epochs + 1), desc="Training") :
        model.train()
        rt_ce, rt_nce, n = 0, 0, 0

        for batch in train_loader :
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}

            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_v, loss_ce = model(batch)
            
            loss_nce = info_nce(z_v.float(), batch["text_emb"], model.logit_scale)
            loss = loss_ce + args.lam * loss_nce

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            rt_ce += loss_ce.item()
            rt_nce += loss_nce.item()
            n += 1

        row = evaluate(model, validation_loader, args)
        row["epoch"] = epoch
        row["train_ce"] = rt_ce / n
        row["train_nce"] = rt_nce / n
        row["tau"] = 1 / model.logit_scale.exp().item()
        rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(run_dir, "log.csv"), index=False)

        if row["val_ce"] < best_ce :
            best_ce = row["val_ce"]
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

if __name__ == "__main__" :
    main()
