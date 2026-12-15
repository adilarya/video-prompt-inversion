import os
import json
from src.model import VideoPromptModel
import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from src.extract_features import encode_prompts
import argparse
from transformers import GPT2TokenizerFast, CLIPModel, CLIPProcessor
import pandas as pd
from src.dataset import VideoPromptDataset
from torch.utils.data import DataLoader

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
    
    return mean_clip_sim, per_example_array.numpy()

def nearest_train_prompts(Q, train_text, train_prompts) :
    # normalizing Q and the training text
    Q = F.normalize(Q)
    train_text = F.normalize(train_text)

    # getting similarity
    S = Q @ train_text.T
    idx = S.argmax(dim=1) # getting the best training prompt for each video
    return [train_prompts[i] for i in idx.tolist()]

def main() :
    parser = argparse.ArgumentParser(description="Evaluating a model")
    parser.add_argument("--runs", type=str, nargs="+", required=True, help="the runs folder")
    parser.add_argument("--feature_dir", type=str, default="data/features/ms1", help="the features to read from")
    parser.add_argument("--csv", type=str, default="data/splits/ms1_filtered.csv", help="csv to read filtered prompt-video pairs from")
    parser.add_argument("--num_beams", type=int, default=3, help="number of beams for beam search")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--limit", type=int, default=None, help="limit for test set")
    parser.add_argument("--device", type=str, default="cuda", help="device to run on")
    parser.add_argument("--out_dir", type=str, default="results", help="where to output evals")
    args = parser.parse_args()

    # loading all the shared pieces
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.float16 if args.device == "cuda" else torch.float32).to(args.device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    df = pd.read_csv(args.csv, usecols=["uuid", "prompt_clean"])
    uuids = df["uuid"].tolist()
    prompts = df["prompt_clean"].tolist()

    text = np.load(os.path.join(args.feature_dir, "text.npy"))
    cls = np.load(os.path.join(args.feature_dir, "cls.npy"), mmap_mode="r")
    splits = np.load(os.path.join(args.runs[0], "splits.npz"))

    test = splits["test"]
    test = test[:args.limit]
    train = splits["train"]

    refs = [prompts[i] for i in test]
    T = torch.from_numpy(text[test]).float()

    # getting the baseline (naive method)
    rows = []

    # mean method
    mu = torch.from_numpy(cls[test]).float().mean(dim=1)
    naive_metrics = retrieval_metrics(mu, T)
    rows.append({"method": "zero_shot_clip", **naive_metrics})

    # nearest_train method
    train_text = torch.from_numpy(text[train]).float()
    train_prompts = [prompts[i] for i in train]

    nearest_train = nearest_train_prompts(mu, train_text, train_prompts)
    clip_t, per_ex = text_metrics(nearest_train, refs, clip_model, processor, args.device)
    rows.append({"method": "nearest_train", "clip_t": clip_t})

    pred_dfs = []

    nt = pd.DataFrame({"method": "nearest_train",
                       "uuid": [uuids[i] for i in test],
                       "true": refs,
                       "pred": nearest_train,
                       "clip_t": per_ex,
                       "ref_words": [len(r.split()) for r in refs]})

    pred_dfs.append(nt)

    for run in args.runs :
        model, run_args, _ = load_run(run, args.device)
        ds = VideoPromptDataset(args.feature_dir, args.csv, test, tokenizer, max_len=77, use_patches=run_args["patches"])
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

        Z, preds = run_model(model, loader, tokenizer, args.device, args.num_beams)
        m = retrieval_metrics(Z, T)
        clip_t, per_ex = text_metrics(preds, refs, clip_model, processor, args.device)

        preds_shuf = preds[-1:] + preds[:-1]
        clip_t_shuf, per_ex_shuf = text_metrics(preds_shuf, refs, clip_model, processor, args.device)
        name = os.path.basename(os.path.normpath(run))
        rows.append({"method": name, **m, "clip_t": clip_t, "clip_t_shuffled": clip_t_shuf})

        stats = pd.DataFrame({"method": name,
                              "uuid": [uuids[i] for i in test],
                              "true": refs,
                              "pred": preds,
                              "clip_t": per_ex,
                              "ref_words": [len(r.split()) for r in refs],
                              "pred_shuffled": preds_shuf,
                              "clip_t_shuffled": per_ex_shuf})

        pred_dfs.append(stats)

        del model
        torch.cuda.empty_cache()

    os.makedirs(args.out_dir, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out_dir, "test_results.csv"), index=False)
    pd.concat(pred_dfs).to_csv(os.path.join(args.out_dir, "preds.csv"), index=False)
    print(results)

if __name__ == "__main__" :
    main()