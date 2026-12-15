import glob
import os
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch
import numpy as np
from src.extract_features import read_frames
import textwrap

plt.rcParams["pdf.fonttype"] = 42 # copying ICML format :)

def plot_lambda_curve(ckpt_dir, out_path) :
    runs = glob.glob(os.path.join(ckpt_dir, "temporal_lam*")) # getting all the runs which tested temporal lam at certain values

    points = []

    for run in runs :
        lam = float(os.path.basename(run).split("lam")[1]) # getting the weight value
        log = pd.read_csv(os.path.join(run, "log.csv"))
        best = log.loc[log["val_ce"].idxmin()] # getting the whole row for the best epoch
        points.append((lam, best["val_r1"], best["val_ce"]))

    points.sort()

    # since 0 doesn't normally show on log scale in pyplot, separating
    zero = [p for p in points if p[0] == 0][0]
    rest = [p for p in points if p[0] > 0]

    lams, r1, ce = zip(*rest)
    _, r1_0, ce_0 = zero

    # plotting 
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    ax.plot(lams, r1, "o-", color="C0", label="val R@1")
    ax.set_xscale("log")
    ax2 = ax.twinx()
    ax2.plot(lams, ce, "s--", color="C1", label="val CE")
    ax.axhline(r1_0, ls=":", color="C0")
    ax2.axhline(ce_0, ls=":", color="C1")
    ax.axvspan(0.05, 0.2, alpha=0.1, color="gray")
    ax.set_xlabel("λ")
    ax.set_ylabel("val R@1")
    ax2.set_ylabel("val CE")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def plot_length(preds_csv, out_path) :
    df = pd.read_csv(preds_csv)
    model = df[df["method"] == "temporal_lam0.1"]
    nt = df[df["method"] == "nearest_train"]
    clip_t_mu = model.groupby("ref_words")["clip_t"].mean()
    clip_t_shuffled_mu = model.groupby("ref_words")["clip_t_shuffled"].mean()
    nt_mu = nt.groupby("ref_words")["clip_t"].mean()

    n = nt["ref_words"].value_counts().sort_index()
    keep = n[n >= 10].index

    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    ax.plot(keep, clip_t_mu.loc[keep].rolling(3, center=True, min_periods=1).mean(), "o-", ms=3, label="temporal λ=0.1")
    ax.plot(keep, nt_mu.loc[keep].rolling(3, center=True, min_periods=1).mean(), "s--", ms=3, label="nearest train")
    ax.plot(keep, clip_t_shuffled_mu.loc[keep].rolling(3, center=True, min_periods=1).mean(), ":", label="shuffled")
    ax.set_xlabel("true prompt words")
    ax.set_ylabel("CLIP-T")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def plot_leakage(feature_dir, splits_path, out_path, seed=0) :
    text = F.normalize(torch.from_numpy(np.load(os.path.join(feature_dir, "text.npy"))).float(), dim=-1)
    s = np.load(splits_path)
    test_g, train_g = s["test"], s["train"]
    perm = np.random.default_rng(seed).permutation(len(text))
    test_r, train_r = perm[:1000], perm[2000:]
    sim_r = (text[test_r] @ text[train_r].T).max(dim=1).values.numpy()
    sim_g = (text[test_g] @ text[train_g].T).max(dim=1).values.numpy()

    # plotting
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    ax.hist(sim_r, bins = np.linspace(0.5, 1.0, 51), alpha=0.5, label="random split")
    ax.hist(sim_g, bins = np.linspace(0.5, 1.0, 51), alpha=0.5, label="group split")
    ax.axvline(0.95, ls="--", color="k")
    ax.set_xlabel("max cosine to train")
    ax.set_ylabel("test prompts")
    ax.text(0.02, 0.95, f"> 0.95: random {(sim_r > 0.95).mean():.1%}, group {(sim_g > 0.95).mean():.1%}",
        transform=ax.transAxes, fontsize=7, va="top")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def plot_examples(preds_csv, uuids, video_dir, out_path) :
    df = pd.read_csv(preds_csv)
    df = df[df["method"] == "temporal_lam0.1"].set_index("uuid")

    fig, axes = plt.subplots(len(uuids), 4, figsize=(6.75, 1.1 * len(uuids)), gridspec_kw={"width_ratios": [1, 1, 1, 3]})

    for i, u in enumerate(uuids) :
        frames = read_frames(os.path.join(video_dir, f"{u}.mp4"))
        for j, k in enumerate([0, 7, 15]) :
            axes[i, j].imshow(frames[k])

        row = df.loc[u]
        axes[i, 3].text(0, 0.5, f"True: {textwrap.fill(row['true'], 70)}\nPred: {textwrap.fill(row['pred'], 70)}\nCLIP-T {row['clip_t']:.2f}", fontsize=6, va="center")

    for ax in axes.flat :
        ax.axis("off")

    plt.subplots_adjust(wspace=0.05, hspace=0.1)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main() :
    os.makedirs("figures", exist_ok=True)
    plot_lambda_curve("checkpoints", "figures/lambda_curve.pdf")
    plot_length("results/preds.csv", "figures/length.pdf")
    plot_leakage("data/features/ms1", "checkpoints/temporal_lam0.1/splits.npz", "figures/leakage.pdf")
    plot_examples("results/preds.csv",
                  ["c1da1ab9-a89c-57ff-8369-a69cb33b67ad", 
                   "559026f2-0405-5c81-9b82-bf45a1d604ff",
                   "4724fb09-2538-52a8-bcea-45d26bd72e51", 
                   "2b6fb0d3-2499-5a4a-86b3-c6b52f65031b",
                   "721f2e84-44a3-5f16-b079-843fddfddab1"],
                   "data/videos/ms1", 
                   "figures/examples.pdf")

if __name__ == "__main__" :
    main()