import torch
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import pandas as pd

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

def get_split(groups, n_validation=1000, n_test=1000, seed=0) :
    labels = np.unique(groups) # getting the unique ids
    shuffled_labels = np.random.default_rng(seed=seed).permutation(labels) # shuffles the groups
    mapped_labels = pd.Series(np.arange(len(groups))).groupby(groups).indices # maps label : [row nums]

    splits = {"train" : [], "validation" : [], "test" : []}

    for label in shuffled_labels :
        if len(mapped_labels[label]) > 0.05 * n_test :
            splits["train"].extend(mapped_labels[label])
        elif len(splits["test"]) + len(mapped_labels[label]) <= n_test :
            splits["test"].extend(mapped_labels[label])
        elif len(splits["validation"]) + len(mapped_labels[label]) <= n_validation :
            splits["validation"].extend(mapped_labels[label])
        else :
            splits["train"].extend(mapped_labels[label])

    for split in splits.keys() : # turning each list into a sorted numpy array
        splits[split] = np.sort(np.array(splits[split]))

    return splits

class VideoPromptDataset(torch.utils.data.Dataset) :
    def __init__(self, feature_dir, filtered_csv_path, indices, tokenizer, max_len, use_patches=False) :
        self.indices = indices
        self.use_patches = use_patches
        self.cls_tokens = np.load(f"{feature_dir}/cls.npy")
        self.text_features = np.load(f"{feature_dir}/text.npy")

        if use_patches :
            self.patch_tokens = np.load(f"{feature_dir}/frames.npy", mmap_mode="r")
        else :
            self.patch_tokens = None

        self.df = pd.read_csv(filtered_csv_path, usecols=["uuid", "prompt_clean"])

        tokenizer.pad_token = tokenizer.eos_token
        prompts = [p + tokenizer.eos_token for p in self.df["prompt_clean"]]
        encoding = tokenizer(prompts, padding="max_length", truncation=True, max_length=max_len, return_tensors="np")
        self.input_ids = encoding["input_ids"]
        self.attention_mask = encoding["attention_mask"]
        del self.df

    def __len__(self) :
        return len(self.indices)

    def __getitem__(self, key) :
        i = self.indices[key]
        item = {}
        item["pooled"] = torch.from_numpy(self.cls_tokens[i].astype(np.float32))
        item["text_emb"] = torch.from_numpy(self.text_features[i].astype(np.float32))
        item["input_ids"] = torch.from_numpy(self.input_ids[i])
        item["attention_mask"] = torch.from_numpy(self.attention_mask[i])
        if self.use_patches :
            item["patches"] = torch.from_numpy(np.array(self.patch_tokens[i]))
        return item