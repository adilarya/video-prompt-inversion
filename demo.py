from src.extract_features import read_frames, load_clip, encode_videos
import torch
from src.evaluate import load_run
from transformers import GPT2TokenizerFast
import os
import pandas as pd
import argparse

# to get rid of the warnings for the demo
import warnings
from transformers.utils import logging as hf_logging

warnings.filterwarnings("ignore", category=UserWarning)
hf_logging.disable_progress_bar()

def predict(video_path, run_dir, device, num_beams=3) :
    frames = read_frames(video_path)
    clip_model, processor = load_clip(device)
    pooled, _ = encode_videos(clip_model, processor, [frames], device)
    pooled = torch.from_numpy(pooled).float().to(device) # turning to tensor
    model, _, _ = load_run(run_dir, device) # getting the model
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    with torch.no_grad():
        pred = model.generate(pooled, tokenizer, num_beams=num_beams)

    return pred[0] # prediction for first video in batch

def true_prompt(video_path, csv_path) :
    if not os.path.exists(csv_path) : 
        return None
    uuid = os.path.splitext(os.path.basename(video_path))[0]
    df = pd.read_csv(csv_path, usecols=["uuid", "prompt_clean"])
    match = df.loc[df["uuid"] == uuid, "prompt_clean"]
    return match.iloc[0] if len(match) else None

def main() :
    parser = argparse.ArgumentParser(description="predict a prompt for a given video")
    parser.add_argument("--video", type=str, required=True, help="specific video to predict the prompt for")
    parser.add_argument("--run", type=str, default="checkpoints/temporal_lam0.1", help="the model to get prediction from")
    parser.add_argument("--csv", type=str, default="data/splits/ms1_filtered.csv", help="the filtered data to read from")
    parser.add_argument("--device", type=str, default="cuda", help="device to run on")
    parser.add_argument("--num_beams", type=int, default=3, help="number of beams for beam search in gpt-2")
    args = parser.parse_args()

    pred = predict(args.video, args.run, args.device, args.num_beams)
    true = true_prompt(args.video, args.csv)

    print(f"Predicted: {pred}")

    if true is not None: print(f"True: {true}")

if __name__ == "__main__" :
    main()