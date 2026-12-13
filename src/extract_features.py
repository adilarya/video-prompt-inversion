from transformers import CLIPProcessor, CLIPModel
import torch
import cv2
from itertools import chain
from tqdm import tqdm 
import numpy as np
import argparse
import pandas as pd
import os

def load_clip(device) :
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.float16).to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

def read_frames(video_path) :
    cap = cv2.VideoCapture(video_path) 
    frames = [] # storing the frames

    while True :
        ret, frame = cap.read() 
        if not ret :
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(rgb_frame)

    cap.release()

    if len(frames) != 16 :
        raise ValueError(f"{video_path} has {len(frames)} frames, expected 16 frames!")

    return frames

def encode_videos(model, processor, frames, device) : # takes one batch 
    num_videos = len(frames)
    flat_frames = list(chain.from_iterable(frames))
    inputs = processor(images=flat_frames, return_tensors="pt") # preprocessing the clips
    pixel_values = inputs["pixel_values"].to(device, dtype=torch.float16) # moving the batch to the gpu

    with torch.no_grad() :
        outputs = model.vision_model(pixel_values=pixel_values)
        patch_tokens = outputs.last_hidden_state
        cls_token = model.visual_projection(outputs.pooler_output)

        # reshaping and moving back to the cpu
        patch_tokens = patch_tokens.reshape(num_videos, 16, 50, 768).cpu().numpy()
        cls_token = cls_token.reshape(num_videos, 16, -1).cpu().numpy()

    return cls_token, patch_tokens

def encode_prompts(model, processor, prompts, device, batch_size) : # takes all the data
    text_features = []

    len_prompts = len(prompts)

    for i in tqdm(range(0, len_prompts, batch_size), desc="Encoding Prompts") :
        batch = prompts[i:i+batch_size] # slicing the batch 
        inputs = processor(text=batch, padding=True, truncation=True, max_length=77, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.no_grad() :
            text_feature = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask) # returns a BaseModelOutputWithPooling instead of a tensor
            text_feature = text_feature.pooler_output 
            text_feature = text_feature.cpu().numpy() # moving to cpu and converting to numpy
            text_features.append(text_feature)

    text_features = np.concatenate(text_features, axis=0)

    return text_features

def main() :
    parser = argparse.ArgumentParser(description="Encoding the prompts and videos")
    parser.add_argument("--filtered_csv", type=str, default="data/splits/ms1_filtered.csv", help="the filtered prompts + videos list")
    parser.add_argument("--video_dir", type=str, default="data/videos/ms1", help="video direcotry to process")
    parser.add_argument("--out_dir", type=str, default="data/features/ms1", help="where to output the extracted video features")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--limit", type=int, default=None, help="allows to run part of the dataset")
    parser.add_argument("--device", type=str, default="cuda", help="device to use")
    args = parser.parse_args()

    df = pd.read_csv(args.filtered_csv, usecols=["uuid", "prompt_clean"])

    if args.limit is not None :
        df = df.head(args.limit)

    N = len(df)

    # creating the output directory
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.out_dir, "uuids.txt"), "w", encoding="utf-8") as file :
        file.write("\n".join(df["uuid"]))

    model, processor = load_clip(args.device)
    text_features = encode_prompts(model, processor, df["prompt_clean"].tolist(), args.device, args.batch_size)
    np.save(os.path.join(args.out_dir, "text.npy"), text_features) # saving the encoded prompts

    # creating the files to write to 
    cls_tokens = np.lib.format.open_memmap(os.path.join(args.out_dir, "cls.npy"), mode="w+", dtype=np.float16, shape=(N, 16, 512))
    frame_tokens = np.lib.format.open_memmap(os.path.join(args.out_dir, "frames.npy"), mode="w+", dtype=np.float16, shape=(N, 16, 50, 768))

    for i in tqdm(range(0, N, args.batch_size), desc="Encoding Videos") :
        batch = df["uuid"].iloc[i:i+args.batch_size] # iloc takes the indices 
        frames = []

        for video in batch :
            video_path = os.path.join(args.video_dir, video + ".mp4")
            video_frames = read_frames(video_path)
            frames.append(video_frames)

        ct, pts = encode_videos(model, processor, frames, args.device)
        b = len(frames) 
        cls_tokens[i:i+b] = ct
        frame_tokens[i:i+b] = pts

    # making sure everything is written to the files
    cls_tokens.flush()
    frame_tokens.flush()

if __name__ == "__main__" :
    main()