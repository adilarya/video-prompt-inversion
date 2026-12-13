from transformers import CLIPProcessor, CLIPModel
import torch
import cv2
from itertools import chain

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

def encode_videos(model, processor, frames, device) :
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

def encode_prompts(model, processor, prompts, device, batch_size) :
    pass

def main() :
    pass

if __name__ == "__main__" :
    main()