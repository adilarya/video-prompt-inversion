from transformers import CLIPProcessor, CLIPModel
import torch
import cv2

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
    pass

def encode_prompts(model, processor, prompts, device, batch_size) :
    pass

def main() :
    pass

if __name__ == "__main__" :
    main()