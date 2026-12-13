from transformers import CLIPProcessor, CLIPModel
import torch

def load_clip(device) :
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.float16).to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

def read_frames(video_path) :
    pass

def encode_videos(model, processor, frames, device) :
    pass

def encode_prompts(model, processor, prompts, device, batch_size) :
    pass

def main() :
    pass

if __name__ == "__main__" :
    main()