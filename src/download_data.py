import os
from huggingface_hub import hf_hub_download
import argparse

DATA_SPECS = {"repo_id" : "WenhaoWang/VidProM",
              "filenames" : ["example/VidProM_unique_example.csv", 
                             "example/ms_videos_example.tar",
                             "VidProM_unique.csv",
                             "ms_videos/ms_videos_1.tar"],
              "local_dir" : "data/raw"}

def download_file(repo_id, local_dir, filename) :
    file_path = os.path.join(local_dir, filename)
    if os.path.exists(file_path) :
        print(f"Already exists, skipping {file_path}")
    else :
        file_path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir, repo_type="dataset")
        print(f"Downloaded file {filename} to {file_path}")

def main() :
    # takes in command-line input for required arguments for downloading a dataset;
    # defaults to the required data such that running for this project is easier
    parser = argparse.ArgumentParser(description="Downloading a dataset")
    parser.add_argument("--repo_id", type=str, default=DATA_SPECS["repo_id"], help="The specific HF repo_id to download from")
    parser.add_argument("--filenames", type=str, nargs="+", default=DATA_SPECS["filenames"], help="Specific files to download if any")
    parser.add_argument("--local_dir", type=str, default=DATA_SPECS["local_dir"], help="Where to download data to")
    args = parser.parse_args()

    repo_id = args.repo_id
    local_dir = args.local_dir
    filenames = args.filenames

    for filename in filenames :
        download_file(repo_id, local_dir, filename)

if __name__ == "__main__" :
    main()