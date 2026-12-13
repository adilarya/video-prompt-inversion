import os
import pandas as pd
import tarfile
from src.utils import uuid_from_member
from tqdm import tqdm
import argparse

def load_keep_uuids(filtered_csv_path) : 
    df = pd.read_csv(filtered_csv_path, usecols=["uuid"]) # reads the path
    uuids = set(df["uuid"]) # turns it into a set for future
    return uuids

def extract_videos(tar_path, filtered_uuids, output_dir) :
    os.makedirs(output_dir, exist_ok=True) # making the output directory 
    # so that writing to the folder works

    counter = {"downloaded" : 0,
               "cached" : 0}

    with tarfile.open(tar_path, "r|") as file : # opening the tar file
        pbar = tqdm(total=len(filtered_uuids), unit="video") # progress bar to see how much of the data has been extracted
        for member in file : # for each prompt's corresponding video
            uuid = uuid_from_member(member.name)
            if uuid in filtered_uuids : # if the video is in the filtered set
                uuid_path = os.path.join(output_dir, uuid + ".mp4") 
                if not os.path.exists(uuid_path) : # if it does not exist
                    with open(uuid_path, "wb") as f :
                        f.write(file.extractfile(member).read())
                        counter["downloaded"] += 1
                else :
                    counter["cached"] += 1
                pbar.update(1) # every time a filtered file is already downloaded or is downloaded, increment
        pbar.close() # close since loop is done

    return counter 

def main() :
    parser = argparse.ArgumentParser(description="video extraction script")
    parser.add_argument("--tar_path", type=str, default="data/raw/ms_videos/ms_videos_1.tar", help="TAR file to read from")
    parser.add_argument("--filtered_csv", type=str, default="data/splits/ms1_filtered.csv", help="filtered CSV file to read from")
    parser.add_argument("--out_dir", type=str, default="data/videos/ms1", help="output directory")
    args = parser.parse_args()

    filtered_uuids = load_keep_uuids(args.filtered_csv)
    counter = extract_videos(args.tar_path, filtered_uuids, args.out_dir)
    print(f"downloaded: {counter['downloaded']}, cached: {counter['cached']}")

if __name__ == "__main__" :
    main()