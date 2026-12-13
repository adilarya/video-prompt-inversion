import os
import pandas as pd

def load_keep_uuids(filtered_csv_path) : 
    df = pd.read_csv(filtered_csv_path, usecols=["uuid"]) # reads the path
    uuids = set(df["uuid"]) # turns it into a set for future
    return uuids

def extract_videos(tar_path, keep, output_dir) :
    pass

def main() :
    pass

if __name__ == "__main__" :
    main()