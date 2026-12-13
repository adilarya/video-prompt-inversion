import html
import unicodedata
import re
import pandas as pd
from huggingface_hub import hf_hub_download
import fasttext
import os
import tarfile
from src.utils import uuid_from_member
import argparse
import json

# for clean_text()
# patterns derived from inspecting VidProM prompts (discord exports from Pika/Midjourney)
EMOJI_PATTERN = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
HTML_PATTERN = re.compile(
    r"</?\s*(?:a|b|i|u|s|em|strong|code|pre|span|div|p|br|li|ul|ol|h[1-6]|"
    r"blockquote|center|iframe|script|style|title|html|head|body|meta|"
    r"header|footer|main|aside)\b[^>]*>|<![^>]*>",
    re.IGNORECASE,
)
LORA_PATTERN = re.compile(r"<[\w-]+(?::[^<>:]*)?:-?\d+(?:\.\d+)?>")
BRACKET_PATTERN = re.compile(r"[<>]")

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PREFIX_PATTERN = re.compile(r"^\s*(?:/\w+\s*)?prompt\s*:\s*|^\s*/\w+\s+", re.IGNORECASE)
OVERLAY_PATTERN = re.compile(r"Message:\s*.*?\(Font:\s*[\w ]*\)", re.IGNORECASE | re.DOTALL)
ATTACHMENT_PATTERN = re.compile(
    r"(?:Message:\s*)?(?:\b(?:image|imege|pictures?)\s*:?\s*)?\b\d+\s*(?:image\s+)?attachments?\b",
    re.IGNORECASE)

DASH = r"[-\u2013]{1,2}\s?"   # "-", "--", or en dash "–", optionally followed by one space
NEG_PATTERN = re.compile(
    r"(?:^|\s)" + DASH + r"neg(?:ative)?\b.*?(?=\s" + DASH + r"[A-Za-z]+\b|$)",
    re.IGNORECASE | re.DOTALL)
CAMERA_PATTERN = re.compile(
    r"(?:^|\s)" + DASH + r"camera(?:\s+(?:zoom|pan|rotate|in|out|left|right|up|down|"
    r"cw|ccw|clockwise|counterclockwise|anticlockwise))*\b",
    re.IGNORECASE)
FLAG_PATTERN = re.compile(
    r"(?:^|\s)" + DASH + r"(?:ar|fps|gs|motion|w|v|seed|hide)(?![A-Za-z])(?:\s*[\d.:]+)?",
    re.IGNORECASE)
STYLE_PATTERN = re.compile(r"(?:^|\s)--\s?style\s+\w+", re.IGNORECASE)
GENERIC_FLAG_PATTERN = re.compile(r"(?:^|\s)" + DASH + r"[A-Za-z]+\s*\d[\d.:]*")
RATIO_PATTERN = re.compile(
    r"(?:[-\u2013]{1,2}\s?)?\b(?:(?:aspect\s+)?ratio|ar|as)?\s*(?<![\d:])"
    r"(?:16:9|9:16|1:1|4:3|3:4|21:9|2:3|3:2|2:1|1:2)(?![\d:])",
    re.IGNORECASE)
BARE_PARAM_PATTERN = re.compile(r"\b(?:gs|fps|motions?)\s*\d+\b", re.IGNORECASE)
SD_WEIGHT_PATTERN = re.compile(r":\s*\d+(?:\.\s?\d+)?(?=\s*\))")
TEMPLATE_PATTERN = re.compile(r"\{\w+\}")
DASH_WORD_PATTERN = re.compile(r"(?:^|(?<=\s))[-\u2013]{1,2}(?=[A-Za-z])")

REPEATED_COMMA_PATTERN = re.compile(r"(?:\s*,){2,}")
SPACE_BEFORE_COMMA_PATTERN = re.compile(r"\s+,")
COMMA_NO_SPACE_PATTERN = re.compile(r"(?<!\d),(?=\S)|(?<=\d),(?=[A-Za-z])")
WHITESPACE_PATTERN = re.compile(r"\s+")

# for load_prompts()
NSFW_COLUMNS = ["toxicity", "obscene", "identity_attack", "insult", "threat", "sexual_explicit"]

# for filter_language()
TARGET_LANG = "__label__eng_Latn"

def clean_text(prompt) :
    if not isinstance(prompt, str) : # return nothing if the input isn't a string
        return ""

    clean_prompt = html.unescape(prompt) # converts named, decimal, and hexadecimal HTML character
    # references back into corresponding Unicode characters
    while html.unescape(clean_prompt) != clean_prompt : # solves the problem of double-encoded entities
        clean_prompt = html.unescape(clean_prompt) 

    clean_prompt = unicodedata.normalize("NFKC", clean_prompt)

    # regex filtering based on data

    clean_prompt = EMOJI_PATTERN.sub(" ", clean_prompt)
    clean_prompt = HTML_PATTERN.sub(" ", clean_prompt)
    clean_prompt = LORA_PATTERN.sub(" ", clean_prompt)

    clean_prompt = BRACKET_PATTERN.sub(" ", clean_prompt)

    clean_prompt = URL_PATTERN.sub(" ", clean_prompt) 
    clean_prompt = PREFIX_PATTERN.sub("", clean_prompt) 
    clean_prompt = OVERLAY_PATTERN.sub(" ", clean_prompt) 
    clean_prompt = ATTACHMENT_PATTERN.sub(" ", clean_prompt) 
    clean_prompt = NEG_PATTERN.sub(" ", clean_prompt)
    clean_prompt = CAMERA_PATTERN.sub(" ", clean_prompt)
    clean_prompt = FLAG_PATTERN.sub(" ", clean_prompt)
    clean_prompt = STYLE_PATTERN.sub(" ", clean_prompt)
    clean_prompt = GENERIC_FLAG_PATTERN.sub(" ", clean_prompt)
    clean_prompt = RATIO_PATTERN.sub(" ", clean_prompt)
    clean_prompt = BARE_PARAM_PATTERN.sub(" ", clean_prompt)

    clean_prompt = SD_WEIGHT_PATTERN.sub("", clean_prompt)
    clean_prompt = TEMPLATE_PATTERN.sub(" ", clean_prompt)
    clean_prompt = DASH_WORD_PATTERN.sub("", clean_prompt)
    clean_prompt = REPEATED_COMMA_PATTERN.sub(",", clean_prompt)
    clean_prompt = SPACE_BEFORE_COMMA_PATTERN.sub(",", clean_prompt)
    clean_prompt = COMMA_NO_SPACE_PATTERN.sub(", ", clean_prompt)

    clean_prompt = WHITESPACE_PATTERN.sub(" ", clean_prompt)
    clean_prompt = clean_prompt.strip(" ,;:-\u2013") # removes spaces and leftover punctuation at both ends

    return clean_prompt

def load_prompts(csv_path, uuids=None) :
    if uuids is None :
        df = pd.read_csv(csv_path, usecols=["uuid", "prompt"] + NSFW_COLUMNS)
    else :
        iterator = pd.read_csv(csv_path, chunksize=100000, usecols=["uuid", "prompt"] + NSFW_COLUMNS)
        kept_chunks = []
        for chunk in iterator :
            mask = chunk["uuid"].isin(uuids)
            kept_chunks.append(chunk[mask])
        df = pd.concat(kept_chunks, ignore_index=True)
        
    return df

def filter_nsfw(df, threshold) :
    row_max = df[NSFW_COLUMNS].max(axis=1) # getting the row max for every prompt
    is_safe = row_max <= threshold # true for below or equal to threshold to filter
    # out rows above the threshold
    df = df[is_safe] # keep rows at or below threshold
    return df

def filter_length(df, min_words, max_words) :
    num_words = df["prompt_clean"].str.split().str.len()
    in_range = (min_words <= num_words) & (num_words <= max_words)
    df = df[in_range]
    return df

def load_lang_model() :
    model_path = hf_hub_download("facebook/fasttext-language-identification", "model.bin")
    model = fasttext.load_model(model_path)
    return model

# helper function for filter_language()
def english_prob(model, texts) :
    # model.f is called instead of model.predict() because model.predict() contains one line incompatible
    # with numpy2, while model.f doesn't use numpy at all
    labels, probs = model.f.multilinePredict(texts, 10, 0.0, "strict") # in this case each prompt has 10 labels and corresponding prob
    results = []
    for label_list, prob_array in zip(labels, probs) :
        if TARGET_LANG in label_list :
            idx = label_list.index(TARGET_LANG)
            results.append(float(prob_array[idx])) # needs to be a float
        else :
            results.append(0.0)
    return results # list of floats

def filter_language(df, model, min_conf) :
    df = df.copy() # making a copy so that the original df isn't changed
    p_orig = english_prob(model, df["prompt_clean"].tolist()) # original version
    p_lower = english_prob(model, df["prompt_clean"].str.lower().tolist()) # lowercase version
    df["p_eng"] = [max(o, l) for o, l in zip(p_orig, p_lower)]
    df = df[df["p_eng"] >= min_conf] # making sure the value is greater than or equal to the threshold
    return df

def tar_uuids(tar_path, cache_path) :
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path) :
        with open(cache_path, "r", encoding="utf-8") as file :
            uuids = set()
            for line in file :
                uuid = line.strip()
                if uuid : # "" != None in python
                    uuids.add(uuid)
    else :
        with tarfile.open(tar_path, "r|") as file :
            uuids = set()
            for member in file :
                uuid = uuid_from_member(member.name)
                if uuid : 
                    uuids.add(uuid)

        with open(cache_path, "w", encoding="utf-8") as file :
            for uuid in sorted(uuids) :
                file.write(uuid + "\n")
 
    return uuids

def main() :
    parser = argparse.ArgumentParser(description="Filtering the data")
    parser.add_argument("--csv", type=str, default="data/raw/VidProM_unique.csv", help="prompt CSV to read")
    parser.add_argument("--tar", type=str, default="data/raw/ms_videos/ms_videos_1.tar", help="tar to filter videos given prompts")
    parser.add_argument("--name", type=str, default="ms1", help="label for the output files")
    parser.add_argument("--nsfw_thresh", type=float, default=0.7, help="max nsfw score to keep")
    parser.add_argument("--min_words", type=int, default=2, help="shortest cleaned prompt to keep")
    parser.add_argument("--max_words", type=int, default=60, help="longest cleaned prompt to keep")
    parser.add_argument("--min_conf", type=float, default=0.1, help="minimum P(english) to keep")
    args = parser.parse_args()

    uuids = tar_uuids(args.tar, f"data/splits/{args.name}_uuids.txt") # getting the uuids from the tar file or cached file

    ds_len = {}
    
    df = load_prompts(args.csv, uuids).copy() # getting the full DataFrame
    ds_len["load_prompts"] = len(df)

    df["prompt_clean"] = df["prompt"].map(clean_text)

    df = filter_nsfw(df, args.nsfw_thresh)
    ds_len["filter_nsfw"] = len(df)

    df = filter_length(df, args.min_words, args.max_words)
    ds_len["filter_length"] = len(df)

    model = load_lang_model()
    df = filter_language(df, model, args.min_conf)
    ds_len["filter_language"] = len(df)

    os.makedirs("data/splits", exist_ok=True) # making sure a folder exists for the splits
    os.makedirs("results", exist_ok=True) # making a folder for results, with split counts

    df[["uuid", "prompt", "prompt_clean", "p_eng"]].to_csv(f"data/splits/{args.name}_filtered.csv", index=False) # writing 4 columns to the filtered csv

    with open(f"results/filter_counts_{args.name}.json", "w", encoding="utf-8") as file :
        json.dump(ds_len, file, indent=2)

    print(ds_len)

if __name__ == "__main__" :
    main()