import re
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from src.tokenizer import Tokenizer


DATASET_ID = "roneneldan/TinyStoriesInstruct"
SOURCE_FILES = {
    "train": "TinyStories-Instruct-train.txt",
    "validation": "TinyStories-Instruct-valid.txt",
}
END_OF_TEXT = "<|endoftext|>"

MAX_STORY_LEN = 256

STORY_METADATA = re.compile(
    r"^(?:summary|features|random sentence|moral(?: value)?)\s*:"
    r"|^(?:the )?moral(?: value)? of (?:the|this) story(?:\s*:| is\b)"
)

def parse_entry(entry):

    keywords = None
    story_words = []
    in_story = False

    for line in entry.splitlines():
        formatted = line.strip().lower()

        #Keywords
        if formatted.startswith('words:'):
            keywords = formatted.split(":", 1)[1].split(",")
            in_story = False

        #Story
        elif formatted.startswith('story:'):
            in_story = True
            story_words.append(line.split(":", 1)[1].lstrip())

        elif in_story:
            #Exit once we reach the next category
            if STORY_METADATA.match(formatted):
                in_story = False
            else:
                story_words.append(formatted)

    #formatting
    keywords = [w.strip() for w in keywords] if keywords else []
    story_words = ' '.join(story_words).strip()
    story_words = story_words.replace(r"\n", " ")
    story_words = re.sub(r"\\+(?=')", "", story_words)
    return keywords, story_words

#Pad a list to the given length 
def pad(ids, length, pad_id):
    return ids + [pad_id] * (length - len(ids))

def parseDataset(data, tokenizer):

    #Pre-fill the story array with [PAD]s
    max_entries = len(data)
    tokened_stories = np.full((max_entries, MAX_STORY_LEN), tokenizer.PAD_ID, dtype=np.uint16)
    tokened_keywords = []
    idx = 0

    lost_to_no_story = 0
    lost_to_no_keywords = 0
    lost_to_unknown_story_encodings = 0
    lost_to_unknown_kw_encodings = 0


    for entry in tqdm(data):

        #get the formatted keywords and story from each dataset entry
        keywords, story = parse_entry(entry)

        #skip over missing stories
        if not story:
            lost_to_no_story += 1
            continue

        #skip over missing, extra, or incorrect keywords
        if len(keywords) != 3 or not all(keywords):
            lost_to_no_keywords += 1
            continue

        #Encode the story and keywords in a batch
        story_encodings = tokenizer.encode(story)
        keyword_encodings = [tokenizer.encode(word) for word in keywords]

        #ensure that encoding kept 1 ID per word
        if any(len(ids) != 1 for ids in keyword_encodings):
            lost_to_no_keywords += 1
            continue

        #Skip over stories too long or containing unknown encodings
        if len(story_encodings) > MAX_STORY_LEN or tokenizer.UNK_ID in story_encodings:
            lost_to_unknown_story_encodings += 1
            continue

        #Skip over stories with unknown keyword encodings
        if any(tokenizer.UNK_ID in kw for kw in keyword_encodings):
            lost_to_unknown_kw_encodings += 1
            continue

        #Replace the [PADs] on the current array with the encodings
        tokened_stories[idx, :len(story_encodings)] = story_encodings
        tokened_keywords.append([ids[0] for ids in keyword_encodings])
        idx += 1

    print(f"No story: {lost_to_no_story}")
    print(f"No kw: {lost_to_no_keywords}")
    print(f"unk story: {lost_to_unknown_story_encodings}")
    print(f"unk kw: {lost_to_unknown_kw_encodings}")

    #return tokenized outputs
    return tokened_stories[:idx], tokened_keywords

def main():

    #Dataset and tokenizer 
    tokenizer = Tokenizer()
    
    save_path = Path(__file__).resolve().parents[1] / "data"
    save_path.mkdir(parents=True, exist_ok=True)


    #Build one dataset per split (train and validation)
    for split, filename in SOURCE_FILES.items():
        print(f"--- {split} ---")
        source_path = hf_hub_download(DATASET_ID, filename, repo_type="dataset")
        data = Path(source_path).read_text(encoding="utf-8-sig", errors="replace").split(END_OF_TEXT)

        #Get tokenized stories and keywords
        t_stories, t_keywords = parseDataset(data, tokenizer)
        print(f"{len(t_stories)} retained out of {len(data)}")

        #Save to .npy file
        np.save(save_path / f"{split}_stories.npy", t_stories)
        np.save(save_path / f"{split}_keywords.npy", np.asarray(t_keywords, dtype=np.uint16).reshape(-1, 3))
        print(f"Saved {len(t_stories):,} pairs to data/{split}_*.npy")

if __name__ == "__main__":
    main()
