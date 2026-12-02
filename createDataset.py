import re
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


DATASET_ID = "roneneldan/TinyStoriesInstruct"
SOURCE_FILES = {
    "train": "TinyStories-Instruct-train.txt",
    "validation": "TinyStories-Instruct-valid.txt",
}
TOKENIZER_ID = "openai-community/gpt2"
END_OF_TEXT = "<|endoftext|>"

MAX_KEYWORD_LEN = 4
MAX_STORY_LEN = 1024
BATCH_SIZE = 1024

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
        
        if formatted.startswith('words:'):
            keywords = formatted.split(":", 1)[1].split(",")[:3]
            in_story = False

        elif formatted.startswith('story:'):
            in_story = True
            story_words.append(line.split(":", 1)[1].lstrip())

        elif in_story:
            if STORY_METADATA.match(formatted):
                in_story = False
            else:
                story_words.append(line)

    keywords = [w.strip() for w in keywords[:3]] if keywords else []
    keywords = (keywords + [""] * 3)[:3]
    story_words = '\n'.join(story_words).strip()
    return keywords, story_words


def pad(ids, length, pad_id):
    return ids + [pad_id] * (length - len(ids))

def parseDataset(data, tokenizer, pad_id):

    tokened_stories = []
    tokened_keywords = []

    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i:i+BATCH_SIZE]

        parsed_keywords = []
        parsed_stories = []
        for entry in batch:
            keywords, story = parse_entry(entry)

            if not story:
                continue

            parsed_keywords.append(keywords)
            parsed_stories.append(story)

        story_encodings = tokenizer.encode_batch(parsed_stories, add_special_tokens=False)
        keyword_encodings = tokenizer.encode_batch(
            [word for keywords in parsed_keywords for word in keywords],
            add_special_tokens=False,
        )

        for index, story_encoding in enumerate(story_encodings):
            story_ids = story_encoding.ids
            start = index * 3
            keyword_ids = [encoding.ids for encoding in keyword_encodings[start:start + 3]]
            if len(story_ids) > MAX_STORY_LEN:
                continue

            if any(len(ids) > MAX_KEYWORD_LEN for ids in keyword_ids):
                continue

            padded_stories = pad(story_ids, MAX_STORY_LEN, pad_id)
            padded_keywords = [pad(ids, MAX_KEYWORD_LEN, pad_id) for ids in keyword_ids]
            tokened_stories.append(np.array(padded_stories, dtype=np.uint16))
            tokened_keywords.append(np.array(padded_keywords, dtype=np.uint16))

    tokened_stories = np.stack(tokened_stories)
    tokened_keywords = np.stack(tokened_keywords)

    return tokened_stories, tokened_keywords
    

def main():
    source_path = hf_hub_download(DATASET_ID, SOURCE_FILES["train"], repo_type="dataset")
    tokenizer_path = hf_hub_download(TOKENIZER_ID, "tokenizer.json")
    tokenizer = Tokenizer.from_file(tokenizer_path)
    pad_id = tokenizer.token_to_id(END_OF_TEXT)

    data = Path(source_path).read_text(encoding="utf-8-sig", errors="replace").split(END_OF_TEXT)

    t_stories, t_keywords = parseDataset(data, tokenizer, pad_id=pad_id)

    save_path = Path(__file__).resolve().parent / "data"
    save_path.mkdir(parents=True, exist_ok=True)

    np.save(save_path/ "train1_stories.npy", t_stories)
    np.save(save_path / "train1_keywords.npy", t_keywords)
    print(f"Saved {len(t_stories):,} pairs to /data")


if __name__ == "__main__":
    main()
