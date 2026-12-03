from huggingface_hub import hf_hub_download
from pathlib import Path
from tqdm import tqdm

from createDataset import DATASET_ID, SOURCE_FILES, END_OF_TEXT, STORY_METADATA, parse_entry
from tokenizer import Tokenizer

TOKEN_CAP = 8000

def main():

    #Dataset 
    source_path = hf_hub_download(DATASET_ID, SOURCE_FILES["train"], repo_type="dataset")
    data = Path(source_path).read_text(encoding="utf-8-sig", errors="replace").split(END_OF_TEXT)
    path = "saved_tokenizer"

    tokenizer = Tokenizer(path)

    print("building tokenizer")
    for entry in tqdm(data):
        keywords, story = parse_entry(entry)
        tokenizer.update(story)

    tokenizer.filter(TOKEN_CAP)
    tokenizer.save()
    print("tokenizer")

if __name__ == "__main__":
    main()