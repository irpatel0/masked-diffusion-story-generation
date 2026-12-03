## tokenizer.py:

The tokenizer class. Used for encoding and decoding tokens.

## buildTokenizer.py:

Used to build the tokenizer. Goes through each story and filters the number of words in the tokenizer's vocab to the words with the top `TOKEN_CAP` occurences. A lower `TOKEN_CAP` will result in fewer stories being included in the dataset created by `createDataset`.

**Usage:** Set a value for `TOKEN_CAP`, then run.

**Results:** Saves the tokenizers vocab dictionary to "`data/saved_tokenizer`", replaces any current dictionary.

## createDataset.py:

Used to build a dataset for training. Goes through each story and attempts to encode it. If the story does of the following:

- Is missing a story
- Contains more/less than 3 keywords
- Is too large (Has more tokens than `MAX_STORY_LEN`)
- Contains a story word or keyword that is not in the vocab lists

then the story is passed and not included in the new dataset

**Usage:** Run `buildTokenizer.py` first. Optionally change the `MAX_STORY_LEN` (default is 1024), then run. Rebuild the dataset after rebuilding the vocabulary so the saved token IDs match.

**Results:** Saves the stories and keyword data to `data/train_stories.npy` and `data/train_keywords.npy`, respectively. Replaces any current dataset.
