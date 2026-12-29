from collections import Counter
import json
from pathlib import Path
import re

class Tokenizer:
    WORD_OR_SYMBOL = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+|[^\s]")
    PAD_ID = 0
    UNK_ID = 1
    SEP_ID = 2
    EOS_ID = 3
    MASK_ID = 4
    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    SEP_TOKEN = "[SEP]"
    EOS_TOKEN = "[EOS]"
    MASK_TOKEN = "[MASK]"


    def __init__(self, load_existing=True, vocab_path=None):
    
        if vocab_path is None:
            vocab_path = Path(__file__).resolve().parents[1] / "data" / "saved_tokenizer"
        self._vocab_path = Path(vocab_path)
        self.pad_id = self.PAD_ID
        self.unk_id = self.UNK_ID
        self.sep_id = self.SEP_ID
        self.eos_id = self.EOS_ID
        self.mask_id = self.MASK_ID

        vocab = {self.PAD_TOKEN: self.PAD_ID, 
                 self.UNK_TOKEN: self.UNK_ID,
                 self.SEP_TOKEN: self.SEP_ID,
                 self.EOS_TOKEN: self.EOS_ID,
                 self.MASK_TOKEN: self.MASK_ID}

        if load_existing:
            #Try opening the saved vocab list
            try:
                with self._vocab_path.open(encoding="utf-8") as file:
                    vocab = json.load(file)
            #Throw an error if it does not exist
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Tokenizer vocabulary not found at {self._vocab_path}. Run buildTokenizer.py first."
                ) from exc

        self._token_to_id = vocab
        self._id_to_token = sorted(vocab, key=vocab.__getitem__)
        self._token_counts = Counter()

    #seperate a text into the indivdual words or punctuation
    def split(self, text):
        formatted = text.lower().replace("\u2018", "'").replace("\u2019", "'")
        return self.WORD_OR_SYMBOL.findall(formatted)

    #get number of words in tokenizer
    def __len__(self):
        return len(self._id_to_token)

    #Add a word to the vocab if not already in
    def update(self, text):
        tokens = self.split(text)
        self._token_counts.update(tokens)
        for token in tokens:
            if token not in self._token_to_id:
                self._token_to_id[token] = len(self)
                self._id_to_token.append(token)

    #keep the top [cap] tokens, sorted by num occurences
    def filter(self, cap):
        kept_tokens = [token for token, _ in self._token_counts.most_common(cap)]
        self._id_to_token = [self.PAD_TOKEN, self.UNK_TOKEN, self.SEP_TOKEN, self.EOS_TOKEN, self.MASK_TOKEN, *kept_tokens]
        self._token_to_id = {
            token: token_id for token_id, token in enumerate(self._id_to_token)
        }

    #Turn vocab words into tokens
    def encode(self, text):
        return [self._token_to_id.get(token, self.UNK_ID) for token in self.split(text)]

    #Turn tokens into words, then formats it back together
    def decode(self, ids):
        tokens = [self._id_to_token[idx] for idx in ids]
        text = " ".join(tokens)
        #This is AI generated regex formatting
        formatted = re.sub(r'\s+([.,!?;:])', r'\1', text) #removes whitespace before puncturation
        formatted = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', formatted) #closes whitespace between paired quotes
        formatted = re.sub(r'“\s+', '“', formatted) #removes whitespace after opening quotes
        formatted = re.sub(r'\s+”', '”', formatted) #removes whitespace after closing quotes
        return formatted

    #Save the vocab dictionary
    def save(self):
        self._vocab_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._token_to_id, ensure_ascii=False, indent=2) + "\n"
        self._vocab_path.write_text(payload, encoding="utf-8")
