import math
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.tokenizer import Tokenizer

tokenizer = Tokenizer(load_existing=True)
PAD_ID=tokenizer.PAD_ID
UNK_ID=tokenizer.UNK_ID
SEP_ID=tokenizer.SEP_ID
EOS_ID=tokenizer.EOS_ID
MASK_ID=tokenizer.MASK_ID

MAX_LENGTH = 264
PREFIX_LENGTH = 4 # 3 keywords + 1 separator

class PositionalEncoding(nn.Module):
    def __init__(self, embed_size):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(MAX_LENGTH, embed_size)
        position = torch.arange(0, MAX_LENGTH, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2).float() * (-math.log(10000.0) / embed_size))

        pe[:, 0::2] = torch.sin(position * div_term)  # Apply sine to even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Apply cosine to odd indices

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class StoryTransformer(nn.Module):
    def __init__(self, vocabSize, causal):
        super().__init__()

        self.dim = 512
        self.vocabSize = vocabSize
        self.causal = causal

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.dim, nhead=8, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=8)

        self.embedding = nn.Embedding(vocabSize, self.dim)
        self.classifier = nn.Linear(self.dim, vocabSize)
        self.pos_encoder = PositionalEncoding(self.dim)

    def forward(self, x):
        embedded_x = self.embedding(x)
        encoded_x = self.pos_encoder(embedded_x)

        if self.causal == True:
            mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device)
            out = self.encoder(encoded_x, mask, is_causal=True)
        else:
            out = self.encoder(encoded_x)
            
        out = self.classifier(out)
        return out

class StoryDataset(Dataset):
    def __init__(self, stories, keywords):
        self.stories = stories
        self.keywords = keywords

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, idx):
        story = self.stories[idx]
        keywords = self.keywords[idx]

        #Get rid of the padding after each story
        mask = np.flatnonzero(story != PAD_ID)
        end_index = mask[-1] + 1
        story = story[:end_index]

        #Get Keywords -> Seperator -> Story -> EOS
        full = np.concatenate([keywords, [SEP_ID], story, [EOS_ID]])
        return torch.from_numpy(full)