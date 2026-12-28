from pathlib import Path

import torch

from src.models import StoryTransformer
from src.tokenizer import Tokenizer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHECKPOINTS = {"ar": "autoregressive.pt", "diffusion": "diffusion.pt"}

def load_model(model_type, device=None, checkpoint=None, vocab_path=None):

    #retrieve vars if not supplied through args
    if model_type not in CHECKPOINTS:
        raise ValueError("model_type must be 'ar' or 'diffusion'")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint is None:
        checkpoint = DATA_DIR / CHECKPOINTS[model_type]

    #load the model checkpoint + tokenizer and move to device
    tokenizer = Tokenizer(vocab_path=vocab_path)
    model = StoryTransformer(vocabSize=len(tokenizer), causal=model_type == "ar")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.tokenizer = tokenizer
    return model.to(device).eval()
