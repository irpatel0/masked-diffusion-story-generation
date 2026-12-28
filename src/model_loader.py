from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from src.models import StoryTransformer
from src.tokenizer import Tokenizer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHECKPOINTS = {"ar": "autoregressive", "diffusion": "diffusion"}

REPO_ID = "irpatel0/masked-diffusion-story-generation"
REVISION = "6a25fbed09f29758ac03c192bdf65e5343ba19e4"

def load_model(model_type, device=None, local=False):

    #retrieve vars if not supplied through args
    if model_type not in CHECKPOINTS:
        raise ValueError("model_type must be 'ar' or 'diffusion'")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    name = CHECKPOINTS[model_type]

    #load local checkpoint and vocab
    if local:
        checkpoint = DATA_DIR / f"{name}.pt"
        vocab_path = DATA_DIR / "saved_tokenizer"

        if not checkpoint.exists():
            raise FileNotFoundError(f"Path does not exist: {checkpoint}")
        if not vocab_path.exists():
            raise FileNotFoundError(f"Path does not exist: {vocab_path}")

    #pull checkpoint and vocab through hf
    else:
        checkpoint = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"{name}.safetensors",
            revision=REVISION
        )

        vocab_path = hf_hub_download(
            repo_id=REPO_ID,
            filename="vocabulary.json",
            revision=REVISION
        )

    if Path(checkpoint).suffix == ".safetensors":
        weights = load_file(checkpoint)
    else:
        weights = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

    #load the model checkpoint, weights, and tokenizer and move to device
    tokenizer = Tokenizer(vocab_path=vocab_path)
    model = StoryTransformer(vocabSize=len(tokenizer), causal=model_type == "ar")
    model.load_state_dict(weights)
    model.tokenizer = tokenizer
    return model.to(device).eval()
