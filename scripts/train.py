import numpy as np
import torch
import argparse
from pathlib import Path
from src.models import StoryDataset, StoryTransformer
from src.tokenizer import Tokenizer
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--model", choices=["ar", "diffusion"], default="diffusion")
    args = parser.parse_args()

    #set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #gather data
    data_dir = Path(__file__).resolve().parents[1] / "data"
    train_stories = np.load(data_dir / "train_stories.npy", mmap_mode="r")
    train_keywords = np.load(data_dir / "train_keywords.npy", mmap_mode="r")
    
    #Create dataset from stories and keywords
    train_dataset = StoryDataset(train_stories, train_keywords)

    if args.model == "diffusion":
        from src.diffusion import generateBatch, train
        checkpoint = "diffusion.pt"
    else:
        from src.autoregressive import generateBatch, train
        checkpoint = "autoregressive.pt"

    tokenizer = Tokenizer()
    model = StoryTransformer(
        vocabSize=len(tokenizer),
        causal=args.model == "ar"
    ).to(device)

    dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=generateBatch
    )

    model = train(model, dataloader, epochs=args.epochs, device=device)

    torch.save(model.state_dict(), data_dir / checkpoint)

if __name__ == "__main__":
    main()
