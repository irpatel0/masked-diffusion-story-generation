import argparse
import torch
from pathlib import Path

from src.models import StoryTransformer, tokenizer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keywords", nargs=3, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--bias_scaling", type=float, default=0.08)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--model", choices=["ar", "diffusion"], default="diffusion")
    args = parser.parse_args()

    #set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = Path(__file__).resolve().parents[1] / "data"

    keywords = args.keywords
    temp = args.temperature
    bias_scale = args.bias_scaling
    steps = args.steps
    
    model = StoryTransformer(vocabSize=len(tokenizer), causal=args.model == "ar").to(device)
    if args.model == "diffusion":
        from src.diffusion import generate
        model.load_state_dict(torch.load(data_dir / "diffusion.pt", map_location=device))
        story = generate(model, device, keywords=keywords, temp=temp, bias_scaling=bias_scale, steps=steps)
        print("\n" + story + "\n")
    if args.model == "ar":
        from src.autoregressive import generate
        model.load_state_dict(torch.load(data_dir / "autoregressive.pt", map_location=device))
        story = generate(model, device, keywords=keywords, temp=temp, bias_scaling=bias_scale)
        print("\n" + story + "\n")


if __name__ == "__main__":
    main()
