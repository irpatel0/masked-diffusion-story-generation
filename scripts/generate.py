import argparse

from src.inference import generate_story
from src.model_loader import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keywords", nargs=3, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--bias_scaling", type=float, default=0.08)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--model", choices=["ar", "diffusion"], default="diffusion")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    model = load_model(args.model, local=args.local)
    try:
        result = generate_story(
            model, args.keywords, temperature=args.temperature,
            bias_scaling=args.bias_scaling, steps=args.steps, seed=args.seed
        )
    except ValueError as e:
        parser.error(str(e))
    print("\n" + result["story"] + "\n")


if __name__ == "__main__":
    main()
