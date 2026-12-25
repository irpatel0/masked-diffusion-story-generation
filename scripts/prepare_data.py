import argparse
from scripts import buildTokenizer
from scripts import createDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_size", type=int,
                        help="The number of words stored in the Tokenizer (default: 8000)", default=8000)
    args = parser.parse_args()

    buildTokenizer.main(args.vocab_size)
    createDataset.main()

if __name__ == "__main__":
    main()
