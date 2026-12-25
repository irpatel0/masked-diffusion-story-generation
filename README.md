# Diffusion Language Models for Story Generation

This project analyzed whether a diffusion-style architecture can utilize
conditioning words to generate stories that are comparable in coherence to standard unidirectional autoregressive models.

 We trained two 33.4-million-parameter Transformers from scratch on [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct). Each model receives three keywords and generates a short story.

![Autoregressive decoding builds a story from left to right while masked diffusion reveals words throughout the story. Both receive rocket, moon and friendly.](media/generation.gif)

*The recording shows slowed-down generation, with the diffusion model using 32 steps. Orange words are the user-requested keywords.*



Full report: [Diffusion Language Models for Story Generation](docs/Diffusion%20Language%20Models%20for%20Story%20Generation.pdf)

Training, evaluation, and generation pipeline: [Run the pipeline](#run-the-pipeline)

## Results

With keyword biasing, both autoregression and diffusion used **over 99% of requested keywords**. The diffusion models at 128 steps or lower generated stories faster than the autoregressive approach, and typically produced shorter stories. The autoregressive model averaged 0.39 seconds and produced more coherent narratives in our manual review.

| Model | Keyword usage | Mean tokens | GPT-2 perplexity ↓ | Seconds per story ↓ |
| --- | ---: | ---: | ---: | ---: |
| Autoregressive | 99.07% | 154.46 | 12.7 | 0.39 |
| Diffusion · 8 steps | 99.70% | 122.70 | 40.7 | 0.02 |
| Diffusion · 32 steps | 100.00% | 126.22 | 25.1 | 0.08 |
| Diffusion · 64 steps | 99.93% | 125.31 | 22.9 | 0.15 |
| Diffusion · 128 steps | 100.00% | 123.72 | 22.2 | 0.31 |
| Diffusion · 256 steps | 99.93% | 124.46 | 21.8 | 0.62 |

Evaluations used keyword biasing, a temperature of 0.7 and the same 1,000 validation prompts for both autoregression and diffusion. Keyword usage counts matched words across all prompts. GPT-2 perplexity measures how predictable the text is to a reference model, however, it doesn't measure whether a plot makes sense.

**Impact of keyword biasing:** With bias disabled, autoregressive keyword usage fell to 82.10% and 32-step diffusion fell to 80.77%.

## How it works

Both models use eight Transformer encoder layers, eight attention heads and 512-dimensional embeddings. Each input starts with three keyword tokens and a separator token.

- **Autoregressive generation** uses causal attention and predicts one token at a time. The decoder gradually increases the logits of keywords that have yet to appear.
- **Masked diffusion** starts with a masked story and uses bidirectional attention to predict missing tokens. At each step, a portion of positions is revealed. For each unused keyword, the decoder boosts the most promising masked position.

## Setup

Run these commands from the repository root using Python 3.12.

Use Python 3.12 to match the development environment. Clone the repository and create a virtual environment. Run all commands from the repository root.

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the pipeline

The clone contains the code and report. The following commands build the tokenizer, prepare both training and validation datasets, train both models, compare them and generate two stories using the same prompt.

**Note: Running prepare_data will override stored tokenizers and datasets. Running train will override model checkpoints**

```bash
python -m scripts.prepare_data
python -m scripts.train --model ar
python -m scripts.train --model diffusion
python -m scripts.evaluate
python -m scripts.generate --model ar --keywords rocket moon friendly
python -m scripts.generate --model diffusion --keywords rocket moon friendly --steps 32
```

The last command uses 32 diffusion steps to match the demonstration. The default is 128.

### Data and checkpoints

All paths below are relative to the repository root.

| Command | Files written |
| --- | --- |
| `scripts.prepare_data` | `data/saved_tokenizer`, `data/train_stories.npy`, `data/train_keywords.npy`, `data/validation_stories.npy`, `data/validation_keywords.npy` |
| `scripts.train --model ar` | `data/autoregressive.pt` |
| `scripts.train --model diffusion` | `data/diffusion.pt` |

### Command options

| Module | Options and defaults |
| --- | --- |
| `scripts.prepare_data` | `--vocab_size 8000` |
| `scripts.train` | `--model diffusion` or `--model ar`, `--epochs 3`, `--batch_size 32` |
| `scripts.evaluate` | `--samples 1000`, `--temperature 0.7`, `--bias_scale 0.08`, `--diffusion_steps 128` |
| `scripts.generate` | `--keywords` requires three words. Defaults are `--model diffusion`, `--temperature 0.7`, `--bias_scaling 0.08` and `--steps 128`. Use `--model ar` for autoregressive generation. |

Choose three words that each encode to one known vocabulary token. The step count affects only diffusion. To disable keyword bias, use `--bias_scale 0` during evaluation or `--bias_scaling 0` during generation.

### Compare the models

Evaluation loads both checkpoints and prints mean generation time, keyword usage, mean response length and GPT-2 perplexity for each model, plus reference-story perplexity.

For example, scoring ten prompts with 32 diffusion steps. Performed once with bias enabled and once with bias disabled.

```bash
python -m scripts.evaluate --samples 10 --diffusion_steps 32
python -m scripts.evaluate --samples 10 --diffusion_steps 32 --bias_scale 0
```

## Code guide

| Location | Purpose |
| --- | --- |
| [scripts/prepare_data.py](scripts/prepare_data.py) | Runs [vocabulary building](scripts/buildTokenizer.py) and [dataset encoding](scripts/createDataset.py) |
| [scripts/train.py](scripts/train.py) | Trains the selected model and saves its checkpoint |
| [scripts/evaluate.py](scripts/evaluate.py) | Compares both models and scores stories with GPT-2 |
| [scripts/generate.py](scripts/generate.py) | Generates a story from three keywords |
| [src/models.py](src/models.py) | Shared Transformer, positional encoding and story dataset |
| [src/tokenizer.py](src/tokenizer.py) | Vocabulary, encoding and decoding |
| [src/autoregressive.py](src/autoregressive.py) and [src/diffusion.py](src/diffusion.py) | Model-specific batching, training and sampling |

## Authors and acknowledgments

Ishaan Patel and Max Diep developed this project together. The diffusion approach is inspired by [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524). The positional encoding implementation comes from the MurderMysteryLab of **CS552 - Generative AI** at Worcester Polytechnic Institute.
