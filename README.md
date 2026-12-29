# Diffusion Language Models for Story Generation
[![CI/CD](https://github.com/irpatel0/masked-diffusion-story-generation/actions/workflows/ci-cd.yaml/badge.svg)](https://github.com/irpatel0/masked-diffusion-story-generation/actions/workflows/ci-cd.yaml)

This project analyzed whether a diffusion-style architecture can utilize
conditioning words to generate stories that are comparable in coherence to standard unidirectional autoregressive models.

We trained two 33.4-million-parameter Transformers from scratch on [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct). Each model receives three keywords and generates a short story.

[**Try the app on Hugging Face Spaces**](https://huggingface.co/spaces/irpatel0/masked-diffusion-story-generation) | [Pretrained models](https://huggingface.co/irpatel0/masked-diffusion-story-generation) | [Full report](docs/Diffusion%20Language%20Models%20for%20Story%20Generation.pdf)

![Autoregressive decoding builds a story from left to right while masked diffusion reveals words throughout the story. Both receive rocket, moon and friendly.](media/generation.gif)

*The recording shows slowed-down generation, with the diffusion model using 32 steps. Orange words are the user-requested keywords.*


## Setup

Use Python 3.12 to match the development environment. In PowerShell, clone the repository and create a virtual environment.

```powershell
git clone https://github.com/irpatel0/masked-diffusion-story-generation.git
cd masked-diffusion-story-generation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. Run the remaining commands from the repository root.

## Run the app locally

Run the following from the repository root and open the local URL printed by Gradio (usually `http://127.0.0.1:7860/`).

```bash
python app.py
```

## Generate a story

You can try both pretrained models without preparing the dataset or training either model. Choose three words that each encode to one known vocabulary token. The default command uses 128 diffusion steps.

```bash
python -m scripts.generate --model ar --keywords rocket moon friendly
python -m scripts.generate --model diffusion --keywords rocket moon friendly
```

By default, `scripts.generate` downloads the selected model's Safetensors weights and shared vocabulary from the Hugging Face revision pinned in [src/model_loader.py](src/model_loader.py). Subsequent runs reuse the Hugging Face cache. Once both files are cached, set `HF_HUB_OFFLINE=1` to run without contacting the Hub.

**To use your own checkpoint**, add `--local`. This loads the selected model and its vocabulary from `data/`. Training a model locally does not change the default.

## Results

With keyword biasing, both autoregression and diffusion used **over 99% of requested keywords**. The diffusion models at 128 steps or lower generated stories faster than the autoregressive approach, and typically produced shorter stories. The autoregressive model averaged 0.39 seconds and produced more coherent narratives in our manual review.

| Model | Keyword usage | Mean tokens | GPT-2 perplexity ↓ | Seconds per story ↓ |
| --- | ---: | ---: | ---: | ---: |
| Autoregressive | 99.07% | 154.46 | 12.7 | 0.39 |
| Diffusion (8 steps) | 99.70% | 122.70 | 40.7 | 0.02 |
| Diffusion (32 steps) | 100.00% | 126.22 | 25.1 | 0.08 |
| Diffusion (64 steps) | 99.93% | 125.31 | 22.9 | 0.15 |
| Diffusion (128 steps) | 100.00% | 123.72 | 22.2 | 0.31 |
| Diffusion (256 steps) | 99.93% | 124.46 | 21.8 | 0.62 |

Without logit biasing, reducing the number of diffusion steps from 256 to 128 decreased average generation time from 0.54 to 0.28 seconds per story, a 48% reduction, while increasing GPT-2 perplexity from 20.6 to 20.9. The table above reports results with logit biasing enabled.

Evaluations used keyword biasing, a temperature of 0.7 and the same 1,000 validation prompts for both autoregression and diffusion. Keyword usage counts matched words across all prompts. GPT-2 perplexity measures how predictable the text is to a reference model. It doesn't measure whether a plot makes sense.

**Impact of keyword biasing:** With bias disabled, autoregressive keyword usage fell to 82.10% and 32-step diffusion fell to 80.77%.

## How it works

Both models use eight Transformer encoder layers, eight attention heads and 512-dimensional embeddings. Each input starts with three keyword tokens and a separator token.

- **Autoregressive generation** uses causal attention and predicts one token at a time. The decoder gradually increases the logits of keywords that have yet to appear.
- **Masked diffusion** starts with a masked story and uses bidirectional attention to predict missing tokens. At each step, a portion of positions is revealed. For each unused keyword, the decoder boosts the most promising masked position.

## Run the pipeline

To train and compare both models from scratch, run the following commands after [setup](#setup). The final two commands generate stories from the same prompt using the checkpoints you just trained.

**Warning** — `scripts.prepare_data` overwrites the local vocabulary and datasets. `scripts.train` overwrites the selected model's local checkpoint. Neither command replaces the pretrained weights in the Hugging Face cache.

```bash
python -m scripts.prepare_data
python -m scripts.train --model ar
python -m scripts.train --model diffusion
python -m scripts.evaluate
python -m scripts.generate --local --model ar --keywords rocket moon friendly
python -m scripts.generate --local --model diffusion --keywords rocket moon friendly --steps 32
```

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
| `scripts.evaluate` | `--samples 1000`, `--temperature 0.7`, `--bias_scaling 0.08`, `--diffusion_steps 128` |
| `scripts.generate` | `--keywords` requires three words. Defaults are `--model diffusion`, `--temperature 0.7`, `--bias_scaling 0.08` and `--steps 128`. Use `--model ar` for autoregressive generation, `--local` for a locally trained checkpoint and `--seed` to set the sampling seed. |

The step count affects only diffusion. To disable keyword bias, use `--bias_scaling 0` during evaluation or generation.

### Compare the models

Evaluation always uses both local checkpoints, the local vocabulary and the validation arrays in `data/`. It loads GPT-2 for scoring and prints mean generation time, keyword usage, mean response length and GPT-2 perplexity for each model, plus reference-story perplexity.

To compare ten prompts at 32 diffusion steps, run once with keyword biasing enabled and once with it disabled.

```bash
python -m scripts.evaluate --samples 10 --diffusion_steps 32
python -m scripts.evaluate --samples 10 --diffusion_steps 32 --bias_scaling 0
```

## Tests and deployment

Run the tests locally with pytest.

```bash
python -m pytest
```

The [GitHub Actions workflow](.github/workflows/ci-cd.yaml) runs pytest on pushes and pull requests to `master`. After tests pass on a push to `master`, the app, stylesheet, Python modules in `src/` and [Space configuration and dependencies](deployment/) are pushed to Hugging Face Spaces.

## Code guide

| Location | Purpose |
| --- | --- |
| [app.py](app.py) and [app.css](app.css) | Gradio interface, side-by-side generation, keyword highlighting and animated playback |
| [scripts/prepare_data.py](scripts/prepare_data.py) | Runs [vocabulary building](scripts/buildTokenizer.py) and [dataset encoding](scripts/createDataset.py) |
| [scripts/train.py](scripts/train.py) | Trains the selected model and saves its checkpoint |
| [scripts/evaluate.py](scripts/evaluate.py) | Compares both models and scores stories with GPT-2 |
| [scripts/generate.py](scripts/generate.py) | Generates a story from three keywords |
| [src/model_loader.py](src/model_loader.py) | Loads pretrained or local weights and the matching vocabulary |
| [src/inference.py](src/inference.py) | Keyword validation, sampling, generation timing and keyword usage for the app and scripts |
| [src/models.py](src/models.py) | Shared Transformer, positional encoding and story dataset |
| [src/tokenizer.py](src/tokenizer.py) | Vocabulary, encoding and decoding |
| [src/autoregressive.py](src/autoregressive.py) and [src/diffusion.py](src/diffusion.py) | Model-specific batching, training and sampling |

## Authors and acknowledgments

Ishaan Patel and Max Diep developed this project together. The diffusion approach is inspired by [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524). The positional encoding implementation comes from the MurderMysteryLab of **CS552 - Generative AI** at Worcester Polytechnic Institute.
