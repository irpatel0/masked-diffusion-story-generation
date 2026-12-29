import math
import time
from collections import Counter

import torch

from src import autoregressive, diffusion
from src.models import PREFIX_LENGTH


def countKeywords(keyword_tokens, story_tokens):
    return sum((Counter(keyword_tokens) & Counter(story_tokens)).values())


def encode_keywords(tokenizer, keywords):
    if isinstance(keywords, str) or len(keywords) != PREFIX_LENGTH - 1:
        raise ValueError("Provide exactly three keywords")

    tokens = []
    for i, word in enumerate(keywords, 1):
        if not isinstance(word, str) or not word.strip():
            raise ValueError(f"Enter a word for Keyword {i}. Try rocket, moon or friendly.")
        token = tokenizer.encode(word)
        if len(token) != 1:
            raise ValueError(f"Use a single word in Keyword {i}. Remove extra words or punctuation.")
        if token[0] == tokenizer.UNK_ID:
            raise ValueError(f"The model doesn't know Keyword {i}. Try a common word like moon or park.")
        tokens.append(token[0])
    return tokens


def generate_story(model, keywords, temperature=0.7, bias_scaling=0.08, steps=128, seed=None):
    tokens = encode_keywords(model.tokenizer, keywords)
    return generate_from_tokens(model, tokens, temperature, bias_scaling, steps, seed)


def generate_from_tokens(model, keyword_tokens, temperature=0.7, bias_scaling=0.08, steps=128, seed=None, reveal_steps=None):

    #checks for valid args
    if len(keyword_tokens) != PREFIX_LENGTH - 1:
        raise ValueError("Provide exactly three keyword tokens")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if not math.isfinite(bias_scaling):
        raise ValueError("Bias scaling must be finite")
    if not model.causal and (type(steps) is not int or steps < 1):
        raise ValueError("Diffusion steps must be a positive integer")

    #set device
    device = next(model.parameters()).device

    #use a seed if provided
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    start = time.perf_counter()
    args = (model, device, keyword_tokens.copy(), temperature, bias_scaling)
    if model.causal:
        tokens = autoregressive.generate_tokens(*args, generator=generator)
    else:
        tokens = diffusion.generate_tokens(*args, steps=steps, generator=generator, reveal_steps=reveal_steps)

    story = model.tokenizer.decode(tokens)
    return {
        "story": story,
        "token_count": len(tokens),
        "generation_time": time.perf_counter() - start,
        "model": "ar" if model.causal else "diffusion",
    }
