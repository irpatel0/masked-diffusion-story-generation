import pytest
import torch

from src.inference import countKeywords, generate_from_tokens, generate_story
from src.tokenizer import Tokenizer


@pytest.fixture
def model():
    tokenizer = Tokenizer(load_existing=False)
    tokenizer.update("rocket moon friendly")
    model = torch.nn.Embedding(len(tokenizer), len(tokenizer))
    model.tokenizer = tokenizer
    model.causal = False
    return model


@pytest.mark.parametrize("keywords", [
    ["rocket", "moon"],
    ["rocket", "moon", "unknown"],
    ["rocket", "moon", ""],
    ["rocket", "moon", "friendly moon"],
])
def test_invalid_keywords(model, keywords):
    with pytest.raises(ValueError, match="(?i)keyword"):
        generate_story(model, keywords)


def test_keyword_usage(model):
    tokenizer = model.tokenizer
    requested = tokenizer.encode("moon rocket moon")
    assert countKeywords(requested, tokenizer.encode("Moonlight rocket rocket")) == 1
    assert countKeywords(requested, tokenizer.encode("Moon, rocket!")) == 2
    assert countKeywords(requested, tokenizer.encode("Moon, rocket, moon!")) == 3


@pytest.mark.parametrize("options", [
    {"temperature": 0}, {"temperature": float("nan")},
    {"bias_scaling": float("inf")}, {"steps": 0}, {"steps": 1.5},
])
def test_invalid_sampling(model, options):
    with pytest.raises(ValueError):
        generate_story(model, ["rocket", "moon", "friendly"], **options)


def test_ar_preserves_evaluation_keywords(model):
    model.causal = True
    keywords = model.tokenizer.encode("rocket moon friendly")
    # Force the first keyword followed by EOS to exercise keyword removal.
    with torch.no_grad():
        model.weight.fill_(-torch.inf)
        model.weight[model.tokenizer.SEP_ID, keywords[0]] = 0
        model.weight[keywords[0], model.tokenizer.EOS_ID] = 0

    result = generate_from_tokens(model, keywords)
    assert keywords == [5, 6, 7]
    assert result["story"] == "rocket"
    assert result["token_count"] == 1


def test_diffusion_seed_is_isolated(model):
    with torch.no_grad():
        model.weight.zero_()
        model.weight[:, :5] = -torch.inf
    keywords = ["rocket", "moon", "friendly"]
    state = torch.get_rng_state()
    first = generate_story(model, keywords, steps=2, seed=42)
    second = generate_story(model, keywords, steps=2, seed=42)
    assert first["story"] == second["story"]
    assert torch.equal(state, torch.get_rng_state())
