import pytest

from src.inference import generate_story
from src.model_loader import load_model


@pytest.mark.parametrize("name", ["ar", "diffusion"])
def test_pretrained_generation(name):
    model = load_model(name, device="cpu")
    assert not model.training
    assert model.causal == (name == "ar")
    assert len(model.tokenizer) == model.embedding.num_embeddings

    result = generate_story(model, ["rocket", "moon", "friendly"], steps=8, seed=42)
    assert result["model"] == name
    assert result["story"].strip()
    assert result["token_count"] > 0
    assert result["generation_time"] > 0
