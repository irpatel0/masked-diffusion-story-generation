import pytest
import torch
from safetensors.torch import save_file

from src import model_loader
from src.tokenizer import Tokenizer


@pytest.mark.parametrize("local", [True, False])
def test_checkpoint_source(tmp_path, monkeypatch, local):
    monkeypatch.setattr(model_loader, "DATA_DIR", tmp_path)
    # Use a small checkpoint so the unit test doesn't need trained weights.
    monkeypatch.setattr(
        model_loader, "StoryTransformer", lambda vocabSize, causal: torch.nn.Embedding(vocabSize, 2)
    )
    vocab = "saved_tokenizer" if local else "vocabulary.json"
    tokenizer = Tokenizer(load_existing=False, vocab_path=tmp_path / vocab)
    tokenizer.update("rocket")
    tokenizer.save()
    weights = torch.nn.Embedding(len(tokenizer), 2).state_dict()
    if local:
        torch.save(weights, tmp_path / "autoregressive.pt")
    else:
        save_file(weights, tmp_path / "autoregressive.safetensors")

    def download(repo_id, filename, revision):
        assert not local
        assert repo_id == model_loader.REPO_ID
        assert revision == model_loader.REVISION
        return tmp_path / filename

    monkeypatch.setattr(model_loader, "hf_hub_download", download)
    model = model_loader.load_model("ar", device="cpu", local=local)
    assert torch.equal(model.weight, weights["weight"])
    assert model.tokenizer.encode("rocket") == [5]
    assert not model.training


@pytest.mark.parametrize("missing", ["diffusion.pt", "saved_tokenizer"])
def test_missing_local_file(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(model_loader, "DATA_DIR", tmp_path)
    if missing == "saved_tokenizer":
        (tmp_path / "diffusion.pt").touch()
    with pytest.raises(FileNotFoundError, match=missing):
        model_loader.load_model("diffusion", local=True)


def test_unknown_model():
    with pytest.raises(ValueError, match="model_type"):
        model_loader.load_model("unknown")
