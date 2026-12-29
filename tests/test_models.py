import pytest
import torch

from src.diffusion import maskStory
from src.models import MASK_ID, SEP_ID, StoryTransformer


@pytest.mark.parametrize("causal", [True, False])
def test_attention(causal):
    torch.manual_seed(0)
    model = StoryTransformer(vocabSize=10, causal=causal).eval()
    # Only the final token differs. Earlier predictions should change only for diffusion.
    inputs = torch.tensor([[5, 6, 7, SEP_ID, 8], [5, 6, 7, SEP_ID, 9]])
    with torch.no_grad():
        logits = model(inputs)

    assert logits.shape == (2, 5, 10)
    assert torch.allclose(logits[0, :-1], logits[1, :-1], atol=1e-5, rtol=1e-4) == causal


def test_masking_preserves_keywords_and_separator():
    batch = torch.tensor([[5, 6, 7, SEP_ID, 8, 9]] * 2)
    noisy, mask = maskStory(batch, torch.tensor([0.0, 1.0]))
    assert not mask[0].any()
    assert torch.equal(noisy[0], batch[0])
    assert mask[1].tolist() == [False] * 4 + [True, True]
    assert noisy[1].tolist() == [5, 6, 7, SEP_ID, MASK_ID, MASK_ID]
