from src.tokenizer import Tokenizer

def test_vocabulary_round_trip(tmp_path):
    path = tmp_path / "vocabulary.json"
    tokenizer = Tokenizer(load_existing=False, vocab_path=path)
    tokenizer.update("Hello, moon!")
    tokenizer.save()

    restored = Tokenizer(vocab_path=path)
    ids = restored.encode("Hello, moon!")
    assert ids == [5, 6, 7, 8]
    assert restored.decode(ids) == "hello, moon!"
    assert restored.encode("unknown") == [restored.UNK_ID]
    assert [restored.PAD_ID, restored.UNK_ID, restored.SEP_ID,
            restored.EOS_ID, restored.MASK_ID] == list(range(5))
