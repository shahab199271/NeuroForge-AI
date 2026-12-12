"""Transcript alignment regression tests. Maintainer: Shahab Baloochi."""
import pytest
import torch

from neuroforge.fusion_transcripts import attach_text, transcript_digest


@pytest.fixture
def inputs(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("neuroforge.fusion_transcripts.partition_rows",
                        lambda manifest, split: [SimpleNamespace(utterance_id=k)
                                                 for k in ("a", "b")])
    speech = {k: (torch.ones(2), torch.zeros(1), torch.tensor([True, False]))
              for k in ("a", "b")}
    return speech, {"a": "Hello", "b": None}


class Encoder:
    hidden_size = 3

    def __init__(self):
        self.seen = []

    def encode(self, value):
        self.seen.append(value)
        return torch.ones(3)


def test_alignment(inputs):
    speech, transcripts = inputs
    encoder = Encoder()
    result = attach_text({}, "train", speech, transcripts, encoder,
                         expected_transcript_sha256=transcript_digest(transcripts))
    assert encoder.seen == ["Hello"]
    assert result["a"][2].tolist() == [True, True]
    assert result["b"][2].tolist() == [True, False]
    torch.testing.assert_close(result["b"][1], torch.zeros(3))


@pytest.mark.parametrize("extra", [True, False])
def test_reject_before_encoding(inputs, extra):
    speech, transcripts = inputs
    encoder = Encoder()
    digest = transcript_digest(transcripts)
    transcripts["heldout" if extra else "a"] = "Changed"
    with pytest.raises(ValueError):
        attach_text({}, "train", speech, transcripts, encoder,
                    expected_transcript_sha256=digest)
    assert encoder.seen == []
