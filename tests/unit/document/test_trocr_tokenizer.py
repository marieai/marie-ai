from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest

from marie.document import trocr_ocr_processor as processor
from marie.models.unilm.trocr import trocr_models


@pytest.mark.parametrize('empty_file', [None, 'encoder.json', 'vocab.bpe'])
def test_invalid_tokenizer_stops_before_checkpoint_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_file: str | None
) -> None:
    tokenizer_dir = tmp_path / 'assets' / 'gpt2'
    if empty_file:
        tokenizer_dir.mkdir(parents=True)
        for filename in ('encoder.json', 'vocab.bpe'):
            (tokenizer_dir / filename).write_bytes(
                b'' if filename == empty_file else b'x'
            )

    monkeypatch.setattr(processor, '__model_path__', str(tmp_path))
    checkpoint_load = Mock(side_effect=AssertionError('unexpected checkpoint load'))
    monkeypatch.setattr(
        processor.fairseq.checkpoint_utils,
        'load_model_ensemble_and_task',
        checkpoint_load,
    )
    with pytest.raises(FileNotFoundError) as exc:
        processor.init('checkpoint.pt', device='cpu')
    assert str(tokenizer_dir / (empty_file or 'encoder.json')) in str(exc.value)


@pytest.mark.parametrize('decoder', ['roberta', 'roberta2'])
@pytest.mark.parametrize(
    'suffix,layers,model',
    [('-base', 12, None), ('', 6, 'roberta.base'), ('', 12, 'roberta.large')],
)
def test_roberta_receives_tokenizer_paths(
    monkeypatch: pytest.MonkeyPatch,
    decoder: str,
    suffix: str,
    layers: int,
    model: str | None,
) -> None:
    paths = {
        'gpt2_encoder_json': '/local/encoder.json',
        'gpt2_vocab_bpe': '/local/vocab.bpe',
    }
    args = Namespace(
        decoder_pretrained=decoder + suffix,
        decoder_layers=layers,
        decoder_embed_dim=32,
        decoder_embed_path=None,
        **paths,
    )
    monkeypatch.delenv('LOCAL_RANK', raising=False)
    monkeypatch.setattr(trocr_models, 'TrOCREncoder', Mock())
    monkeypatch.setattr(trocr_models.TrOCRModel, 'build_embedding', Mock())
    monkeypatch.setattr(trocr_models, 'TransformerDecoder', Mock())
    load = Mock(side_effect=StopIteration)
    monkeypatch.setattr(trocr_models.torch.hub, 'load', load)
    with pytest.raises(StopIteration):
        trocr_models.TrOCRModel.build_model(args, Mock())
    load.assert_called_once_with(
        'pytorch/fairseq:main', model or decoder + '.base', **paths
    )
