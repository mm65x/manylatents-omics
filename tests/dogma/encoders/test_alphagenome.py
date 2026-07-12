"""Tests for AlphaGenomeEncoder."""

from enum import Enum
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


class TestAlphaGenomeEncoderUnit:
    """Unit tests for AlphaGenomeEncoder (no model loading)."""

    def test_modality_is_dna(self):
        """modality property should return 'dna'."""
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(device="cpu")
        assert encoder.modality == "dna"

    def test_embedding_dim(self):
        """embedding_dim should match MODELS config."""
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(model_name="alphagenome", device="cpu")
        assert encoder.embedding_dim == 1536

        encoder_128bp = AlphaGenomeEncoder(model_name="alphagenome_128bp", device="cpu")
        assert encoder_128bp.embedding_dim == 3072

    def test_context_length(self):
        """context_length should be 1M bp."""
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(device="cpu")
        assert encoder.context_length == 1_048_576

    def test_local_weights_use_checkpoint_loader(self, tmp_path):
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        weights = tmp_path / "checkpoint"
        weights.mkdir()
        calls = []

        class ModelFactory:
            @staticmethod
            def create(path, *, device):
                calls.append((path, device))
                return "model"

            @staticmethod
            def create_from_huggingface(*args, **kwargs):
                raise AssertionError("local checkpoints must not use the Hub loader")

        encoder = AlphaGenomeEncoder(device="cpu", weights_path=str(weights))
        assert encoder._create_model(ModelFactory, "cpu-device") == "model"
        assert calls == [(str(weights.resolve()), "cpu-device")]

    def test_missing_local_weights_fail_before_hub_login(self, tmp_path):
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        missing = tmp_path / "missing"
        encoder = AlphaGenomeEncoder(device="cpu", weights_path=str(missing))
        with pytest.raises(FileNotFoundError, match="weights do not exist"):
            encoder._create_model(SimpleNamespace(), None)

    def test_predict_tracks_selects_exact_metadata_rows(self, monkeypatch):
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        class OutputType(Enum):
            DNASE = 1

        assay_id = "DNASE/EFO:0001187 DNase-seq/."
        metadata = SimpleNamespace(
            dnase=pd.DataFrame(
                {
                    "name": ["padding", "other", "EFO:0001187 DNase-seq"],
                    "strand": [".", ".", "."],
                }
            ),
            padding={OutputType.DNASE: np.array([True, False, False])},
            resolution=lambda output_type: 1,
        )
        track_data = SimpleNamespace(
            values=np.column_stack((np.zeros(32), np.arange(32, dtype=np.float32)))
        )

        class Model:
            def predict_sequence(self, sequence, requested_outputs, ontology_terms):
                assert sequence == "A" * 32
                assert requested_outputs == [OutputType.DNASE]
                assert ontology_terms is None
                return SimpleNamespace(get=lambda output_type: track_data)

        encoder = AlphaGenomeEncoder(device="cpu")
        encoder._model = Model()
        encoder._dna_model = SimpleNamespace(OutputType=OutputType)
        monkeypatch.setattr(encoder, "_load_human_metadata", lambda: metadata)

        result = encoder.predict_tracks(
            "A" * 32,
            [assay_id],
            {"chrom": "chr1", "start_0based": 10, "end_0based": 42},
        )

        assert set(result) == {assay_id}
        assert result[assay_id]["cell_type"] == "HepG2"
        assert result[assay_id]["resolution_bp"] == 1
        np.testing.assert_array_equal(result[assay_id]["values"], np.arange(32))

    def test_invalid_model_name(self):
        """Should raise ValueError for invalid model_name."""
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        with pytest.raises(ValueError, match="model_name must be one of"):
            AlphaGenomeEncoder(model_name="invalid_model", device="cpu")

    def test_split_sequence(self):
        """_split_sequence should create overlapping chunks."""
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        seq = "ATGC" * 100  # 400 bp
        chunks = AlphaGenomeEncoder._split_sequence(seq, chunk_size=100, overlap=20)

        assert len(chunks) == 5  # 400 bp / (100-20) = 5 chunks
        assert all(len(c) <= 100 for c in chunks)

    def test_split_sequence_overlap_error(self):
        """Should raise ValueError if overlap >= chunk_size."""
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        with pytest.raises(ValueError, match="overlap .* must be < chunk_size"):
            AlphaGenomeEncoder._split_sequence("ATGC", chunk_size=100, overlap=100)


def test_import_from_encoders():
    """AlphaGenomeEncoder should be importable from encoders module."""
    from manylatents.dogma.encoders import AlphaGenomeEncoder

    assert AlphaGenomeEncoder is not None


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for integration tests")
class TestAlphaGenomeEncoderGPU:
    """Integration tests requiring GPU and model weights.

    These tests download model weights from HuggingFace on first run.
    Run with: pytest -m gpu tests/dogma/encoders/test_alphagenome.py
    """

    def test_encode_returns_tensor(self):
        """encode() should return a PyTorch tensor with correct shape."""
        pytest.importorskip("jax")
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(device="cuda")
        # Short sequence for speed
        sequence = "ATGAAGTTTGGCGTCCGTGCCTGA" * 10  # 240 bp

        embedding = encoder.encode(sequence)

        assert isinstance(embedding, torch.Tensor)
        assert embedding.device.type == "cuda"
        assert embedding.shape == (1, encoder.embedding_dim)
        assert not torch.isnan(embedding).any()

    def test_encode_with_aggregation(self):
        """encode() with chunking should aggregate correctly."""
        pytest.importorskip("jax")
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(device="cuda")
        long_seq = "ATGC" * 1000  # 4000 bp

        # Mean aggregation (default)
        result_mean = encoder.encode(long_seq, chunk_size=1000, overlap=100, aggregate="mean")
        assert result_mean.shape == (1, encoder.embedding_dim)

        # Max aggregation
        result_max = encoder.encode(long_seq, chunk_size=1000, overlap=100, aggregate="max")
        assert result_max.shape == (1, encoder.embedding_dim)

        # No aggregation
        result_chunks = encoder.encode(long_seq, chunk_size=1000, overlap=100, aggregate=None)
        assert result_chunks.shape[0] > 1  # Multiple chunks
        assert result_chunks.shape[1] == encoder.embedding_dim

    def test_predict_returns_dict(self):
        """predict() should return dict of regulatory track tensors."""
        pytest.importorskip("jax")
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(device="cuda")
        sequence = "ATGAAGTTTGGCGTCCGTGCCTGA" * 10

        predictions = encoder.predict(sequence)

        assert isinstance(predictions, dict)
        assert len(predictions) > 0

        for name, tensor in predictions.items():
            assert isinstance(name, str)
            assert isinstance(tensor, torch.Tensor)
            assert tensor.device.type == "cuda"
            assert not torch.isnan(tensor).any()

    def test_predict_specific_outputs(self):
        """predict() should return only requested output types."""
        pytest.importorskip("jax")
        from manylatents.dogma.encoders import AlphaGenomeEncoder

        encoder = AlphaGenomeEncoder(device="cuda")
        sequence = "ATGAAGTTTGGCGTCCGTGCCTGA" * 10

        # Request only ATAC and DNASE
        predictions = encoder.predict(sequence, output_types=["ATAC", "DNASE"])

        assert "atac" in predictions or "dnase" in predictions
        # Should not have unrequested outputs
        assert "cage" not in predictions or "rna_seq" not in predictions
