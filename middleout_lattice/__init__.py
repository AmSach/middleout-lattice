from .archive import ArchiveManifest, BlockMeta, FileRecord, compress_directory, decompress_directory, compress_file_bytes, decompress_file_bytes
from .codec import CodecResult, compress_bytes, decompress_bytes, compress_path, roundtrip_path
from .corpus import CorpusManifest, CorpusStore, compress_corpus, decompress_corpus
from .model_store import CompressedModelStore
from .mosaic import MosaicMeta, mosaic_encode, mosaic_decode, mosaic_candidates
from .neural import ByteTransformer, ModelConfig, load_model, save_model, count_parameters


def _missing_range_coder(*args, **kwargs):
    raise ImportError("range_coder is required for neural codec helpers. Install the 'range-coder' package to use compress_with_model/decompress_with_model.")


def _missing_fast_inference(*args, **kwargs):
    raise ImportError("fast_inference requires optional compression backends. Install the extra dependencies to use FastCompressor/benchmark_all_backends.")


try:
    from .neural_codec import (
        compress_with_model,
        decompress_with_model,
        compress_with_probs_fn,
        decompress_with_probs_fn,
        compress_file,
        decompress_file,
        benchmark,
    )
except ImportError:
    compress_with_model = _missing_range_coder
    decompress_with_model = _missing_range_coder
    compress_with_probs_fn = _missing_range_coder
    decompress_with_probs_fn = _missing_range_coder
    compress_file = _missing_range_coder
    decompress_file = _missing_range_coder
    benchmark = _missing_range_coder

try:
    from .fast_inference import FastCompressor, benchmark_all_backends
except ImportError:
    FastCompressor = _missing_fast_inference
    benchmark_all_backends = _missing_fast_inference

from .legacy_model import load_legacy_model
from .hybrid import HybridCompressor, HybridStore, compress_directory as compress_hybrid_directory, decompress_directory as decompress_hybrid_directory

__all__ = [
    # Archive
    "ArchiveManifest",
    "BlockMeta",
    "FileRecord",
    "compress_directory",
    "decompress_directory",
    "compress_file_bytes",
    "decompress_file_bytes",
    # Codec
    "CodecResult",
    "compress_bytes",
    "decompress_bytes",
    "compress_path",
    "roundtrip_path",
    # Corpus
    "CorpusManifest",
    "CorpusStore",
    "compress_corpus",
    "decompress_corpus",
    # Model store
    "CompressedModelStore",
    # Mosaic
    "MosaicMeta",
    "mosaic_encode",
    "mosaic_decode",
    "mosaic_candidates",
    # Neural
    "ByteTransformer",
    "ModelConfig",
    "load_model",
    "save_model",
    "load_legacy_model",
    "count_parameters",
    # Neural codec
    "compress_with_model",
    "decompress_with_model",
    "compress_with_probs_fn",
    "decompress_with_probs_fn",
    "compress_file",
    "decompress_file",
    "benchmark",
    # Fast inference
    "FastCompressor",
    "benchmark_all_backends",
]
