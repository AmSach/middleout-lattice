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
        compress_with_model_parallel,
        decompress_with_model_parallel,
        compressed_neural_path,
        restored_neural_path,
        compress_with_probs_fn,
        decompress_with_probs_fn,
        compress_file,
        decompress_file,
        benchmark,
    )
except ImportError:
    compress_with_model = _missing_range_coder
    decompress_with_model = _missing_range_coder
    compress_with_model_parallel = _missing_range_coder
    decompress_with_model_parallel = _missing_range_coder
    compressed_neural_path = _missing_range_coder
    restored_neural_path = _missing_range_coder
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

__all__ = [
    "ArchiveManifest",
    "BlockMeta",
    "FileRecord",
    "compress_directory",
    "decompress_directory",
    "compress_file_bytes",
    "decompress_file_bytes",
    "CodecResult",
    "compress_bytes",
    "decompress_bytes",
    "compress_path",
    "roundtrip_path",
    "CorpusManifest",
    "CorpusStore",
    "compress_corpus",
    "decompress_corpus",
    "CompressedModelStore",
    "MosaicMeta",
    "mosaic_encode",
    "mosaic_decode",
    "mosaic_candidates",
    "ByteTransformer",
    "ModelConfig",
    "load_model",
    "save_model",
    "load_legacy_model",
    "count_parameters",
    "compress_with_model",
    "decompress_with_model",
    "compress_with_model_parallel",
    "decompress_with_model_parallel",
    "compressed_neural_path",
    "restored_neural_path",
    "compress_with_probs_fn",
    "decompress_with_probs_fn",
    "compress_file",
    "decompress_file",
    "benchmark",
    "FastCompressor",
    "benchmark_all_backends",
]
