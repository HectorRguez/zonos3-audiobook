"""High-throughput EPUB -> 44.1 kHz chaptered M4B engine powered by Zyphra/ZONOS3-Mini."""
from .engine import (
    DEFAULT_VOICES,
    GpuProfiler,
    M4BSegmentEncoder,
    Zonos3BatchEngine,
    encode_m4b,
    encode_mastered_mp3,
    rechunk_passages,
    resolve_voice,
    resolve_voice_gain_db,
    synthesize_book,
)
from .epub import (
    PLAN_VERSION,
    extract_book,
    extract_cover,
    filter_passages,
    prepare_tts_text,
)

__all__ = [
    'DEFAULT_VOICES',
    'GpuProfiler',
    'M4BSegmentEncoder',
    'PLAN_VERSION',
    'Zonos3BatchEngine',
    'encode_m4b',
    'encode_mastered_mp3',
    'extract_book',
    'extract_cover',
    'filter_passages',
    'prepare_tts_text',
    'rechunk_passages',
    'resolve_voice',
    'resolve_voice_gain_db',
    'synthesize_book',
]
