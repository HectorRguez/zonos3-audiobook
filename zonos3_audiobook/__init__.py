"""High-throughput EPUB -> 44.1 kHz chaptered M4B engine powered by Zyphra/ZONOS3-Mini."""
from .audio import encode_mastered_mp3
from .engine import (
    DEFAULT_VOICES,
    Zonos3BatchEngine,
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
from .m4b import M4BSegmentEncoder
from .text import rechunk_passages

__all__ = [
    'DEFAULT_VOICES',
    'M4BSegmentEncoder',
    'PLAN_VERSION',
    'Zonos3BatchEngine',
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
