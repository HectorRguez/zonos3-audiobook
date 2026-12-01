"""Core EPUB -> ZONOS3-Mini CUDA (zonos3-batch) -> mastered chaptered 44.1 kHz M4B engine.

Synthesizes length-ordered passages in continuous CUDA batches via `zonos3-batch` with GPU
speaker-prefix caching and persistent ZAC codec streams, trims dead edges & trailing breaths,
measures book-wide EBU R128 loudness (-18 LUFS), and overlaps parallel AAC encoding with
GPU synthesis before lossless M4B muxing with chapter markers and cover art.
"""
import argparse
import array
import concurrent.futures
import hashlib
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

from .epub import PLAN_VERSION, ensure_heading_punctuation, extract_book, extract_cover, filter_passages, prepare_tts_text

ROOT = Path(__file__).resolve().parent
_VOICE_LIST = json.loads((ROOT / 'voices.json').read_text(encoding='utf-8'))
DEFAULT_VOICES = {item['id']: item for item in _VOICE_LIST}
VOICES = DEFAULT_VOICES
_VOICE_ALIASES = {item['alias'].lower(): item['id'] for item in _VOICE_LIST if item.get('alias')}


def resolve_voice(voice: str | dict, voices: dict[str, dict] | None = None) -> dict:
    """Resolve a voice ID, short alias (e.g. 'rupert'), or explicit voice dict."""
    if isinstance(voice, dict):
        if not voice.get('language'):
            raise ValueError('Voice configuration must specify a language.')
        return voice
    registry = voices if voices is not None else VOICES
    if voice in registry:
        return registry[voice]
    alias_id = _VOICE_ALIASES.get(voice.strip().lower())
    if alias_id and alias_id in registry:
        return registry[alias_id]
    raise ValueError(f'Voz no disponible: {voice}')
SAMPLE_RATE = 44100
MAX_PASSAGE_CHARS = 420
MERGE_MIN_CHARS = 0
MIN_SENTENCE_CHUNK_CHARS = 45
CLAUSE_PAUSE_MS = 260
SENTENCE_PAUSE_MS = 580
EXPRESSIVE_SENTENCE_PAUSE_MS = 680
PARAGRAPH_PAUSE_MS = 950
HEADING_PAUSE_MS = 1150
SCENE_BREAK_PAUSE_MS = 1600
CHAPTER_PAUSE_MS = 1800
MAX_AUDIO_BYTES = 48 * 1024 * 1024
MODEL_ID = 'Zyphra/ZONOS3-Mini@backbone-ptq+zac-keep2'
TARGET_LUFS = -18.0
TRUE_PEAK_LIMIT_DB = -2.5
CHUNK_FADE_MS = 18.0
LOUDNESS_SAMPLE_CHUNKS = 120
# M4B encoding is cut into contiguous segments that are mastered + AAC-encoded in parallel, while the GPU
# is still synthesizing later parts of the book (see M4BSegmentEncoder / plan_synthesis_order).
AAC_FRAME_SAMPLES = 1024
ENCODE_SEGMENT_CHARS = 3000
MAX_ENCODE_SEGMENTS = 96
SEGMENT_CUT_MIN_PAUSE_MS = 500
PIPELINE_TAIL_FRACTION = 0.1
ENCODER_NICENESS = 10
SYNTH_RESERVED_VCPUS = 2.5
# zonos3-batch host-sync policy. CUDA's default spin-wait burns ~1.8 extra vCPUs on an L4 (3.6 vs 1.8)
# for ~2% speed; blocking sync leaves that CPU to the overlapped AAC encoders without tripping the quota.
DEFAULT_CUDA_SYNC = 'blocking'
CHECKPOINT_BUNDLE_INTERVAL_S = 20.0
_BUNDLE_MEMBER_RE = re.compile(r'\d{6}\.wav')

SAMPLE_TEXTS = {
    'es': (
        'Bienvenido a tu biblioteca de audiolibros. Convierte cualquier libro electrónico en un '
        'audiolibro completo con capítulos, listo para escuchar sin conexión donde quieras.'
    ),
    'en_us': (
        'Welcome to your audiobook library. Turn any EPUB book into a complete chaptered '
        'audiobook, ready to download and listen offline anywhere you go.'
    ),
    'en_gb': (
        'Welcome to your audiobook library. Turn any EPUB book into a complete chaptered '
        'audiobook, ready to download and listen offline wherever you happen to be.'
    ),
}


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(data)
    tmp.replace(path)


_ABBREV_END_RE = re.compile(
    r'(?:'
    r'\b(?:Dr|Dra|Sr|Sra|Srta|Mr|Mrs|Ms|Prof|St|Gen|Col|Capt|Lt|Sgt|Rev|Hon|Inc|Ltd|Co|Jr|'
    r'vs|etc|fig|vol|cap|art|pág|págs|núm|n\.º|p|pp|cf|e\.g|i\.e|U\.S|U\.K|EE|UU|a\.m|p\.m|'
    r'D|Dña|Excmo|Ilmo|Vd|Vds|Ud|Uds|Av|Avda|Pl|Tel|S\.A|S\.L)'
    r'|\b[A-ZÁÉÍÓÚÜÑ]'
    r')\.$',
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(
    r'([.!?…]+(?:[»”"\'\)\]]*))(?=\s+([A-ZÁÉÍÓÚÜÑ¿¡«“"\(\[]))'
)
_CLOSING_DELIMS = '»”"\')] '


def is_scene_break(text: str) -> bool:
    """Return True for purely decorative scene dividers (* * *, ---, • • •, §) with no spoken words."""
    s = (text or '').strip()
    return bool(s) and not any(ch.isalnum() for ch in s)


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into clean sentences without breaking abbreviations or lowercase dialogue tags."""
    text = text.strip()
    if not text:
        return []
    cuts: list[int] = []
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        end = match.end()
        if match.group(1).startswith('.') and _ABBREV_END_RE.search(text[:end]):
            continue
        cuts.append(end)
    if not cuts:
        return [text]
    out: list[str] = []
    prev = 0
    for cut in cuts:
        part = text[prev:cut].strip()
        if part:
            out.append(part)
        prev = cut
    tail = text[prev:].strip()
    if tail:
        out.append(tail)
    return out


def _split_long_sentence_at_clauses(text: str, max_chars: int = MAX_PASSAGE_CHARS) -> list[str]:
    """Fallback splitter when a single sentence exceeds max_chars: prefer ; : , clause boundaries."""
    text = text.strip()
    parts: list[str] = []
    while len(text) > max_chars:
        window = text[:max_chars + 1]
        sent_ends = [m.end() for m in re.finditer(r'[.!?…][»”"\']?(?=\s)', window)]
        clause_ends = [m.end() for m in re.finditer(r'[;:,][»”"\']?(?=\s)', window)]
        if sent_ends and sent_ends[-1] >= max_chars // 3:
            cut = sent_ends[-1]
        elif clause_ends and clause_ends[-1] >= max_chars // 3:
            cut = clause_ends[-1]
        else:
            cut = window.rfind(' ', 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


def split_sentence_bounded(
    text: str,
    max_chars: int = MAX_PASSAGE_CHARS,
    *,
    min_sentence_chars: int = MIN_SENTENCE_CHUNK_CHARS,
    preserve_single_block: bool = False,
):
    """Split paragraphs into natural audiobook sentence chunks bounded by max_chars."""
    text = text.strip()
    if not text:
        return
    if preserve_single_block or min_sentence_chars <= 0:
        for piece in _split_long_sentence_at_clauses(text, max_chars=max_chars):
            yield piece
        return

    sentences = split_sentences(text)
    grouped: list[str] = []
    pending_short = ''
    for sent in sentences:
        cur = f'{pending_short} {sent}'.strip() if pending_short else sent
        if len(cur) < min_sentence_chars:
            pending_short = cur
        else:
            grouped.append(cur)
            pending_short = ''
    if pending_short:
        if grouped and len(grouped[-1]) + 1 + len(pending_short) <= max_chars:
            grouped[-1] = grouped[-1] + ' ' + pending_short
        else:
            grouped.append(pending_short)

    for group in grouped:
        for piece in _split_long_sentence_at_clauses(group, max_chars=max_chars):
            yield piece


def _sentence_pause_ms(text: str, *, base_ms: int, expressive_ms: int, clause_ms: int) -> int:
    core = text.rstrip(_CLOSING_DELIMS)
    if core.endswith(('?', '!', '…')):
        return expressive_ms
    if core.endswith('.'):
        return base_ms
    return clause_ms


def rechunk_passages(
    passages,
    max_chars: int | None = None,
    merge_min_chars: int | None = None,
    *,
    language: str = '',
    min_sentence_chars: int | None = None,
):
    if max_chars is None:
        max_chars = int(os.environ.get('ZONOS3_MAX_PASSAGE_CHARS', str(MAX_PASSAGE_CHARS)))
    if merge_min_chars is None:
        merge_min_chars = int(os.environ.get('ZONOS3_MERGE_MIN_CHARS', str(MERGE_MIN_CHARS)))
    if min_sentence_chars is None:
        min_sentence_chars = int(os.environ.get('ZONOS3_MIN_SENTENCE_CHARS', str(MIN_SENTENCE_CHUNK_CHARS)))

    sent_pause = int(os.environ.get('ZONOS3_SENTENCE_PAUSE_MS', str(SENTENCE_PAUSE_MS)))
    expr_pause = int(os.environ.get('ZONOS3_EXPRESSIVE_PAUSE_MS', str(EXPRESSIVE_SENTENCE_PAUSE_MS)))
    clause_pause = int(os.environ.get('ZONOS3_CLAUSE_PAUSE_MS', str(CLAUSE_PAUSE_MS)))
    para_pause = int(os.environ.get('ZONOS3_PARAGRAPH_PAUSE_MS', str(PARAGRAPH_PAUSE_MS)))
    head_pause = int(os.environ.get('ZONOS3_HEADING_PAUSE_MS', str(HEADING_PAUSE_MS)))
    scene_pause = int(os.environ.get('ZONOS3_SCENE_BREAK_PAUSE_MS', str(SCENE_BREAK_PAUSE_MS)))
    chapter_pause = int(os.environ.get('ZONOS3_CHAPTER_PAUSE_MS', str(CHAPTER_PAUSE_MS)))

    split_out = []
    for p in passages:
        is_heading = bool(p.get('is_heading', False))
        raw_text = p['text']
        if is_scene_break(raw_text):
            if split_out and split_out[-1]['chapter'] == p['chapter']:
                split_out[-1]['pause_ms'] = max(split_out[-1]['pause_ms'], scene_pause)
            continue
        if language:
            raw_text = prepare_tts_text(raw_text, language=language, is_heading=is_heading)
        elif is_heading:
            raw_text = ensure_heading_punctuation(raw_text, is_heading=True)
        pieces = list(
            split_sentence_bounded(
                raw_text,
                max_chars=max_chars,
                min_sentence_chars=min_sentence_chars,
                preserve_single_block=is_heading,
            )
        )
        raw_pause = int(p.get('pause_ms', 650))
        if raw_pause >= 1200:
            end_pause = max(raw_pause, chapter_pause)
        elif is_heading:
            end_pause = max(raw_pause, head_pause)
        elif raw_pause == 650:
            end_pause = para_pause
        else:
            end_pause = raw_pause

        for i, text in enumerate(pieces):
            if i == len(pieces) - 1:
                pause_ms = end_pause
            else:
                pause_ms = _sentence_pause_ms(
                    text,
                    base_ms=sent_pause,
                    expressive_ms=expr_pause,
                    clause_ms=clause_pause,
                )
            entry = {'text': text, 'chapter': p['chapter'], 'pause_ms': pause_ms}
            if is_heading:
                entry['_is_head'] = True
            split_out.append(entry)

    if merge_min_chars <= 0 or len(split_out) <= 1:
        for item in split_out:
            item.pop('_is_head', None)
        return split_out

    # Merge adjacent short paragraphs within the SAME chapter up to max_chars while
    # preserving chapter boundaries, opening chapter titles, and terminal pauses.
    merged = []
    seen_chapters: set[int] = set()
    for p in split_out:
        is_chapter_first = p['chapter'] not in seen_chapters
        seen_chapters.add(p['chapter'])
        prev = merged[-1] if merged else None
        prev_is_heading = (
            prev is not None
            and (prev.get('_is_head') or prev['pause_ms'] >= head_pause)
        )
        if (
            prev is not None
            and not is_chapter_first
            and not prev_is_heading
            and prev['chapter'] == p['chapter']
            and (len(prev['text']) < merge_min_chars or len(p['text']) < merge_min_chars)
            and len(prev['text']) + 1 + len(p['text']) <= max_chars
        ):
            sep = ' ' if prev['text'][-1:] in '.!?…»”"\'' else '. '
            if len(prev['text']) + len(sep) + len(p['text']) <= max_chars:
                prev['text'] = prev['text'] + sep + p['text']
                prev['pause_ms'] = p['pause_ms']
                continue
        item = dict(p)
        if is_chapter_first and len(p['text']) < 140:
            item['_is_head'] = True
        merged.append(item)
    for item in merged:
        item.pop('_is_head', None)
    return merged


def wav_frames(data: bytes) -> int:
    try:
        with wave.open(io.BytesIO(data), 'rb') as audio:
            frames = audio.getnframes()
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError('Formato de audio inesperado de ZONOS3.')
            if frames <= 0 or len(audio.readframes(frames)) != frames * 2:
                raise ValueError('La respuesta de audio de ZONOS3 está incompleta.')
            return frames
    except (wave.Error, EOFError) as exc:
        raise ValueError('ZONOS3 no devolvió un archivo WAV válido.') from exc


def validate_passage_audio(data: bytes, text: str) -> int:
    """Validate WAV integrity and guard against autoregressive truncation/looping."""
    frames = wav_frames(data)
    seconds = frames / SAMPLE_RATE
    n = len(text.strip())
    if n >= 25:
        min_s = max(0.35, n / 48.0)
        max_s = max(12.0, n / 3.0)
        if seconds < min_s or seconds > max_s:
            raise ValueError(f'Duración anómala del fragmento ({seconds:.2f}s para {n} caracteres).')
    return frames


def cached_audio(path: Path, record):
    if not record or not path.exists():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.get('sha256'):
        return None
    try:
        frames = wav_frames(data)
        return frames if frames == record.get('frames') else None
    except ValueError:
        return None


def deterministic_seed(fingerprint: str, index: int, attempt: int = 0) -> int:
    h = hashlib.sha256(f'{fingerprint}:{index}:{attempt}'.encode()).digest()
    return int.from_bytes(h[:4], 'big') % 2_147_483_647


def ffmetadata_escape(text: str) -> str:
    return (
        str(text)
        .replace('\\', '\\\\')
        .replace('\n', ' ')
        .replace('\r', ' ')
        .replace('=', '\\=')
        .replace(';', '\\;')
        .replace('#', '\\#')
    )


def _pcm_to_samples(pcm: bytes) -> array.array:
    samples = array.array('h')
    samples.frombytes(pcm)
    if sys.byteorder != 'little':
        samples.byteswap()
    return samples


def _samples_to_pcm(samples: array.array) -> bytes:
    if sys.byteorder != 'little':
        out = array.array('h', samples)
        out.byteswap()
        return out.tobytes()
    return samples.tobytes()


def read_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path), 'rb') as audio:
        return audio.readframes(audio.getnframes())


def read_wav_pcm_bytes(data: bytes) -> bytes:
    with wave.open(io.BytesIO(data), 'rb') as audio:
        return audio.readframes(audio.getnframes())


def _window_rms_db(samples: array.array, start: int, end: int) -> float:
    n = end - start
    if n <= 0:
        return -120.0
    step = 4 if n >= 200 else 1
    acc = 0.0
    cnt = 0
    for i in range(start, end, step):
        v = samples[i]
        acc += v * v
        cnt += 1
    rms = math.sqrt(acc / cnt) / 32768.0
    return 20.0 * math.log10(rms) if rms > 1e-9 else -120.0


def analyze_chunk_edges(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> tuple[int, int]:
    """Return safe (start_frame, end_frame) trimming excess dead silence and detached trailing breaths.

    Uses a relative threshold anchored to the chunk's own active speech level so quiet
    voices and soft final consonants (/s/, /t/, /f/) are never clipped. Purely silent
    chunks are returned unchanged.
    """
    samples = _pcm_to_samples(pcm)
    total = len(samples)
    win = max(1, int(sample_rate * 0.010))  # 10 ms analysis window
    n_win = (total + win - 1) // win
    if n_win < 4:
        return 0, total

    step_w = max(1, n_win // 40)
    probe = [_window_rms_db(samples, w * win, min(total, (w + 1) * win)) for w in range(0, n_win, step_w)]
    active = sorted(d for d in probe if d > -60.0)
    if not active:
        return 0, total

    active_db = active[int(len(active) * 0.6)]
    sil_thresh = max(-62.0, min(-40.0, active_db - 32.0))

    lead_w = 0
    while lead_w < n_win and _window_rms_db(samples, lead_w * win, min(total, (lead_w + 1) * win)) < sil_thresh:
        lead_w += 1
    if lead_w >= n_win:
        return 0, total

    trail_w = n_win - 1
    while trail_w > lead_w and _window_rms_db(samples, trail_w * win, min(total, (trail_w + 1) * win)) < sil_thresh:
        trail_w -= 1

    # Detect and drop a detached low-level trailing breath/gasp artifact after a clear >=180 ms
    # end-of-utterance silence gap (never trims final consonants or spoken words).
    max_lookback_w = min(trail_w - lead_w, 80)  # up to 800 ms from end
    if max_lookback_w >= 20:
        tail_dbs = [
            _window_rms_db(samples, (trail_w - k) * win, min(total, (trail_w - k + 1) * win))
            for k in range(max_lookback_w)
        ]
        burst_len = 0
        burst_max = -120.0
        while burst_len < len(tail_dbs) and tail_dbs[burst_len] >= sil_thresh:
            burst_max = max(burst_max, tail_dbs[burst_len])
            burst_len += 1
        if 1 <= burst_len <= 30 and burst_max <= active_db - 8.0:
            gap_len = 0
            idx = burst_len
            while idx < len(tail_dbs) and tail_dbs[idx] < sil_thresh:
                gap_len += 1
                idx += 1
            if gap_len >= 18 and idx < len(tail_dbs):
                trail_w = trail_w - idx

    lead_pad = int(sample_rate * 0.025)
    trail_pad = int(sample_rate * 0.060)
    start_f = max(0, lead_w * win - lead_pad)
    end_f = min(total, (trail_w + 1) * win + trail_pad)
    if end_f - start_f < min(total, int(sample_rate * 0.15)):
        return 0, total
    return start_f, end_f


def apply_cosine_fades(pcm: bytes, sample_rate: int = SAMPLE_RATE, *, fade_ms: float = CHUNK_FADE_MS) -> bytes:
    """Apply smooth raised-cosine (Hann) fade-in and fade-out to 16-bit mono PCM."""
    samples = _pcm_to_samples(pcm)
    n = len(samples)
    fade_frames = min(int(round(sample_rate * fade_ms / 1000.0)), n // 4)
    if fade_frames > 1:
        denom = fade_frames - 1
        for i in range(fade_frames):
            gain = 0.5 * (1.0 - math.cos(math.pi * i / denom))
            samples[i] = round(samples[i] * gain)
            samples[n - 1 - i] = round(samples[n - 1 - i] * gain)
    return _samples_to_pcm(samples)


def process_chunk_pcm(pcm: bytes, sample_rate: int = SAMPLE_RATE, *, fade_ms: float = CHUNK_FADE_MS) -> bytes:
    """Trim dead chunk edge silence/trailing breath artifacts and apply cosine boundary fades."""
    start_f, end_f = analyze_chunk_edges(pcm, sample_rate=sample_rate)
    sliced = pcm[start_f * 2:end_f * 2]
    return apply_cosine_fades(sliced, sample_rate=sample_rate, fade_ms=fade_ms)


def measure_pcm_loudness(
    pcm_chunks,
    ffmpeg: str,
    *,
    sample_rate: int = SAMPLE_RATE,
    niceness: int = 0,
) -> tuple[float, float]:
    """Measure post-highpass EBU R128 integrated loudness (LUFS) and true peak (dBFS)."""
    cmd = [
        str(ffmpeg), '-hide_banner', '-nostats',
        '-f', 's16le', '-ar', str(sample_rate), '-ac', '1', '-i', 'pipe:0',
        '-af', 'highpass=f=60,ebur128=peak=true:framelog=quiet',
        '-f', 'null', '-',
    ]
    with tempfile.TemporaryFile() as stderr_file:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file) as proc:
            _lower_priority(proc, niceness)
            try:
                for chunk in pcm_chunks:
                    if chunk:
                        proc.stdin.write(chunk)
                proc.stdin.close()
                rc = proc.wait()
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        stderr_file.seek(0)
        stderr_text = stderr_file.read().decode('utf-8', errors='replace')
    if rc != 0:
        raise RuntimeError('No se pudo analizar el volumen del audio con FFmpeg.')
    i_matches = re.findall(r'\bI:\s+([-\d.]+)\s+LUFS', stderr_text)
    tp_matches = re.findall(r'\bPeak:\s+([-\d.]+)\s+dBFS', stderr_text)
    in_lufs = float(i_matches[-1]) if i_matches else -70.0
    in_tp = float(tp_matches[-1]) if tp_matches else -120.0
    return in_lufs, in_tp


def compute_mastering_gain_db(
    integrated_lufs: float,
    true_peak_dbfs: float,
    *,
    target_lufs: float = TARGET_LUFS,
    limit_db: float = TRUE_PEAK_LIMIT_DB,
) -> float:
    """Compute constant linear gain (dB) to hit ~-18 LUFS cleanly with lookahead peak limiting."""
    if integrated_lufs <= -60.0 or not math.isfinite(integrated_lufs):
        return 0.0
    gain_db = target_lufs - integrated_lufs
    if math.isfinite(true_peak_dbfs) and true_peak_dbfs > -100.0:
        excess = max(0.0, (true_peak_dbfs + gain_db) - limit_db)
        gain_db += min(1.5, excess * 0.18)
    return max(-12.0, min(18.0, gain_db))


def build_mastering_filter(gain_db: float, *, limit_db: float = TRUE_PEAK_LIMIT_DB) -> str:
    """Build linear-safe ACX/EBU R128 audiobook mastering filter chain (no silence pumping)."""
    limit_linear = 10.0 ** (limit_db / 20.0)
    parts = ['highpass=f=60']
    if abs(gain_db) >= 0.05:
        parts.append(f'volume={gain_db:+.2f}dB')
    parts.append(f'alimiter=limit={limit_linear:.4f}:attack=5:release=50:level=false:asc=true:latency=true')
    return ','.join(parts)


def encode_mastered_mp3(
    pcm: bytes,
    out_path: Path,
    ffmpeg: str,
    *,
    sample_rate: int = SAMPLE_RATE,
    bitrate: str = '128k',
) -> dict:
    """Trim, fade, EBU R128 master, and encode mono PCM to an MP3 voice preview."""
    processed = process_chunk_pcm(pcm, sample_rate=sample_rate)
    in_lufs, in_tp = measure_pcm_loudness([processed], ffmpeg, sample_rate=sample_rate)
    gain_db = compute_mastering_gain_db(in_lufs, in_tp)
    af = build_mastering_filter(gain_db)
    subprocess.run(
        [
            str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 's16le', '-ar', str(sample_rate), '-ac', '1', '-i', 'pipe:0',
            '-af', af, '-b:a', bitrate, str(out_path),
        ],
        input=processed,
        check=True,
    )
    return {
        'in_lufs': in_lufs,
        'in_tp': in_tp,
        'gain_db': gain_db,
        'frames': len(processed) // 2,
    }


def loudness_probe_indices(n_chunks: int) -> list[int]:
    """Evenly spaced chunks whose integrated loudness sets the book-wide mastering gain."""
    if n_chunks <= LOUDNESS_SAMPLE_CHUNKS:
        return list(range(n_chunks))
    step = (n_chunks - 1) / (LOUDNESS_SAMPLE_CHUNKS - 1)
    return sorted({round(i * step) for i in range(LOUDNESS_SAMPLE_CHUNKS)})


def plan_encode_segments(passages, target_chars: int | None = None) -> list[list[int]]:
    """Cut the book into contiguous AAC encode segments that end on a sentence (or longer) pause."""
    n = len(passages)
    if n == 0:
        return []
    if target_chars is None:
        target_chars = int(os.environ.get('AUDIOBOOK_ENCODE_SEGMENT_CHARS', str(ENCODE_SEGMENT_CHARS)))
    total = sum(len(p['text']) for p in passages)
    target = max(1, target_chars, -(-total // MAX_ENCODE_SEGMENTS))
    segments: list[list[int]] = []
    cur: list[int] = []
    acc = 0
    for i, p in enumerate(passages):
        cur.append(i)
        acc += len(p['text'])
        long_pause = int(p.get('pause_ms', 0)) >= SEGMENT_CUT_MIN_PAUSE_MS
        if i + 1 < n and ((acc >= target and long_pause) or acc >= 3 * target):
            segments.append(cur)
            cur, acc = [], 0
    if cur:
        segments.append(cur)
    return segments


def plan_synthesis_order(
    passages,
    pending,
    segments: list[list[int]],
    *,
    batch_size: int,
    probes=None,
    tail_fraction: float | None = None,
) -> list[int]:
    """Order pending chunks so encode segments complete early without hurting GPU batching.

    1. Loudness probes first (longest-first), so the mastering gain is known within seconds.
    2. Segments in book order, longest-first inside each, so finished segments can be AAC-encoded
       on otherwise idle CPU while the GPU keeps synthesizing.
    3. A merged tail group (>= tail_fraction of the remaining text and >= one batch of the longest
       passages), sorted longest-first, so the final batch drains on short passages exactly like
       global longest-first ordering.
    """
    if tail_fraction is None:
        tail_fraction = float(os.environ.get('ZONOS3_PIPELINE_TAIL_FRACTION', str(PIPELINE_TAIL_FRACTION)))
    pending_set = set(pending)
    if probes is None:
        probes = loudness_probe_indices(len(passages))
    probe_ids = [i for i in probes if i in pending_set]
    skip = set(probe_ids)

    def key(i: int):
        return (-len(passages[i]['text']), i)

    def rest(seg):
        return [i for i in seg if i in pending_set and i not in skip]

    rest_chars = sum(len(passages[i]['text']) for i in pending_set if i not in skip)
    longest = max((len(passages[i]['text']) for i in pending_set), default=0)
    tail_target = max(tail_fraction * rest_chars, max(1, batch_size) * longest)
    tail_start = len(segments)
    acc = 0
    while tail_start > 0 and acc < tail_target:
        tail_start -= 1
        acc += sum(len(passages[i]['text']) for i in rest(segments[tail_start]))

    order = sorted(probe_ids, key=key)
    for seg in segments[:tail_start]:
        order.extend(sorted(rest(seg), key=key))
    order.extend(sorted((i for seg in segments[tail_start:] for i in rest(seg)), key=key))
    return order


def aligned_segment_frames(planned_frames: int, last_pause_frames: int) -> int:
    """Whole-AAC-frame timeline budget for a segment, close to its planned length.

    The segment is encoded as (budget - 1024) samples; the encoder's 1024-sample priming then fills
    the budget exactly. The trimmed samples always come out of the segment's trailing pause.
    """
    f = AAC_FRAME_SAMPLES
    minimum = -(-(planned_frames - last_pause_frames + f) // f)
    nearest = (planned_frames + f // 2) // f
    return max(minimum, nearest, 1) * f


def count_adts_frames(path: Path) -> int:
    """Count raw AAC frames in an ADTS stream, validating every header."""
    data = path.read_bytes()
    size = len(data)
    pos = 0
    frames = 0
    while pos < size:
        if pos + 7 > size or data[pos] != 0xFF or (data[pos + 1] & 0xF0) != 0xF0:
            raise ValueError('Flujo AAC (ADTS) desincronizado.')
        frame_len = ((data[pos + 3] & 0x03) << 11) | (data[pos + 4] << 3) | (data[pos + 5] >> 5)
        if frame_len < 7 or pos + frame_len > size:
            raise ValueError('Flujo AAC (ADTS) truncado.')
        frames += (data[pos + 6] & 0x03) + 1
        pos += frame_len
    return frames


def cgroup_cpu_quota() -> float | None:
    """CPU limit enforced by the container's cgroup (Cloud Run caps vCPUs this way, not via affinity)."""
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()[:2]
        if quota != 'max' and int(period) > 0:
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota_us = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text())
        period_us = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text())
        if quota_us > 0 and period_us > 0:
            return quota_us / period_us
    except (OSError, ValueError):
        pass
    return None


def cgroup_cpu_throttled_s() -> float | None:
    """Cumulative time the container's threads were stalled by its CPU quota."""
    for path, key, scale in (
        ('/sys/fs/cgroup/cpu.stat', 'throttled_usec', 1e-6),
        ('/sys/fs/cgroup/cpu/cpu.stat', 'throttled_time', 1e-9),
    ):
        try:
            for line in Path(path).read_text().splitlines():
                name, _, value = line.partition(' ')
                if name == key:
                    return int(value) * scale
        except (OSError, ValueError):
            continue
    return None


def available_cpus() -> int:
    """vCPUs this process can actually use: affinity capped by the cgroup CPU quota.

    On Cloud Run the instance exposes more logical CPUs than it is allowed to use (a 4-vCPU job sees 8),
    and exceeding the quota stalls every thread in the container, including the GPU feeder.
    """
    override = os.environ.get('AUDIOBOOK_CPUS', '').strip()
    if override:
        return max(1, int(override))
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    quota = cgroup_cpu_quota()
    if quota:
        n = min(n, max(1, int(quota + 0.5)))
    return max(1, n)


def _lower_priority(proc: subprocess.Popen, niceness: int):
    if niceness <= 0:
        return
    try:
        os.setpriority(os.PRIO_PROCESS, proc.pid, niceness)
    except (OSError, AttributeError):
        pass


class M4BSegmentEncoder:
    """Frame-exact, segment-parallel EBU R128 mastering + AAC encoder that can run during synthesis.

    The book is cut into contiguous segments (`plan_encode_segments`). A segment is encoded as soon as
    every chunk in it exists and the book-wide mastering gain is known (measured on the loudness probe
    chunks, which the synthesis order puts first). While synthesis runs, encoders are limited and run at
    low CPU priority so they only use cycles the GPU feeder leaves idle; afterwards they use every vCPU.

    Every segment's timeline budget is a whole number of 1024-sample AAC frames and is encoded without
    its last frame, so the encoder's priming frame fills it exactly. Byte-concatenated ADTS segments
    therefore decode to the planned timeline sample for sample: no drift at segment joins, container
    duration equals decoded duration, and chapter marks land on their first passage.
    """

    def __init__(
        self,
        output: Path,
        passages,
        ffmpeg: str,
        ffprobe: str,
        *,
        title: str,
        author: str = '',
        chapter_titles: list[str] | None = None,
        cover_path: Path | None = None,
        segments: list[list[int]] | None = None,
        workers: int | None = None,
        workers_during_synthesis: int | None = None,
    ):
        if not passages:
            raise ValueError('No hay fragmentos que codificar.')
        self.output = Path(output)
        self.passages = passages
        self.ffmpeg = str(ffmpeg)
        self.ffprobe = str(ffprobe)
        self.title = title
        self.author = author
        self.chapter_titles = chapter_titles
        self.cover_path = cover_path
        self.segments = segments if segments is not None else plan_encode_segments(passages)
        n = len(passages)
        if [i for seg in self.segments for i in seg] != list(range(n)):
            raise ValueError('Los segmentos de codificación deben cubrir el libro en orden.')
        self.chunk_paths = [self.output / 'chunks' / f'{i:06d}.wav' for i in range(n)]
        self.seg_dir = self.output / 'segments'
        self.aac_coder = os.environ.get('AUDIOBOOK_AAC_CODER', 'fast').strip() or 'fast'
        self.bitrate = os.environ.get('AUDIOBOOK_AAC_BITRATE', '96k').strip() or '96k'
        cpus = available_cpus()
        self.workers = max(1, int(workers or os.environ.get('AUDIOBOOK_AAC_WORKERS') or cpus))
        if workers_during_synthesis is None:
            # zonos3-batch needs ~2 vCPUs (CUDA launches, sampling, ZAC lanes); going over the cgroup
            # quota stalls it and idles the GPU, so encoders only get what is left.
            reserved = float(os.environ.get('AUDIOBOOK_SYNTH_RESERVED_VCPUS', str(SYNTH_RESERVED_VCPUS)))
            workers_during_synthesis = int(
                os.environ.get('AUDIOBOOK_AAC_WORKERS_DURING_SYNTH') or max(1, int(cpus - reserved))
            )
        self._limit = max(1, min(self.workers, workers_during_synthesis))
        self.pause_frames = [round(SAMPLE_RATE * p['pause_ms'] / 1000) for p in passages]
        self.probes = loudness_probe_indices(n)
        self._probe_set = set(self.probes)
        self._seg_of = [0] * n
        for k, seg in enumerate(self.segments):
            for i in seg:
                self._seg_of[i] = k
        self.spans: list[tuple[int, int] | None] = [None] * n
        self._seg_missing = [len(seg) for seg in self.segments]
        self._seg_frames = [0] * len(self.segments)
        self._probes_missing = len(self._probe_set)
        self._waiting_gain: list[int] = []
        self.mastering_af: str | None = None
        self._cond = threading.Condition()
        self._queue: queue.Queue = queue.Queue()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='aac')
        self._futures: list[concurrent.futures.Future] = []
        self._procs: set[subprocess.Popen] = set()
        self._active = 0
        self._synth_done = False
        self._aborted = False
        self._errors: list[BaseException] = []
        self._analyzer: threading.Thread | None = None
        self._loudness_thread: threading.Thread | None = None
        self._t_start = 0.0
        self._t_synth_done = 0.0
        self.stats: dict = {
            'segments': len(self.segments),
            'workers': self.workers,
            'workers_during_synthesis': self._limit,
            'segments_encoded_during_synthesis': 0,
        }

    # -- lifecycle -------------------------------------------------------------------------------

    def start(self, ready=()):
        """Start the analysis thread and queue chunks that already exist (resumed checkpoints)."""
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self._t_start = time.monotonic()
        self._analyzer = threading.Thread(target=self._analysis_loop, name='chunk-analysis', daemon=True)
        self._analyzer.start()
        # The loudness meter streams probe chunks (in fixed index order) as soon as each is analyzed,
        # so the mastering gain is ready moments after the last probe is synthesized.
        self._loudness_thread = threading.Thread(target=self._measure_gain, name='loudness', daemon=True)
        self._loudness_thread.start()
        for idx in sorted(set(ready), key=lambda i: (i not in self._probe_set, i)):
            self._queue.put(int(idx))

    def chunk_ready(self, index: int):
        """Thread-safe: a verified chunk WAV for `index` has been written to disk."""
        self._queue.put(int(index))

    def synthesis_done(self):
        """Synthesis has released the GPU feeder's CPU: let encoders use every vCPU."""
        with self._cond:
            if not self._synth_done:
                self._synth_done = True
                self._t_synth_done = time.monotonic()
                self._limit = self.workers
                self._cond.notify_all()

    def abort(self):
        with self._cond:
            self._aborted = True
            procs = list(self._procs)
            self._cond.notify_all()
        for proc in procs:
            try:
                proc.kill()
            except OSError:
                pass
        self._queue.put(None)
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._analyzer is not None:
            self._analyzer.join(timeout=10)
        if self._loudness_thread is not None:
            self._loudness_thread.join(timeout=10)
        shutil.rmtree(self.seg_dir, ignore_errors=True)

    def finish(self, *, out_chapters: list[dict] | None = None) -> float:
        """Wait for every segment, then mux the chaptered M4B. Returns the book duration in seconds."""
        self.synthesis_done()
        t_finish = time.monotonic()
        self._queue.put(None)
        if self._analyzer is not None:
            self._analyzer.join()
        self._raise_if_failed()
        if any(span is None for span in self.spans):
            raise RuntimeError('Faltan fragmentos del libro por analizar.')
        if self._loudness_thread is not None:
            self._loudness_thread.join()
        self._raise_if_failed()
        with self._cond:
            futures = list(self._futures)
        for fut in futures:
            fut.result()
        self._raise_if_failed()
        self._pool.shutdown(wait=True)
        if any(f == 0 for f in self._seg_frames):
            raise RuntimeError('Faltan segmentos del M4B por codificar.')

        seg_start = []
        total = 0
        for frames in self._seg_frames:
            seg_start.append(total)
            total += frames
        # Content inside each segment starts after the encoder's 1024-sample priming frame.
        boundaries: list[int] = []
        for k, seg in enumerate(self.segments):
            pos = seg_start[k] + AAC_FRAME_SAMPLES
            for i in seg:
                if len(boundaries) <= self.passages[i]['chapter']:
                    boundaries.append(pos if boundaries else 0)
                start_f, end_f = self.spans[i]
                pos += (end_f - start_f) + self.pause_frames[i]
        boundaries.append(total)

        metadata = [';FFMETADATA1', f'title={ffmetadata_escape(self.title)}', f'album={ffmetadata_escape(self.title)}']
        if self.author:
            metadata.append(f'artist={ffmetadata_escape(self.author)}')
        computed_chapters: list[dict] = []
        titles = self.chapter_titles
        for chapter, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            label = titles[chapter] if titles and chapter < len(titles) and titles[chapter] else f'Capítulo {chapter + 1}'
            computed_chapters.append({'title': label, 'start_s': round(start / SAMPLE_RATE, 2)})
            metadata.extend([
                '[CHAPTER]',
                f'TIMEBASE=1/{SAMPLE_RATE}',
                f'START={start}',
                f'END={end}',
                f'title={ffmetadata_escape(label)}',
            ])
        if out_chapters is not None:
            out_chapters[:] = computed_chapters
        meta_path = self.output / 'chapters.ffmeta'
        meta_path.write_text('\n'.join(metadata) + '\n')

        cover_jpg = self._prepare_cover()
        partial = (self.output / 'audiobook.part.m4b').resolve()
        # Byte-concatenate the ADTS segments with ffmpeg's concat protocol (relative names, run inside
        # seg_dir). Feeding them through stdin instead stalls ffmpeg 6.1 for minutes when stream-copying
        # next to the stream-less ffmetadata input.
        concat_input = 'concat:' + '|'.join(f'seg_{k:04d}.aac' for k in range(len(self.segments)))
        cmd = [
            self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'aac', '-i', concat_input,
            '-i', str(meta_path.resolve()),
        ]
        if cover_jpg:
            cmd += ['-i', str(cover_jpg.resolve()), '-map', '0:a', '-map', '2:v']
        else:
            cmd += ['-map', '0:a']
        cmd += ['-map_metadata', '1', '-map_chapters', '1', '-c:a', 'copy']
        if cover_jpg:
            cmd += ['-c:v', 'copy', '-disposition:v:0', 'attached_pic']
        cmd += ['-movflags', '+faststart', str(partial)]
        if subprocess.run(cmd, cwd=self.seg_dir, stdin=subprocess.DEVNULL, check=False).returncode != 0:
            raise RuntimeError('No se pudo crear el archivo M4B.')

        info = json.loads(subprocess.check_output([
            self.ffprobe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(partial),
        ]))
        expected = total / SAMPLE_RATE
        if abs(float(info['format']['duration']) - expected) > 1.5:
            raise RuntimeError('El M4B final no contiene la duración completa del libro.')
        partial.replace(self.output / 'audiobook.m4b')
        shutil.rmtree(self.seg_dir, ignore_errors=True)
        now = time.monotonic()
        self.stats['post_synthesis_s'] = round(now - t_finish, 3)
        self.stats['total_s'] = round(now - self._t_start, 3)
        return expected

    # -- internals ---------------------------------------------------------------------------------

    def _raise_if_failed(self):
        with self._cond:
            err = self._errors[0] if self._errors else None
        if err is not None:
            raise err

    def _fail(self, exc: BaseException):
        with self._cond:
            if not self._aborted:
                self._errors.append(exc)
            self._aborted = True
            procs = list(self._procs)
            self._cond.notify_all()
        for proc in procs:
            try:
                proc.kill()
            except OSError:
                pass

    def _analysis_loop(self):
        while True:
            idx = self._queue.get()
            if idx is None or self._aborted:
                return
            if self.spans[idx] is not None:
                continue
            try:
                span = analyze_chunk_edges(read_wav_pcm(self.chunk_paths[idx]), sample_rate=SAMPLE_RATE)
            except BaseException as exc:
                self._fail(exc)
                return
            ready_segment = None
            with self._cond:
                self.spans[idx] = span
                if idx in self._probe_set:
                    self._probes_missing -= 1
                    self._cond.notify_all()
                k = self._seg_of[idx]
                self._seg_missing[k] -= 1
                if self._seg_missing[k] == 0:
                    if self.mastering_af is None:
                        self._waiting_gain.append(k)
                    else:
                        ready_segment = k
            if ready_segment is not None:
                self._submit(ready_segment)

    def _iter_probe_pcm(self):
        for idx in self.probes:
            with self._cond:
                while self.spans[idx] is None and not self._aborted:
                    self._cond.wait()
                if self._aborted:
                    return
                start_f, end_f = self.spans[idx]
            pcm = read_wav_pcm(self.chunk_paths[idx])
            yield apply_cosine_fades(pcm[start_f * 2:end_f * 2], sample_rate=SAMPLE_RATE)

    def _measure_gain(self):
        t0 = time.monotonic()
        try:
            in_lufs, in_tp = measure_pcm_loudness(
                self._iter_probe_pcm(),
                self.ffmpeg,
                niceness=0 if self._synth_done else ENCODER_NICENESS,
            )
            gain_db = compute_mastering_gain_db(in_lufs, in_tp)
        except BaseException as exc:
            self._fail(exc)
            return
        with self._cond:
            if self._aborted or self._probes_missing:
                return
            self.mastering_af = build_mastering_filter(gain_db)
            waiting, self._waiting_gain = self._waiting_gain, []
            self.stats.update({
                'in_lufs': in_lufs,
                'in_true_peak': in_tp,
                'gain_db': round(gain_db, 2),
                'loudness_s': round(time.monotonic() - t0, 3),
                'gain_ready_s': round(time.monotonic() - self._t_start, 3),
            })
        for k in sorted(waiting):
            self._submit(k)

    def _submit(self, k: int):
        with self._cond:
            if self._aborted:
                return
            try:
                self._futures.append(self._pool.submit(self._encode_segment, k))
            except RuntimeError:
                pass  # pool already shut down by abort()

    def _encode_segment(self, k: int):
        with self._cond:
            while self._active >= self._limit and not self._aborted:
                self._cond.wait()
            if self._aborted:
                return
            self._active += 1
            low_priority = not self._synth_done
        ok = False
        try:
            self._encode_segment_now(k, ENCODER_NICENESS if low_priority else 0)
            ok = True
        except BaseException as exc:
            self._fail(exc)
        finally:
            with self._cond:
                self._active -= 1
                if ok and not self._synth_done:
                    self.stats['segments_encoded_during_synthesis'] += 1
                self._cond.notify_all()

    def _encode_segment_now(self, k: int, niceness: int):
        idxs = self.segments[k]
        speech = sum(self.spans[i][1] - self.spans[i][0] for i in idxs)
        planned = speech + sum(self.pause_frames[i] for i in idxs)
        budget = aligned_segment_frames(planned, self.pause_frames[idxs[-1]])
        target = budget - AAC_FRAME_SAMPLES
        seg_file = self.seg_dir / f'seg_{k:04d}.aac'
        part = self.seg_dir / f'seg_{k:04d}.aac.part'
        cmd = [
            self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 's16le', '-ar', str(SAMPLE_RATE), '-ac', '1', '-i', 'pipe:0',
            '-af', self.mastering_af,
            '-c:a', 'aac', '-aac_coder', self.aac_coder, '-b:a', self.bitrate,
            '-f', 'adts', str(part),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        with self._cond:
            self._procs.add(proc)
        _lower_priority(proc, niceness)
        try:
            written = 0
            for pos, i in enumerate(idxs):
                start_f, end_f = self.spans[i]
                pcm = read_wav_pcm(self.chunk_paths[i])
                proc.stdin.write(apply_cosine_fades(pcm[start_f * 2:end_f * 2], sample_rate=SAMPLE_RATE))
                written += end_f - start_f
                pause = self.pause_frames[i] if pos + 1 < len(idxs) else target - written
                if pause > 0:
                    proc.stdin.write(b'\0' * (pause * 2))
                    written += pause
            proc.stdin.close()
            rc = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            with self._cond:
                self._procs.discard(proc)
        if rc != 0:
            raise RuntimeError('No se pudo codificar un segmento del M4B.')
        if written != target or count_adts_frames(part) * AAC_FRAME_SAMPLES != budget:
            raise RuntimeError(f'El segmento {k} del M4B no tiene la duración prevista.')
        part.replace(seg_file)
        with self._cond:
            self._seg_frames[k] = budget

    def _prepare_cover(self) -> Path | None:
        if not (self.cover_path and Path(self.cover_path).is_file()):
            return None
        candidate = self.output / 'cover.jpg'
        res = subprocess.run(
            [
                self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                '-i', str(self.cover_path),
                '-vf', "scale='min(1200,iw)':'min(1200,ih)':force_original_aspect_ratio=decrease",
                '-frames:v', '1', '-q:v', '3', str(candidate),
            ],
            check=False,
        )
        if res.returncode == 0 and candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        return None


def encode_m4b(
    output: Path,
    passages,
    frame_counts,
    title: str,
    ffmpeg: str,
    ffprobe: str,
    *,
    author: str = '',
    chapter_titles: list[str] | None = None,
    cover_path: Path | None = None,
    out_chapters: list[dict] | None = None,
) -> float:
    """Master and encode an already-synthesized book (every chunk on disk) into a chaptered M4B."""
    del frame_counts  # durations come from the trimmed chunk audio itself
    encoder = M4BSegmentEncoder(
        output,
        passages,
        ffmpeg,
        ffprobe,
        title=title,
        author=author,
        chapter_titles=chapter_titles,
        cover_path=cover_path,
    )
    encoder.synthesis_done()
    encoder.start(range(len(passages)))
    try:
        return encoder.finish(out_chapters=out_chapters)
    except BaseException:
        encoder.abort()
        raise


class Zonos3Client:
    """HTTP client talking to one local zonos3-server CUDA process (kept for unit test compatibility)."""

    def __init__(self, base_url: str, *, client=None, sleep=time.sleep):
        self.base_url = base_url.rstrip('/')
        if client is None:
            import httpx

            client = httpx.Client(
                base_url=self.base_url,
                timeout=httpx.Timeout(180, connect=10),
                follow_redirects=False,
            )
        self.client = client
        self.sleep = sleep

    def close(self):
        self.client.close()

    def wait_ready(self, timeout_s: float = 180.0):
        import httpx

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                r = self.client.get('/v2/health', timeout=5.0)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            self.sleep(0.5)
        raise RuntimeError(f'zonos3-server en {self.base_url} no respondió a tiempo.')

    def synthesize(self, text: str, voice: dict, seed: int) -> bytes:
        import httpx

        last_err = None
        for attempt in range(3):
            payload = {
                'text': text,
                'language': voice['language'],
                'text_normalization': True,
                'stream': False,
                'format': 'wav',
                'speaker_embedding_id': voice['speaker'],
                'short_text': 'auto',
                'seed': (seed + attempt * 7919) % 2_147_483_647,
            }
            try:
                with self.client.stream('POST', '/v2/generate', json=payload) as resp:
                    if resp.status_code == 200:
                        audio = bytearray()
                        for block in resp.iter_bytes():
                            audio.extend(block)
                            if len(audio) > MAX_AUDIO_BYTES:
                                raise ValueError('La respuesta de ZONOS3 supera el límite de audio.')
                        data = bytes(audio)
                        validate_passage_audio(data, text)
                        return data
                    if resp.status_code in (400, 422):
                        raise RuntimeError(f'ZONOS3 rechazó el fragmento (HTTP {resp.status_code}).')
                    last_err = RuntimeError(f'ZONOS3 devolvió HTTP {resp.status_code}.')
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
            if attempt < 2:
                self.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f'No se pudo sintetizar un fragmento con ZONOS3: {type(last_err).__name__}')


class Zonos3BatchEngine:
    """Direct C++ continuous-batching CUDA engine (`zonos3-batch`) with zero HTTP/JSON-schema overhead."""

    def __init__(
        self,
        *,
        batch_bin: str | None = None,
        model_path: str | None = None,
        zac_path: str | None = None,
        voices_dir: str | None = None,
        batch_size: int | None = None,
        zac_threads: int | None = None,
        max_frames: int | None = None,
        speaker_mode: str | None = None,
        order: str | None = None,
        no_prefix_cache: bool | None = None,
        use_cpu: bool | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        self.batch_bin = batch_bin or os.environ.get('ZONOS3_BATCH_BIN', '/usr/local/bin/zonos3-batch')
        self.model_path = model_path or os.environ.get('ZONOS3_MODEL_PATH', '/models/gguf/backbone-ptq.gguf')
        self.zac_path = zac_path or os.environ.get('ZONOS3_ZAC_PATH', '/models/gguf/zac-keep2.gguf')
        self.voices_dir = Path(voices_dir or os.environ.get('ZONOS3_VOICES_DIR', '/models/gguf/voices'))
        self.batch_size = max(1, batch_size if batch_size is not None else int(os.environ.get('ZONOS3_BATCH', '64')))
        self.zac_threads = max(1, zac_threads if zac_threads is not None else int(os.environ.get('ZONOS3_ZAC_THREADS', '4')))
        self.max_frames = max(64, max_frames if max_frames is not None else int(os.environ.get('ZONOS3_MAX_FRAMES', '1000')))
        self.speaker_mode = (speaker_mode or os.environ.get('ZONOS3_SPEAKER_MODE', 'reference')).strip().lower()
        self.order = (order or os.environ.get('ZONOS3_ORDER', 'longest')).strip().lower()
        if no_prefix_cache is None:
            self.no_prefix_cache = os.environ.get('ZONOS3_NO_PREFIX_CACHE', '').lower() in ('1', 'true', 'yes')
        else:
            self.no_prefix_cache = bool(no_prefix_cache)
        if use_cpu is None:
            self.use_cpu = os.environ.get('ZONOS3_ALLOW_CPU', '').lower() == 'true'
        else:
            self.use_cpu = bool(use_cpu)
        self.extra_env = dict(extra_env or {})

    def voice_file(self, voice: dict) -> tuple[str, str]:
        if voice.get('voice_embedding'):
            return '--voice-embedding', str(voice['voice_embedding'])
        if voice.get('voice_codes'):
            return '--voice-codes', str(voice['voice_codes'])
        stem = voice.get('voice_stem')
        if not stem:
            raise ValueError(f'Voz sin voice_stem configurado: {voice.get("id")}')
        if self.speaker_mode == 'embedding':
            path = self.voices_dir / f'{stem}.embedding.npy'
            return '--voice-embedding', str(path)
        path = self.voices_dir / f'{stem}.codes.npy'
        return '--voice-codes', str(path)

    def synthesize_batch(
        self,
        items: list[dict],
        chunks_dir: Path,
        *,
        voice: dict | None = None,
        on_chunk=None,
        should_stop=None,
        order: str | None = None,
    ) -> dict:
        """Run zonos3-batch over `items`. `order='fifo'` keeps the caller's manifest order."""
        if not items:
            return {'stopped': False, 'boot_s': 0.0, 'synth_s': 0.0}
        chunks_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = chunks_dir.parent / 'batch_manifest.json'
        stop_file = chunks_dir.parent / 'batch.stop'
        if stop_file.exists():
            stop_file.unlink()
        manifest_path.write_text(json.dumps(items, ensure_ascii=False))

        cmd = [
            self.batch_bin,
            '--model', self.model_path,
            '--zac', self.zac_path,
            '--manifest', str(manifest_path),
            '--out-dir', str(chunks_dir),
            '--batch', str(self.batch_size),
            '--zac-threads', str(self.zac_threads),
            '--max-frames', str(self.max_frames),
            '--order', order or self.order,
            '--stop-file', str(stop_file),
        ]
        if voice is not None:
            flag, vpath = self.voice_file(voice)
            cmd.extend([flag, vpath, '--language', voice['language']])
        if self.no_prefix_cache:
            cmd.append('--no-prefix-cache')
        if self.use_cpu:
            cmd.append('--cpu')
        else:
            cmd.append('--gpu')

        env = os.environ.copy()
        env.setdefault('ZONOS3_CUDA_SYNC', DEFAULT_CUDA_SYNC)
        env.update(self.extra_env)

        gpu_prof = GpuProfiler(interval_ms=200) if env.get('AUDIOBOOK_PROFILE_GPU') == '1' else None
        if gpu_prof is not None:
            gpu_prof.start()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )

        watcher_done = threading.Event()
        watcher_thread = None
        if should_stop is not None:
            def _watch():
                while not watcher_done.wait(3.0):
                    if proc.poll() is not None:
                        return
                    try:
                        if should_stop():
                            stop_file.write_text('stop\n')
                            return
                    except Exception:
                        pass
            watcher_thread = threading.Thread(target=_watch, daemon=True)
            watcher_thread.start()

        done_stats = {}
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line or not line.startswith('{'):
                    continue
                ev = json.loads(line)
                kind = ev.get('event')
                if kind == 'chunk' and on_chunk is not None:
                    on_chunk(ev)
                elif kind == 'done':
                    done_stats = ev
            rc = proc.wait()
        finally:
            watcher_done.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=1.0)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if stop_file.exists():
                stop_file.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            if gpu_prof is not None:
                done_stats.update(gpu_prof.stop())

        if rc != 0:
            raise RuntimeError(f'zonos3-batch finalizó con error (rc={rc}).')
        return done_stats


def synthesize_book(
    epub_path: Path,
    work_dir: Path,
    voice_id: str | dict,
    *,
    voices: dict[str, dict] | None = None,
    output_path: Path | None = None,
    clients=None,
    batch_engine: Zonos3BatchEngine | None = None,
    selected_chapters=None,
    skip_brackets: bool = False,
    max_passage_chars: int | None = None,
    merge_min_chars: int | None = None,
    on_progress=None,
    on_chunk_saved=None,
    should_stop=None,
    pipelined_encode: bool | None = None,
):
    voice = resolve_voice(voice_id, voices=voices)
    if batch_engine is None and not clients:
        raise ValueError('Se requiere batch_engine o clients.')
    ffmpeg = shutil.which(os.environ.get('AUDIOBOOK_FFMPEG', 'ffmpeg'))
    ffprobe = shutil.which(os.environ.get('AUDIOBOOK_FFPROBE', 'ffprobe'))
    if not ffmpeg or not ffprobe:
        raise RuntimeError('FFmpeg y ffprobe son obligatorios en el worker.')

    work_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = work_dir / 'chunks'
    chunks_dir.mkdir(exist_ok=True)

    if on_progress:
        on_progress({'stage': 'preparing', 'chars': 0, 'total_chars': 0, 'elapsed_s': 0})

    metadata, raw_passages = extract_book(epub_path)
    metadata, raw_passages = filter_passages(
        metadata,
        raw_passages,
        selected_chapters=selected_chapters,
        skip_brackets=skip_brackets,
    )
    passages = rechunk_passages(
        raw_passages,
        max_chars=max_passage_chars,
        merge_min_chars=merge_min_chars,
        language=voice['language'],
    )
    total_chars = sum(len(p['text']) for p in passages)

    cover_path = None
    cover = extract_cover(epub_path)
    if cover:
        cover_bytes, cover_ext = cover
        cover_path = work_dir / f'source_cover{cover_ext}'
        cover_path.write_bytes(cover_bytes)

    identity = {
        'version': 5,
        'plan_version': PLAN_VERSION,
        'epub_sha256': hashlib.sha256(epub_path.read_bytes()).hexdigest(),
        'voice': voice,
        'model': MODEL_ID,
        'passages': passages,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ckpt_path = work_dir / 'checkpoint.json'
    if ckpt_path.exists():
        state = json.loads(ckpt_path.read_text())
        if state.get('fingerprint') != fingerprint:
            state = {'fingerprint': fingerprint, 'completed': {}, 'voice': voice, 'model': MODEL_ID}
    else:
        state = {'fingerprint': fingerprint, 'completed': {}, 'voice': voice, 'model': MODEL_ID}
    atomic_write(ckpt_path, (json.dumps(state) + '\n').encode())

    frame_counts = [
        cached_audio(chunks_dir / f'{i:06d}.wav', state['completed'].get(str(i)))
        for i in range(len(passages))
    ]
    resumed = sum(n is not None for n in frame_counts)
    completed_chars = sum(len(p['text']) for p, n in zip(passages, frame_counts) if n is not None)

    if on_progress:
        on_progress({
            'stage': 'speech',
            'title': metadata['title'],
            'chars': completed_chars,
            'total_chars': total_chars,
            'chunks': resumed,
            'total_chunks': len(passages),
            'resumed_chunks': resumed,
            'elapsed_s': 0,
        })

    pending = [i for i, n in enumerate(frame_counts) if n is None]
    began = time.monotonic()
    throttled0 = cgroup_cpu_throttled_s()
    throttled_synth = None
    engine_stats: dict = {}
    if pipelined_encode is None:
        pipelined_encode = os.environ.get('AUDIOBOOK_PIPELINED_ENCODE', '1').strip().lower() not in ('0', 'false', 'no')
    chapter_titles = [c.get('title', '') for c in (metadata.get('chapters') or [])]
    encoder = M4BSegmentEncoder(
        work_dir,
        passages,
        ffmpeg,
        ffprobe,
        title=metadata['title'],
        author=metadata.get('author', ''),
        chapter_titles=chapter_titles,
        cover_path=cover_path,
    )
    # Overlap mastering + AAC encoding with GPU synthesis: finished segments are encoded on CPU the
    # GPU feeder leaves idle instead of after synthesis, while the L4 sits idle but billed.
    overlap = bool(pipelined_encode and batch_engine is not None and pending)

    try:
        if overlap:
            encoder.start(ready=[i for i, n in enumerate(frame_counts) if n is not None])
        if pending and batch_engine is not None:
            done_chunks = resumed
            done_chars = completed_chars
            last_report = 0.0
            last_ckpt_write = 0.0

            def on_chunk_event(ev: dict):
                nonlocal done_chunks, done_chars, last_report, last_ckpt_write
                idx = int(ev['index'])
                frames = int(ev['frames'])
                sha = str(ev['sha256'])
                if frame_counts[idx] is None:
                    done_chunks += 1
                    done_chars += len(passages[idx]['text'])
                frame_counts[idx] = frames
                state['completed'][str(idx)] = {'sha256': sha, 'frames': frames}
                if overlap:
                    encoder.chunk_ready(idx)
                now = time.monotonic()
                if now - last_ckpt_write >= 2.0 or done_chunks == len(passages):
                    last_ckpt_write = now
                    atomic_write(ckpt_path, (json.dumps(state) + '\n').encode())
                if on_chunk_saved:
                    on_chunk_saved(idx, chunks_dir / f'{idx:06d}.wav')
                if on_progress and (now - last_report >= 1.5 or done_chunks == len(passages)):
                    last_report = now
                    on_progress({
                        'stage': 'speech',
                        'title': metadata['title'],
                        'chars': done_chars,
                        'total_chars': total_chars,
                        'chunks': done_chunks,
                        'total_chunks': len(passages),
                        'resumed_chunks': resumed,
                        'elapsed_s': now - began,
                    })

            if overlap:
                synth_order = plan_synthesis_order(
                    passages,
                    pending,
                    encoder.segments,
                    batch_size=int(getattr(batch_engine, 'batch_size', 64)),
                    probes=encoder.probes,
                )
                engine_order = 'fifo'
            else:
                synth_order = pending
                engine_order = None
            manifest_items = [
                {
                    'index': idx,
                    'chapter': int(passages[idx]['chapter']),
                    'text': passages[idx]['text'],
                    'seed': deterministic_seed(fingerprint, idx),
                }
                for idx in synth_order
            ]
            engine_stats = batch_engine.synthesize_batch(
                manifest_items,
                chunks_dir,
                voice=voice,
                on_chunk=on_chunk_event,
                should_stop=should_stop,
                order=engine_order,
            )
            atomic_write(ckpt_path, (json.dumps(state) + '\n').encode())
            if engine_stats.get('stopped'):
                encoder.abort()
                return {'stopped': True, 'title': metadata['title'], 'engine': engine_stats}

        elif pending:
            lock = threading.Lock()
            stop_flag = threading.Event()
            last_report = [0.0]

            def worker_task(worker_idx: int, indices: list[int]):
                client = clients[worker_idx]
                for index in indices:
                    if stop_flag.is_set() or (should_stop and should_stop()):
                        stop_flag.set()
                        return
                    passage = passages[index]
                    seed = deterministic_seed(fingerprint, index)
                    data = client.synthesize(passage['text'], voice, seed)
                    frames = wav_frames(data)
                    chunk_file = chunks_dir / f'{index:06d}.wav'
                    atomic_write(chunk_file, data)
                    sha = hashlib.sha256(data).hexdigest()
                    if on_chunk_saved:
                        on_chunk_saved(index, chunk_file)
                    with lock:
                        state['completed'][str(index)] = {'sha256': sha, 'frames': frames}
                        frame_counts[index] = frames
                        atomic_write(ckpt_path, (json.dumps(state) + '\n').encode())
                        done_chunks = sum(n is not None for n in frame_counts)
                        done_chars = sum(len(p['text']) for p, n in zip(passages, frame_counts) if n is not None)
                        now = time.monotonic()
                        if on_progress and (now - last_report[0] >= 1.5 or done_chunks == len(passages)):
                            last_report[0] = now
                            on_progress({
                                'stage': 'speech',
                                'title': metadata['title'],
                                'chars': done_chars,
                                'total_chars': total_chars,
                                'chunks': done_chunks,
                                'total_chunks': len(passages),
                                'resumed_chunks': resumed,
                                'elapsed_s': now - began,
                            })

            n_workers = min(len(clients), len(pending))
            buckets = [pending[i::n_workers] for i in range(n_workers)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(worker_task, i, b) for i, b in enumerate(buckets)]
                for fut in futures:
                    fut.result()

            if stop_flag.is_set():
                encoder.abort()
                return {'stopped': True, 'title': metadata['title']}

        if any(n is None for n in frame_counts):
            raise RuntimeError('Quedan fragmentos del libro por generar.')

        if on_progress:
            on_progress({
                'stage': 'encoding',
                'title': metadata['title'],
                'chars': total_chars,
                'total_chars': total_chars,
                'chunks': len(passages),
                'total_chunks': len(passages),
                'elapsed_s': time.monotonic() - began,
            })

        t_enc0 = time.monotonic()
        throttled_synth = cgroup_cpu_throttled_s()
        chapter_marks: list[dict] = []
        if not overlap:
            encoder.synthesis_done()
            encoder.start(range(len(passages)))
        duration = encoder.finish(out_chapters=chapter_marks)
    except BaseException:
        encoder.abort()
        raise

    encode_s = time.monotonic() - t_enc0
    throttled_end = cgroup_cpu_throttled_s()
    cpu_stats = {'cpus': available_cpus(), 'cpu_quota': cgroup_cpu_quota()}
    if throttled0 is not None and throttled_synth is not None and throttled_end is not None:
        cpu_stats['throttled_synth_s'] = round(throttled_synth - throttled0, 3)
        cpu_stats['throttled_encode_s'] = round(throttled_end - throttled_synth, 3)
    m4b_path = work_dir / 'audiobook.m4b'
    if output_path is not None:
        dest = Path(output_path)
        if dest.resolve() != m4b_path.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(m4b_path, dest)
        m4b_path = dest
    out_bytes = m4b_path.stat().st_size
    elapsed = time.monotonic() - began
    res = {
        'stopped': False,
        'output_path': str(m4b_path),
        'title': metadata['title'],
        'author': metadata.get('author', ''),
        'chapters': chapter_marks,
        'audio_seconds': duration,
        'output_bytes': out_bytes,
        'elapsed_s': elapsed,
        'encode_s': round(encode_s, 3),
        'encode': dict(encoder.stats, pipelined=overlap),
        'cpu': cpu_stats,
        'total_chars': total_chars,
        'total_chunks': len(passages),
        'resumed_chunks': resumed,
    }
    if engine_stats:
        res['engine'] = engine_stats
    return res


class GpuProfiler:
    """Opt-in background nvidia-smi sampler (AUDIOBOOK_PROFILE_GPU=1) for real L4 SM/Mem/Power telemetry."""

    def __init__(self, interval_ms: int = 250):
        self.interval_ms = interval_ms
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float, float, float, float, float]] = []

    def start(self):
        nvsmi = shutil.which('nvidia-smi')
        if not nvsmi:
            return
        cmd = [
            nvsmi,
            '--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem',
            '--format=csv,noheader,nounits',
            '-lms', str(self.interval_ms),
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

        def _reader():
            assert self._proc and self._proc.stdout
            for line in self._proc.stdout:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 6:
                    continue
                try:
                    self._samples.append(tuple(float(x) for x in parts[:6]))
                except ValueError:
                    pass

        self._thread = threading.Thread(target=_reader, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if not self._samples:
            return {}
        n = len(self._samples)
        sm = [s[0] for s in self._samples]
        mem = [s[1] for s in self._samples]
        vram = [s[2] for s in self._samples]
        pwr = [s[3] for s in self._samples]
        sclk = [s[4] for s in self._samples]
        return {
            'gpu_samples': n,
            'gpu_sm_avg': round(sum(sm) / n, 1),
            'gpu_sm_max': round(max(sm), 1),
            'gpu_mem_avg': round(sum(mem) / n, 1),
            'gpu_mem_max': round(max(mem), 1),
            'gpu_vram_max_mib': round(max(vram), 0),
            'gpu_pwr_avg_w': round(sum(pwr) / n, 1),
            'gpu_pwr_max_w': round(max(pwr), 1),
            'gpu_sm_clk_avg_mhz': round(sum(sclk) / n, 0),
        }

