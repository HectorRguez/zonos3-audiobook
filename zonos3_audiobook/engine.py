"""EPUB -> ZONOS3-Mini CUDA (zonos3-batch) -> mastered chaptered 44.1 kHz M4B.

Synthesizes passages in continuous CUDA batches via `zonos3-batch` (GPU speaker-prefix caching,
persistent ZAC codec streams), checkpoints every chunk for resume, and overlaps the segment-parallel
AAC encoding (`m4b.M4BSegmentEncoder`) with GPU synthesis before muxing a chaptered M4B with cover art.
Calibrated voices are mastered inside zonos3-batch; others get an EBU R128 loudness probe and FFmpeg mastering.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .audio import PREMASTER_CEILING_DBTP, wav_frames
from .epub import PLAN_VERSION, extract_book, extract_cover, filter_passages
from .m4b import (
    M4BSegmentEncoder,
    available_cpus,
    cgroup_cpu_quota,
    cgroup_cpu_throttled_s,
    plan_synthesis_order,
)
from .text import MAX_PASSAGE_CHARS, rechunk_passages

ROOT = Path(__file__).resolve().parent
_VOICE_LIST = json.loads((ROOT / 'voices.json').read_text(encoding='utf-8'))
DEFAULT_VOICES = {item['id']: item for item in _VOICE_LIST}
VOICES = DEFAULT_VOICES
_VOICE_ALIASES = {item['alias'].lower(): item['id'] for item in _VOICE_LIST if item.get('alias')}

MODEL_ID = 'Zyphra/ZONOS3-Mini@backbone-f16+zac'
DEFAULT_BATCH_SIZE = 256
DEFAULT_ZAC_THREADS = 2
DEFAULT_MAX_FRAMES = 1000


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
    raise ValueError(f'Unknown voice: {voice}')


def resolve_voice_gain_db(voice: dict, *, zac_path: str = '') -> float | None:
    """Calibrated mastering gain (dB) for a known voice, or None for an uncalibrated one (loudness probe)."""
    zac_name = Path(zac_path).name.lower() if zac_path else ''
    if zac_name and 'keep2' not in zac_name and voice.get('gain_db_full_mr') is not None:
        return float(voice['gain_db_full_mr'])
    if voice.get('gain_db') is not None:
        return float(voice['gain_db'])
    return None


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(data)
    tmp.replace(path)


def cached_audio(path: Path, record):
    """Frame count of a checkpointed chunk WAV if it still matches its checkpoint record, else None."""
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


def _default_gguf(candidates: tuple[str, ...]) -> str:
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


class Zonos3BatchEngine:
    """Runs the `zonos3-batch` C++ continuous-batching CUDA binary over a JSON manifest."""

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
    ):
        self.batch_bin = batch_bin or os.environ.get('ZONOS3_BATCH_BIN') or '/usr/local/bin/zonos3-batch'
        self.model_path = model_path or os.environ.get('ZONOS3_MODEL_PATH') or '/models/gguf/backbone-f16.gguf'
        self.zac_path = zac_path or os.environ.get('ZONOS3_ZAC_PATH') or _default_gguf((
            '/models/gguf/zac.gguf',
            '/models/gguf/zac-keep2.gguf',
        ))
        self.voices_dir = Path(voices_dir or os.environ.get('ZONOS3_VOICES_DIR') or '/models/gguf/voices')
        self.batch_size = max(1, batch_size if batch_size is not None else DEFAULT_BATCH_SIZE)
        self.zac_threads = max(1, zac_threads if zac_threads is not None else DEFAULT_ZAC_THREADS)
        self.max_frames = max(64, max_frames if max_frames is not None else DEFAULT_MAX_FRAMES)

    @property
    def model_id(self) -> str:
        return f'Zyphra/ZONOS3-Mini@{Path(self.model_path).stem}+{Path(self.zac_path).stem}'

    def voice_codes_path(self, voice: dict) -> str:
        """Speaker reference codes: the voice's own `voice_codes` file or `<voices_dir>/<voice_stem>.codes.npy`."""
        if voice.get('voice_codes'):
            return str(voice['voice_codes'])
        stem = voice.get('voice_stem')
        if not stem:
            raise ValueError(f'Voice is missing voice_stem: {voice.get("id")}')
        return str(self.voices_dir / f'{stem}.codes.npy')

    def synthesize_batch(
        self,
        items: list[dict],
        chunks_dir: Path,
        *,
        voice: dict | None = None,
        on_chunk=None,
        should_stop=None,
        master_gain_db: float | None = None,
    ) -> dict:
        """Run zonos3-batch over `items`, admitted in manifest order.

        With `master_gain_db`, zonos3-batch masters every chunk before writing it (60 Hz highpass, this gain,
        true-peak limiter at PREMASTER_CEILING_DBTP), so the encoder can take the chunks as-is.
        """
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
            '--stop-file', str(stop_file),
        ]
        if voice is not None:
            cmd.extend(['--voice-codes', self.voice_codes_path(voice), '--language', voice['language']])
        if master_gain_db is not None:
            cmd.extend([
                '--master-gain-db', f'{master_gain_db:.3f}',
                '--master-ceiling-dbtp', f'{PREMASTER_CEILING_DBTP:.2f}',
            ])

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)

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

        if rc != 0:
            raise RuntimeError(f'zonos3-batch exited with error (rc={rc}).')
        return done_stats


def synthesize_book(
    epub_path: Path,
    work_dir: Path,
    voice_id: str | dict,
    *,
    voices: dict[str, dict] | None = None,
    output_path: Path | None = None,
    batch_engine: Zonos3BatchEngine | None = None,
    selected_chapters=None,
    skip_brackets: bool = False,
    max_passage_chars: int | None = None,
    on_progress=None,
    on_chunk_saved=None,
    should_stop=None,
):
    voice = resolve_voice(voice_id, voices=voices)
    if batch_engine is None:
        batch_engine = Zonos3BatchEngine()
    ffmpeg = shutil.which(os.environ.get('AUDIOBOOK_FFMPEG', 'ffmpeg'))
    ffprobe = shutil.which(os.environ.get('AUDIOBOOK_FFPROBE', 'ffprobe'))
    if not ffmpeg or not ffprobe:
        raise RuntimeError('ffmpeg and ffprobe are required on PATH.')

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
        max_chars=MAX_PASSAGE_CHARS if max_passage_chars is None else max_passage_chars,
        language=voice['language'],
    )
    total_chars = sum(len(p['text']) for p in passages)

    cover_path = None
    cover = extract_cover(epub_path)
    if cover:
        cover_bytes, cover_ext = cover
        cover_path = work_dir / f'source_cover{cover_ext}'
        cover_path.write_bytes(cover_bytes)

    model_id = str(getattr(batch_engine, 'model_id', MODEL_ID))
    # A calibrated voice is mastered inside zonos3-batch with its known gain; an uncalibrated one is
    # measured with the loudness probe and mastered by FFmpeg at encode time.
    premaster_gain_db = resolve_voice_gain_db(voice, zac_path=str(getattr(batch_engine, 'zac_path', '')))
    identity = {
        'version': 5,
        'plan_version': PLAN_VERSION,
        'epub_sha256': hashlib.sha256(epub_path.read_bytes()).hexdigest(),
        'voice': voice,
        'model': model_id,
        'passages': passages,
    }
    if premaster_gain_db is not None:
        # Premastered chunks differ from raw ones: never resume one kind of checkpoint as the other.
        identity['premaster'] = {'gain_db': round(premaster_gain_db, 3), 'ceiling_dbtp': PREMASTER_CEILING_DBTP}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ckpt_path = work_dir / 'checkpoint.json'
    if ckpt_path.exists():
        state = json.loads(ckpt_path.read_text())
        if state.get('fingerprint') != fingerprint:
            state = {'fingerprint': fingerprint, 'completed': {}, 'voice': voice, 'model': model_id}
    else:
        state = {'fingerprint': fingerprint, 'completed': {}, 'voice': voice, 'model': model_id}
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
        premastered_gain_db=premaster_gain_db,
    )
    # Overlap mastering + AAC encoding with GPU synthesis: finished segments are encoded on CPU the
    # GPU feeder leaves idle instead of after synthesis, while the GPU sits idle.
    pipelined = bool(pending)

    try:
        if pending:
            encoder.start(ready=[i for i, n in enumerate(frame_counts) if n is not None])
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

            synth_order = plan_synthesis_order(
                passages,
                pending,
                encoder.segments,
                batch_size=int(getattr(batch_engine, 'batch_size', DEFAULT_BATCH_SIZE)),
                probes=encoder.probes,
            )
            manifest_items = [
                {'index': idx, 'text': passages[idx]['text'], 'seed': deterministic_seed(fingerprint, idx)}
                for idx in synth_order
            ]
            engine_stats = batch_engine.synthesize_batch(
                manifest_items,
                chunks_dir,
                voice=voice,
                on_chunk=on_chunk_event,
                should_stop=should_stop,
                master_gain_db=premaster_gain_db,
            )
            atomic_write(ckpt_path, (json.dumps(state) + '\n').encode())
            if engine_stats.get('stopped'):
                encoder.abort()
                return {'stopped': True, 'title': metadata['title'], 'engine': engine_stats}

        if any(n is None for n in frame_counts):
            raise RuntimeError('Some book chunks were not generated.')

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
        if not pending:
            # Fully resumed book: nothing to synthesize, so encode every chunk now with every vCPU.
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
        'encode': dict(encoder.stats, pipelined=pipelined),
        'cpu': cpu_stats,
        'total_chars': total_chars,
        'total_chunks': len(passages),
        'resumed_chunks': resumed,
    }
    if engine_stats:
        res['engine'] = engine_stats
    return res
