"""Segment planning and the frame-exact, segment-parallel AAC encoder that muxes the chaptered M4B."""
import concurrent.futures
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .audio import (
    SAMPLE_RATE,
    analyze_chunk_edges,
    apply_cosine_fades,
    build_mastering_filter,
    compute_mastering_gain_db,
    lower_priority,
    measure_pcm_loudness,
    read_wav_pcm,
)

# Loudness probe size for uncalibrated voices (calibrated catalog voices are premastered by zonos3-batch).
LOUDNESS_SAMPLE_CHUNKS = 16
# M4B encoding is cut into contiguous segments that are mastered + AAC-encoded in parallel, while the GPU
# is still synthesizing later parts of the book (see M4BSegmentEncoder / plan_synthesis_order).
AAC_FRAME_SAMPLES = 1024
# Encoder priming delay in samples, per AAC encoder (AUDIOBOOK_AAC_ENCODER): FFmpeg's native `aac`
# primes one frame; the `fdkaac` CLI (libfdk-aac, AAC-LC at 44.1 kHz) primes two.
AAC_ENCODER_DELAY = {'aac': 1024, 'fdkaac': 2048}
FFMPEG_AAC_CODER = 'fast'
DEFAULT_AAC_BITRATE = '96k'
ENCODE_SEGMENT_CHARS = 3000
MAX_ENCODE_SEGMENTS = 96
SEGMENT_CUT_MIN_PAUSE_MS = 500
PIPELINE_TAIL_FRACTION = 0.1
ENCODER_NICENESS = 10
# zonos3-batch needs ~2 vCPUs (CUDA launches, sampling, ZAC lanes); going over the cgroup CPU quota
# stalls it and idles the GPU, so encoders running during synthesis only get what is left.
SYNTH_RESERVED_VCPUS = 2.5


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


def loudness_probe_indices(n_chunks: int) -> list[int]:
    """Evenly spaced chunks whose integrated loudness sets the book-wide mastering gain."""
    if n_chunks <= LOUDNESS_SAMPLE_CHUNKS:
        return list(range(n_chunks))
    step = (n_chunks - 1) / (LOUDNESS_SAMPLE_CHUNKS - 1)
    return sorted({round(i * step) for i in range(LOUDNESS_SAMPLE_CHUNKS)})


def plan_encode_segments(passages, target_chars: int = ENCODE_SEGMENT_CHARS) -> list[list[int]]:
    """Cut the book into contiguous AAC encode segments that end on a sentence (or longer) pause."""
    n = len(passages)
    if n == 0:
        return []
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
    tail_fraction: float = PIPELINE_TAIL_FRACTION,
) -> list[int]:
    """Order pending chunks so encode segments complete early without hurting GPU batching.

    1. Loudness probes first (longest-first), so the mastering gain is known within seconds.
    2. Segments in book order, longest-first inside each, so finished segments can be AAC-encoded
       on otherwise idle CPU while the GPU keeps synthesizing.
    3. A merged tail group (>= tail_fraction of the remaining text and >= one batch of the longest
       passages), sorted longest-first, so the final batch drains on short passages exactly like
       global longest-first ordering.
    """
    pending_set = set(pending)
    if probes is None:
        probes = loudness_probe_indices(len(passages))
    probe_ids = [i for i in probes if i in pending_set]
    skip = set(probe_ids)

    def key(i: int):
        return (-len(passages[i]['text']), i)

    def rest(seg):
        return [i for i in seg if i in pending_set and i not in skip]

    rest_ids = [i for i in pending_set if i not in skip]
    rest_chars = sum(len(passages[i]['text']) for i in rest_ids)
    avg_chars = rest_chars / max(1, len(rest_ids))
    tail_target = max(tail_fraction * rest_chars, max(1, batch_size) * avg_chars)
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


def aligned_segment_frames(planned_frames: int, last_pause_frames: int, delay: int = AAC_FRAME_SAMPLES) -> int:
    """Whole-AAC-frame timeline budget for a segment, close to its planned length.

    The segment is encoded as (budget - delay) samples; the encoder's `delay`-sample priming then fills
    the budget exactly. The trimmed samples always come out of the segment's trailing pause.
    """
    f = AAC_FRAME_SAMPLES
    minimum = -(-(planned_frames - last_pause_frames + delay) // f)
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
            raise ValueError('Desynchronized AAC (ADTS) stream.')
        frame_len = ((data[pos + 3] & 0x03) << 11) | (data[pos + 4] << 3) | (data[pos + 5] >> 5)
        if frame_len < 7 or pos + frame_len > size:
            raise ValueError('Truncated AAC (ADTS) stream.')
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
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    quota = cgroup_cpu_quota()
    if quota:
        n = min(n, max(1, int(quota + 0.5)))
    return max(1, n)


def aac_encoder_settings() -> dict:
    """AAC encoder selection from the environment.

    AUDIOBOOK_AAC_ENCODER: `aac` (FFmpeg's native encoder, default) or `fdkaac` (the external `fdkaac` CLI,
    libfdk-aac; not bundled here because its license is not Apache-2.0 compatible: install it yourself).
    AUDIOBOOK_FDKAAC: path to the `fdkaac` CLI. AUDIOBOOK_AAC_BITRATE: CBR bitrate (default 96k).
    """
    kind = os.environ.get('AUDIOBOOK_AAC_ENCODER', 'aac').strip().lower() or 'aac'
    if kind not in AAC_ENCODER_DELAY:
        raise ValueError(f'Unknown AUDIOBOOK_AAC_ENCODER={kind!r} (expected one of {sorted(AAC_ENCODER_DELAY)}).')
    return {
        'encoder': kind,
        'bitrate': os.environ.get('AUDIOBOOK_AAC_BITRATE', DEFAULT_AAC_BITRATE).strip() or DEFAULT_AAC_BITRATE,
        'delay': AAC_ENCODER_DELAY[kind],
        'fdkaac': os.environ.get('AUDIOBOOK_FDKAAC', 'fdkaac'),
    }


def _bitrate_bps(bitrate: str) -> int:
    b = bitrate.strip().lower()
    return int(float(b[:-1]) * 1000) if b.endswith('k') else int(b)


class M4BSegmentEncoder:
    """Frame-exact, segment-parallel EBU R128 mastering + AAC encoder that can run during synthesis.

    The book is cut into contiguous segments (`plan_encode_segments`). A segment is encoded as soon as
    every chunk in it exists and its mastering is settled. While synthesis runs, encoders are limited and
    run at low CPU priority so they only use cycles the GPU feeder leaves idle; afterwards they use every vCPU.

    Mastering takes one of two paths:
    - `premastered_gain_db` given: zonos3-batch already mastered every chunk with this gain (highpass, gain,
      true-peak limiter), so segments are encoded as-is.
    - otherwise: the book-wide gain is measured on the loudness probe chunks (which the synthesis order puts
      first) and FFmpeg masters each segment before encoding.

    Every segment's timeline budget is a whole number of 1024-sample AAC frames and is encoded without
    its last `delay` samples (one frame for FFmpeg's aac, two for fdkaac), so the encoder's priming
    fills it exactly. Byte-concatenated ADTS segments therefore decode to the planned timeline sample for
    sample: no drift at segment joins, container duration equals decoded duration, and chapter marks land
    on their first passage.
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
        premastered_gain_db: float | None = None,
    ):
        if not passages:
            raise ValueError('No passages to encode.')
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
            raise ValueError('Encoding segments must cover the book in order.')
        self.chunk_paths = [self.output / 'chunks' / f'{i:06d}.wav' for i in range(n)]
        self.seg_dir = self.output / 'segments'
        self.aac = aac_encoder_settings()
        self.bitrate = self.aac['bitrate']
        self.delay = self.aac['delay']
        self.premastered = premastered_gain_db is not None
        cpus = available_cpus()
        self.workers = max(1, int(workers or cpus))
        if workers_during_synthesis is None:
            workers_during_synthesis = max(1, int(cpus - SYNTH_RESERVED_VCPUS))
        self._limit = max(1, min(self.workers, workers_during_synthesis))
        self.pause_frames = [round(SAMPLE_RATE * p['pause_ms'] / 1000) for p in passages]
        if self.premastered:
            self.probes: list[int] = []
            self._probe_set: set[int] = set()
            self._probes_missing = 0
            # '' = encode the chunks as-is; None = waiting for the loudness probe to set the FFmpeg filter.
            self.mastering_af: str | None = ''
        else:
            self.probes = loudness_probe_indices(n)
            self._probe_set = set(self.probes)
            self._probes_missing = len(self._probe_set)
            self.mastering_af = None
        self._seg_of = [0] * n
        for k, seg in enumerate(self.segments):
            for i in seg:
                self._seg_of[i] = k
        self.spans: list[tuple[int, int] | None] = [None] * n
        self._seg_missing = [len(seg) for seg in self.segments]
        self._seg_frames = [0] * len(self.segments)
        self._waiting_gain: list[int] = []
        self._cond = threading.Condition()
        self._queue: queue.Queue = queue.Queue()
        self._probe_queue: queue.Queue = queue.Queue()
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
            'aac_encoder': self.aac['encoder'],
            'aac_rate': self.bitrate,
            'premastered': self.premastered,
        }
        if self.premastered:
            self.stats.update({
                'gain_db': round(float(premastered_gain_db), 2),
                'gain_source': 'voice_preset',
                'loudness_s': 0.0,
                'gain_ready_s': 0.0,
            })

    # -- lifecycle -------------------------------------------------------------------------------

    def start(self, ready=()):
        """Start the analysis thread and queue chunks that already exist (resumed checkpoints)."""
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self._t_start = time.monotonic()
        self._analyzer = threading.Thread(target=self._analysis_loop, name='chunk-analysis', daemon=True)
        self._analyzer.start()
        if self.mastering_af is None:
            # Uncalibrated voice: stream probe chunks in arrival order as soon as each is analyzed so the
            # mastering gain is ready moments after the last probe finishes.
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
        self._probe_queue.put(None)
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
            raise RuntimeError('Some book chunks have not been analyzed.')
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
            raise RuntimeError('Some M4B segments were not encoded.')

        seg_start = []
        total = 0
        for frames in self._seg_frames:
            seg_start.append(total)
            total += frames
        # Content inside each segment starts after the encoder's priming delay.
        boundaries: list[int] = []
        for k, seg in enumerate(self.segments):
            pos = seg_start[k] + self.delay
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
            label = titles[chapter] if titles and chapter < len(titles) and titles[chapter] else f'Chapter {chapter + 1}'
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
            raise RuntimeError('Failed to create M4B file.')

        info = json.loads(subprocess.check_output([
            self.ffprobe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(partial),
        ]))
        expected = total / SAMPLE_RATE
        if abs(float(info['format']['duration']) - expected) > 1.5:
            raise RuntimeError('Final M4B does not match the expected book duration.')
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
        self._probe_queue.put(None)

    def _analysis_loop(self):
        while True:
            idx = self._queue.get()
            if idx is None or self._aborted:
                self._probe_queue.put(None)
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
                    self._probe_queue.put((idx, span))
                    if self._probes_missing == 0:
                        self._probe_queue.put(None)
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
        seen = 0
        total = len(self._probe_set)
        while seen < total:
            item = self._probe_queue.get()
            if item is None or self._aborted:
                return
            idx, (start_f, end_f) = item
            pcm = read_wav_pcm(self.chunk_paths[idx])
            yield apply_cosine_fades(pcm[start_f * 2:end_f * 2], sample_rate=SAMPLE_RATE)
            seen += 1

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
                'gain_source': 'ebur128_probe',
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
        budget = aligned_segment_frames(planned, self.pause_frames[idxs[-1]], self.delay)
        target = budget - self.delay
        seg_file = self.seg_dir / f'seg_{k:04d}.aac'
        part = self.seg_dir / f'seg_{k:04d}.aac.part'
        procs = self._spawn_encoder(part)
        proc = procs[0]
        with self._cond:
            self._procs.update(procs)
        for pr in procs:
            lower_priority(pr, niceness)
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
            rc = max(abs(pr.wait()) for pr in procs)
        except BaseException:
            for pr in procs:
                pr.kill()
                pr.wait()
            raise
        finally:
            with self._cond:
                self._procs.difference_update(procs)
        if rc != 0:
            raise RuntimeError('Failed to encode M4B segment.')
        if written != target or count_adts_frames(part) * AAC_FRAME_SAMPLES != budget:
            raise RuntimeError(f'M4B segment {k} does not match expected duration.')
        part.replace(seg_file)
        with self._cond:
            self._seg_frames[k] = budget

    def _spawn_encoder(self, part: Path) -> list[subprocess.Popen]:
        """Start the segment encoder reading mono s16le PCM on the first process's stdin."""
        raw = ['-f', 's16le', '-ar', str(SAMPLE_RATE), '-ac', '1', '-i', 'pipe:0']
        ff = [self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y']
        if self.aac['encoder'] == 'aac':
            cmd = ff + raw
            if self.mastering_af:
                cmd += ['-af', self.mastering_af]
            cmd += ['-c:a', 'aac', '-aac_coder', FFMPEG_AAC_CODER, '-b:a', self.bitrate, '-f', 'adts', str(part)]
            return [subprocess.Popen(cmd, stdin=subprocess.PIPE)]
        fdk = [self.aac['fdkaac'], '--silent', '--raw', '--raw-channels', '1', '--raw-rate', str(SAMPLE_RATE),
               '--raw-format', 'S16L', '-p', '2', '-f', '2', '-b', str(_bitrate_bps(self.bitrate)),
               '-o', str(part), '-']
        if not self.mastering_af:
            return [subprocess.Popen(fdk, stdin=subprocess.PIPE)]
        # Uncalibrated voice: FFmpeg masters, fdkaac encodes.
        master = subprocess.Popen(ff + raw + ['-af', self.mastering_af, '-f', 's16le', 'pipe:1'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        enc = subprocess.Popen(fdk, stdin=master.stdout)
        master.stdout.close()
        return [master, enc]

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
