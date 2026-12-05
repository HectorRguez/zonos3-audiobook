"""16-bit mono PCM helpers: WAV I/O, edge trimming, cosine fades, EBU R128 loudness and mastering."""
import array
import io
import math
import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 44100
TARGET_LUFS = -18.0
TRUE_PEAK_LIMIT_DB = -2.5
# Ceiling of zonos3-batch's in-process true-peak limiter (premastered chunks). It sits below
# TRUE_PEAK_LIMIT_DB to leave headroom for the AAC encoder's own overshoot.
PREMASTER_CEILING_DBTP = -3.0
CHUNK_FADE_MS = 18.0


def wav_frames(data: bytes) -> int:
    try:
        with wave.open(io.BytesIO(data), 'rb') as audio:
            frames = audio.getnframes()
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError('Unexpected audio format from ZONOS3.')
            if frames <= 0 or len(audio.readframes(frames)) != frames * 2:
                raise ValueError('Incomplete audio response from ZONOS3.')
            return frames
    except (wave.Error, EOFError) as exc:
        raise ValueError('ZONOS3 did not return a valid WAV file.') from exc


def read_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path), 'rb') as audio:
        return audio.readframes(audio.getnframes())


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


def lower_priority(proc: subprocess.Popen, niceness: int):
    if niceness <= 0:
        return
    try:
        os.setpriority(os.PRIO_PROCESS, proc.pid, niceness)
    except (OSError, AttributeError):
        pass


def measure_pcm_loudness(
    pcm_chunks,
    ffmpeg: str,
    *,
    sample_rate: int = SAMPLE_RATE,
    niceness: int = 0,
) -> tuple[float, float]:
    """Measure post-highpass EBU R128 integrated loudness (LUFS) and sample peak (dBFS).

    Uses `peak=sample` (1.7x faster than 4x-oversampled `peak=true` with identical integrated
    LUFS; the mastering chain's lookahead `alimiter` enforces the -2.5 dBFS peak ceiling).
    """
    cmd = [
        str(ffmpeg), '-hide_banner', '-nostats',
        '-f', 's16le', '-ar', str(sample_rate), '-ac', '1', '-i', 'pipe:0',
        '-af', 'highpass=f=60,ebur128=peak=sample:framelog=quiet',
        '-f', 'null', '-',
    ]
    with tempfile.TemporaryFile() as stderr_file:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file) as proc:
            lower_priority(proc, niceness)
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
        raise RuntimeError('Failed to measure audio loudness with FFmpeg.')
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
