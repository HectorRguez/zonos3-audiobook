#!/usr/bin/env python3
"""Command-line interface for zonos3-audiobook (EPUB -> 44.1 kHz chaptered M4B)."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import tempfile
from pathlib import Path

from .engine import DEFAULT_VOICES, Zonos3BatchEngine, resolve_voice, synthesize_book


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f'{hours}h {minutes:02d}m {secs:02d}s'
    if minutes:
        return f'{minutes}m {secs:02d}s'
    return f'{secs}s'


def _parse_chapters(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out: list[int] = []
    for part in raw.split(','):
        token = part.strip()
        if not token:
            continue
        if '-' in token:
            start_s, end_s = token.split('-', 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if end < start:
                raise ValueError(f'Invalid chapter range: {token}')
            out.extend(range(start, end + 1))
        else:
            out.append(int(token))
    return sorted(set(out)) or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='zonos3-audiobook',
        description='Convert an EPUB into a mastered 44.1 kHz chaptered M4B audiobook with Zyphra/ZONOS3-Mini.',
    )
    parser.add_argument('epub', nargs='?', help='Path to the input .epub file.')
    parser.add_argument('-o', '--output', help='Output .m4b path (default: <epub_stem>.m4b alongside the EPUB).')
    parser.add_argument(
        '--voice',
        default='rupert',
        help='Built-in voice ID or alias (default: rupert). Run --list-voices to inspect available voices.',
    )
    parser.add_argument(
        '--voice-codes',
        help='Path to a custom ZONOS3-Mini .codes.npy speaker reference file (overrides --voice).',
    )
    parser.add_argument(
        '--voice-embedding',
        help='Path to a custom ZONOS3-Mini .embedding.npy speaker embedding file (overrides --voice).',
    )
    parser.add_argument(
        '--language',
        help='Language code for custom voices (e.g. es, en_us, en_gb). Required with --voice-codes or --voice-embedding.',
    )
    parser.add_argument(
        '--chapters',
        help='0-based chapter indices/ranges to synthesize (e.g. "0,1,2" or "0-4"). Defaults to all chapters.',
    )
    parser.add_argument('--skip-brackets', action='store_true', help='Strip parenthetical/bracketed notes from prose.')
    parser.add_argument('--work-dir', help='Directory for resumable intermediate chunks/checkpoints.')
    parser.add_argument('--batch', type=int, default=None, help='Continuous CUDA batch size (default: 128).')
    parser.add_argument('--zac-threads', type=int, default=None, help='Persistent ZAC CUDA decoder lanes (default: 4).')
    parser.add_argument('--max-frames', type=int, default=None, help='Max acoustic frames per passage (default: 1000).')
    parser.add_argument(
        '--speaker-mode',
        choices=['reference', 'embedding'],
        default=None,
        help='Built-in voice conditioning mode: reference (.codes.npy) or embedding (.embedding.npy).',
    )
    parser.add_argument('--model', default=None, help='Path to backbone GGUF (default: auto-detect backbone-f16.gguf).')
    parser.add_argument('--zac', default=None, help='Path to ZAC decoder GGUF (default: auto-detect zac.gguf / zac-keep2.gguf).')
    parser.add_argument('--voices-dir', default=None, help='Directory containing voice .npy files.')
    parser.add_argument('--batch-bin', default=None, help='Path to the zonos3-batch binary.')
    parser.add_argument('--cpu', action='store_true', help='Run zonos3-batch on CPU instead of CUDA GPU.')
    parser.add_argument(
        '--no-pipelined-encode',
        action='store_true',
        help='Disable overlapped AAC encoding during synthesis.',
    )
    parser.add_argument('--list-voices', action='store_true', help='List built-in voices and exit.')
    parser.add_argument('--json', action='store_true', help='Print final synthesis summary as JSON.')
    parser.add_argument('-q', '--quiet', action='store_true', help='Suppress progress output.')
    return parser


def main(argv: list[str] | None = None) -> int:
    def _term(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _term)
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_voices:
        for item in DEFAULT_VOICES.values():
            alias = item.get('alias', '')
            alias_str = f' (alias: {alias})' if alias else ''
            print(f"{item['id']}{alias_str}  [{item['language']}]  {item['label']}")
        return 0

    if not args.epub:
        parser.error('an input EPUB file is required (or pass --list-voices).')

    epub_path = Path(args.epub).expanduser().resolve()
    if not epub_path.is_file():
        parser.error(f'EPUB not found: {epub_path}')

    output_path = Path(args.output).expanduser().resolve() if args.output else epub_path.with_suffix('.m4b')

    if args.voice_codes or args.voice_embedding:
        if not args.language:
            parser.error('--language is required when using --voice-codes or --voice-embedding.')
        voice: str | dict = {
            'id': 'custom',
            'language': args.language,
        }
        if args.voice_codes:
            voice['voice_codes'] = str(Path(args.voice_codes).expanduser().resolve())
        if args.voice_embedding:
            voice['voice_embedding'] = str(Path(args.voice_embedding).expanduser().resolve())
    else:
        voice = resolve_voice(args.voice)

    selected_chapters = _parse_chapters(args.chapters)
    engine = Zonos3BatchEngine(
        batch_bin=args.batch_bin,
        model_path=args.model,
        zac_path=args.zac,
        voices_dir=args.voices_dir,
        batch_size=args.batch,
        zac_threads=args.zac_threads,
        max_frames=args.max_frames,
        speaker_mode=args.speaker_mode,
        use_cpu=True if args.cpu else None,
    )

    def on_progress(prog: dict):
        if args.quiet or args.json:
            return
        stage = prog.get('stage')
        if stage == 'speech':
            chunks = prog.get('chunks', 0)
            total = prog.get('total_chunks', 0)
            elapsed = prog.get('elapsed_s', 0.0)
            print(f'[{stage}] {chunks}/{total} chunks ({elapsed:.1f}s)', file=sys.stderr, flush=True)
        elif stage in ('preparing', 'encoding'):
            print(f'[{stage}] ...', file=sys.stderr, flush=True)

    def _run(work_dir: Path) -> dict:
        return synthesize_book(
            epub_path,
            work_dir,
            voice,
            output_path=output_path,
            batch_engine=engine,
            selected_chapters=selected_chapters,
            skip_brackets=args.skip_brackets,
            on_progress=on_progress,
            pipelined_encode=False if args.no_pipelined_encode else None,
        )

    if args.work_dir:
        res = _run(Path(args.work_dir).expanduser().resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='zonos3-audiobook-') as tmp:
            res = _run(Path(tmp) / 'work')

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    elif not args.quiet:
        rt = res['audio_seconds'] / max(0.01, res['elapsed_s'])
        print(
            f"Done: {_format_duration(res['audio_seconds'])} audio in {res['elapsed_s']:.1f}s "
            f"({rt:.1f}x RT, {res['output_bytes'] / (1024 * 1024):.1f} MB) -> {output_path}",
            flush=True,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
