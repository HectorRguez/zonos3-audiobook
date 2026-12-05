"""Sentence splitting and rechunking of extracted EPUB passages into TTS-sized chunks with pauses."""
import re

from .epub import ensure_heading_punctuation, is_structural_heading, prepare_tts_text

MAX_PASSAGE_CHARS = 420
MIN_SENTENCE_CHUNK_CHARS = 45
CLAUSE_PAUSE_MS = 260
SENTENCE_PAUSE_MS = 580
EXPRESSIVE_SENTENCE_PAUSE_MS = 680
PARAGRAPH_PAUSE_MS = 950
HEADING_PAUSE_MS = 1400
PRE_HEADING_PAUSE_MS = 1450
SCENE_BREAK_PAUSE_MS = 1600
CHAPTER_PAUSE_MS = 2100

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


def _sentence_pause_ms(text: str) -> int:
    core = text.rstrip(_CLOSING_DELIMS)
    if core.endswith(('?', '!', '…')):
        return EXPRESSIVE_SENTENCE_PAUSE_MS
    if core.endswith('.'):
        return SENTENCE_PAUSE_MS
    return CLAUSE_PAUSE_MS


def rechunk_passages(
    passages,
    max_chars: int = MAX_PASSAGE_CHARS,
    *,
    language: str = '',
    min_sentence_chars: int = MIN_SENTENCE_CHUNK_CHARS,
):
    """Split extracted passages into TTS chunks of at most `max_chars`, each with the pause that follows it."""
    out = []
    prev_is_heading = False
    for p in passages:
        explicit_heading = bool(p.get('is_heading', False))
        raw_text = p['text']
        if is_scene_break(raw_text):
            if out and out[-1]['chapter'] == p['chapter']:
                out[-1]['pause_ms'] = max(out[-1]['pause_ms'], SCENE_BREAK_PAUSE_MS)
            continue
        is_heading = explicit_heading or is_structural_heading(raw_text)
        if language:
            raw_text = prepare_tts_text(raw_text, language=language, is_heading=is_heading)
        elif explicit_heading:
            raw_text = ensure_heading_punctuation(raw_text, is_heading=True)
        if is_heading and out and out[-1]['chapter'] == p['chapter'] and not prev_is_heading:
            out[-1]['pause_ms'] = max(out[-1]['pause_ms'], PRE_HEADING_PAUSE_MS)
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
            end_pause = max(raw_pause, CHAPTER_PAUSE_MS)
        elif is_heading:
            end_pause = max(raw_pause, HEADING_PAUSE_MS)
        elif raw_pause == 650:
            end_pause = PARAGRAPH_PAUSE_MS
        else:
            end_pause = raw_pause

        for i, text in enumerate(pieces):
            pause_ms = end_pause if i == len(pieces) - 1 else _sentence_pause_ms(text)
            out.append({'text': text, 'chapter': p['chapter'], 'pause_ms': pause_ms})
        if pieces:
            prev_is_heading = is_heading
    return out
