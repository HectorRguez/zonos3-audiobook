"""Read the complete EPUB spine without a speech engine or bundled runtime."""
import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from defusedxml import ElementTree as XML
from defusedxml.common import DefusedXmlException
from xml.etree.ElementTree import ParseError

PLAN_VERSION = 3
MAX_CHARS = 1800
MAX_COVER_BYTES = 5 * 1024 * 1024
COVER_TYPES = {'image/jpeg': '.jpg', 'image/jpg': '.jpg', 'image/png': '.png', 'image/webp': '.webp'}
HEADINGS = {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
BLOCKS = set('address article aside blockquote dd div dl dt fieldset figcaption figure footer h1 h2 h3 h4 h5 h6 header hr li main ol p pre section table tr ul'.split())
VOID = set('area base br col embed hr img input link meta param source track wbr'.split())
OMIT = {'head', 'script', 'style', 'nav', 'template'}
MARKERS = {'noteref', 'backlink', 'pagebreak', 'toc', 'page-list', 'landmarks', 'doc-noteref', 'doc-backlink', 'doc-pagebreak', 'doc-toc', 'doc-pagelist'}

_DIALOGUE_DASH = '\u2014\u2015\u2013'  # em-dash —, horizontal bar ―, en-dash –
_PAUSE_BEFORE_DASH_RE = re.compile(r'[.?!…,:;][»”"\'\)\]]*$')
_TERMINAL_PUNCT_RE = re.compile(r'[.?!:…][»”"\'\)\]]*$')
_NON_HEADING_END_RE = re.compile(r'[,;\u2014\u2015\u2013-][»”"\'\)\]]*$')
_DIALOGUE_START_RE = re.compile(rf'^[{_DIALOGUE_DASH}](?!\s*\d+(?:[.,]\d+)?$)')
_DIALOGUE_LEAD_RE = re.compile(rf'^[{_DIALOGUE_DASH}]\s*')
_DIALOGUE_CLOSE_PUNCT_RE = re.compile(rf'\s*[{_DIALOGUE_DASH}]\s*([.,;:!?…])')
_DIALOGUE_INNER_DASH_RE = re.compile(
    rf'(?:(?<=\S)\s+[{_DIALOGUE_DASH}]\s*(?=\S)|(?<=[^\s{_DIALOGUE_DASH}])[{_DIALOGUE_DASH}]\s+(?=\S))'
)
_RAE_PAIRED_INCISO_RE = re.compile(
    rf'(\S+)\s+[{_DIALOGUE_DASH}]([^\s\d{_DIALOGUE_DASH}](?:[^{_DIALOGUE_DASH}]*?[^\s{_DIALOGUE_DASH}])?)[{_DIALOGUE_DASH}](?=[.,;:!?…]|\s|$)'
)
_COLON_INLINE_DIALOGUE_RE = re.compile(rf'(:)\s+[{_DIALOGUE_DASH}](?=[^\s\d{_DIALOGUE_DASH}])')
_ASYMMETRIC_OPEN_DASH_RE = re.compile(rf'(?<=\S)\s+[{_DIALOGUE_DASH}](?=[^\s\d{_DIALOGUE_DASH}])')
_SPACED_ELLIPSIS_RE = re.compile(r'(?<!\.)\.(?:\s+\.){2,}(?!\.)')
_MULTI_DOT_RE = re.compile(r'\.{4,}')
_SPACE_BEFORE_PUNCT_RE = re.compile(r'(?<=\w)\s+([,.;:!?…])')
_SPACE_AFTER_OPEN_ES_RE = re.compile(r'([¿¡])\s+(?=\S)')

_ROMAN_RE = re.compile(r'^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$')
_ROMAN_VALUES = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
_BARE_ROMAN_EXCLUDED = {'L', 'C', 'D', 'M'}
_ORNAMENT_PAIR_RE = re.compile(r'^([\u2014\u2015\u2013\-·•*~]+)\s*([^\u2014\u2015\u2013]+?)\s*\1$')
_SECTION_SIGN_RE = re.compile(r'^§+\s*(?=[IVXLCDM\d])')

_ES_UNITS = (
    '', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve',
    'diez', 'once', 'doce', 'trece', 'catorce', 'quince', 'dieciséis', 'diecisiete',
    'dieciocho', 'diecinueve', 'veinte', 'veintiuno', 'veintidós', 'veintitrés',
    'veinticuatro', 'veinticinco', 'veintiséis', 'veintisiete', 'veintiocho', 'veintinueve',
)
_ES_TENS = {
    3: 'treinta', 4: 'cuarenta', 5: 'cincuenta',
    6: 'sesenta', 7: 'setenta', 8: 'ochenta', 9: 'noventa',
}
_ES_HUNDREDS = {
    2: 'doscientos', 3: 'trescientos', 4: 'cuatrocientos', 5: 'quinientos',
    6: 'seiscientos', 7: 'setecientos', 8: 'ochocientos', 9: 'novecientos',
}
_ES_ORDINAL_M = {
    1: 'primero', 2: 'segundo', 3: 'tercero', 4: 'cuarto', 5: 'quinto',
    6: 'sexto', 7: 'séptimo', 8: 'octavo', 9: 'noveno', 10: 'décimo',
}
_ES_ORDINAL_F = {
    1: 'primera', 2: 'segunda', 3: 'tercera', 4: 'cuarta', 5: 'quinta',
    6: 'sexta', 7: 'séptima', 8: 'octava', 9: 'novena', 10: 'décima',
}
_ES_ORDINAL_APOC = {1: 'primer', 3: 'tercer'}

_EN_ONES = (
    '', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
    'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
    'seventeen', 'eighteen', 'nineteen',
)
_EN_TENS = {
    2: 'twenty', 3: 'thirty', 4: 'forty', 5: 'fifty',
    6: 'sixty', 7: 'seventy', 8: 'eighty', 9: 'ninety',
}

_ES_STRUCT_KW = (
    r'Cap(?:ítulo|\.)|Parte|Libro|Sección|Escena|Acto|Tomo|Vol(?:umen|\.)|'
    r'N(?:úmero|úm\.|\.º|º)|Canto|Jornada|Tratado|Cuadro|Carta|Epístola|'
    r'Leyenda|Rima|Episodio|Lección|Estampa|Cuaderno|Apéndice|Anexo'
)
_EN_STRUCT_KW = (
    r'Ch(?:apter|\.)|Part|Book|Section|Act|Scene|Vol(?:ume|\.)|'
    r'Canto|Letter|Episode|Lesson|Stave|Appendix'
)
_ES_ORDINAL_WORD = (
    r'primer(?:o|a)?|segund[oa]|tercer(?:o|a)?|cuart[oa]|quint[oa]|'
    r'sext[oa]|séptim[oa]|octav[oa]|noven[oa]|décim[oa]|últim[oa]|únic[oa]|'
    r'uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez'
)
_EN_NUMBER_WORD = (
    r'one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
    r'thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|'
    r'first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last'
)

_BARE_ROMAN_HEADING_RE = re.compile(r'^([IVXLCDM]+)\.?$')
_BARE_ARABIC_HEADING_RE = re.compile(r'^(\d{1,3})\.?$')
_ES_NUMBERED_HEADING_RE = re.compile(
    rf'^(?i:{_ES_STRUCT_KW})\s+'
    rf'(?:[IVXLCDM]+|\d{{1,3}}(?:\.?(?i:er|[ºª°]))?|(?i:{_ES_ORDINAL_WORD}))'
    rf'(?:$|\s*[.:,\u2014\u2015\u2013\-](?:\s+.*)?$)',
)
_ES_PREPOSED_ORDINAL_HEADING_RE = re.compile(
    rf'^(?i:{_ES_ORDINAL_WORD}|[1-9]\.?(?:er|[ºª°])|10\.?[ºª°])\s+'
    r'(?i:capítulo|parte|libro|acto|escena|tomo|volumen|canto|jornada|tratado|cuadro|leyenda|episodio|lección)'
    r'(?:$|\s*[.:,\u2014\u2015\u2013\-](?:\s+.*)?$)',
)
_EN_NUMBERED_HEADING_RE = re.compile(
    rf'^(?i:{_EN_STRUCT_KW})\s+'
    rf'(?:[IVXLCDM]+|\d{{1,3}}|(?i:{_EN_NUMBER_WORD}))'
    rf'(?:$|\s*[.:,\u2014\u2015\u2013\-](?:\s+.*)?$)',
)
_STANDALONE_LABEL_RE = re.compile(
    r'^(?:prólogo|epílogo|prefacio|introducción|conclusión|apéndice|anexo|dedicatoria|'
    r'preámbulo|preludio|interludio|pos[t]?facio|nota\s+del\s+(?:autor|editor)|nota\s+de\s+la\s+autora|'
    r'nota\s+preliminar|advertencia|'
    r'prologue|epilogue|preface|introduction|conclusion|appendix|foreword|afterword|dedication|'
    r"prelude|interlude|author['’]s\s+note|editor['’]s\s+note)"
    r'(?:\s*\([^)]{1,40}\))?'
    r'(?:$|[.:?!]$|\s*[:\u2014\u2015\u2013\-]\s+\S.*$)',
    re.IGNORECASE,
)

_ES_KW_ROMAN_RE = re.compile(
    rf'^((?i:{_ES_STRUCT_KW}))(\s+)([IVXLCDM]+)(?=$|\s*[.:,\u2014\u2015\u2013\-])',
)
_EN_KW_ROMAN_RE = re.compile(
    rf'^((?i:{_EN_STRUCT_KW}))(\s+)([IVXLCDM]+)(?=$|\s*[.:,\u2014\u2015\u2013\-])',
)
_LEADING_ROMAN_TITLE_RE = re.compile(
    r'^([IVXLCDM]+)(\s*(?:\.|[:\u2014\u2015\u2013\-])\s+)(\S.*)$'
)
_ES_ORDINAL_ABBREV_RE = re.compile(r'\b(\d{1,3})\.?(er|[ºª°])(?=\b|\s|$|[.:,\u2014\u2015\u2013\-])', re.IGNORECASE)
_ES_HEADING_DASH_SEP_RE = re.compile(
    rf'^((?i:{_ES_STRUCT_KW})\s+[\wáéíóúüñÁÉÍÓÚÜÑ]+(?:\s+(?:y\s+)?[\wáéíóúüñÁÉÍÓÚÜÑ]+){{0,3}})\s+[\u2014\u2015\u2013\-]\s+(?=\S)',
)
_EN_HEADING_DASH_SEP_RE = re.compile(
    rf'^((?i:{_EN_STRUCT_KW})\s+[\w\-]+(?:\s+[\w\-]+){{0,2}})\s+[\u2014\u2015\u2013\-]\s+(?=\S)',
)


def normalize(text):
    text = text.translate(str.maketrans('', '', '\u00ad\u200b\ufeff'))
    # Keep lexical hyphens; only remove the physical line wrap after them.
    text = re.sub(r'(?<=\w)-[ \t]*\r?\n\s*(?=\w)', '-', text)
    return ' '.join(text.split())


def normalize_spanish_dialogue(text: str) -> str:
    """Normalize Spanish em-dash/en-dash dialogue rayas into natural TTS clause pauses.

    Preserves regular compound hyphens (e.g. teórico-práctico, twenty-eight),
    numeric ranges (1894–1912), negative numbers (–5), and English unspaced or
    symmetrically spaced parenthetical dashes.
    """
    if not text or not any(ch in text for ch in _DIALOGUE_DASH):
        return text

    s = text.strip()
    if _DIALOGUE_START_RE.match(s):
        s = _DIALOGUE_LEAD_RE.sub('', s)
        s = _DIALOGUE_CLOSE_PUNCT_RE.sub(r'\1', s)

        def _replace_dialogue_dash(match: re.Match) -> str:
            before = s[:match.start()].rstrip()
            return ' ' if _PAUSE_BEFORE_DASH_RE.search(before) else ', '

        s = _DIALOGUE_INNER_DASH_RE.sub(_replace_dialogue_dash, s)
    else:
        def _replace_rae_pair(match: re.Match) -> str:
            prefix, inner = match.group(1), match.group(2)
            lead = ' ' if _PAUSE_BEFORE_DASH_RE.search(prefix) else ', '
            next_char = s[match.end():match.end() + 1]
            tail = '' if next_char in '.,;:!?…' else ','
            return f'{prefix}{lead}{inner}{tail}'

        s = _RAE_PAIRED_INCISO_RE.sub(_replace_rae_pair, s)
        s = _COLON_INLINE_DIALOGUE_RE.sub(r'\1 ', s)

        def _replace_asymmetric_open(match: re.Match) -> str:
            before = s[:match.start()].rstrip()
            return ' ' if _PAUSE_BEFORE_DASH_RE.search(before) else ', '

        s = _ASYMMETRIC_OPEN_DASH_RE.sub(_replace_asymmetric_open, s)

    s = re.sub(r',\s*,+', ',', s)
    return normalize(s)


def ensure_heading_punctuation(text: str, *, is_heading: bool = False) -> str:
    """Ensure standalone headings end with terminal punctuation to prevent rising pitch."""
    s = text.strip()
    if not s or _TERMINAL_PUNCT_RE.search(s):
        return s
    if is_heading:
        return s + '.'
    if len(s) <= 120 and not _NON_HEADING_END_RE.search(s) and re.search(r'\w', s):
        return s + '.'
    return s


def normalize_tts_typography(text: str) -> str:
    """Clean stray EPUB typography (spaced/runaway ellipses, stray spaces around punctuation)."""
    if not text:
        return text
    s = _SPACED_ELLIPSIS_RE.sub('…', text)
    s = _MULTI_DOT_RE.sub('…', s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r'\1', s)
    s = _SPACE_AFTER_OPEN_ES_RE.sub(r'\1', s)
    return normalize(s)


def _parse_roman(token: str) -> int | None:
    """Parse a strict uppercase canonical Roman numeral (1..3999), else None."""
    if not token or not token.isupper() or not _ROMAN_RE.fullmatch(token):
        return None
    total = 0
    prev = 0
    for ch in reversed(token):
        val = _ROMAN_VALUES[ch]
        total = total - val if val < prev else total + val
        prev = val
    return total if 1 <= total <= 3999 else None


def _spanish_cardinal(n: int) -> str:
    """Spell out a Spanish cardinal number (1..999) for unambiguous TTS pronunciation."""
    if n < 1 or n > 999:
        return str(n)
    if n < 30:
        return _ES_UNITS[n]
    if n < 100:
        t, rem = divmod(n, 10)
        return _ES_TENS[t] if rem == 0 else f'{_ES_TENS[t]} y {_ES_UNITS[rem]}'
    if n == 100:
        return 'cien'
    if n < 200:
        return f'ciento {_spanish_cardinal(n - 100)}'
    h, rem = divmod(n, 100)
    return _ES_HUNDREDS[h] if rem == 0 else f'{_ES_HUNDREDS[h]} {_spanish_cardinal(rem)}'


def _english_cardinal(n: int) -> str:
    """Spell out an English cardinal number (1..999) for unambiguous TTS pronunciation."""
    if n < 1 or n > 999:
        return str(n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, rem = divmod(n, 10)
        return _EN_TENS[t] if rem == 0 else f'{_EN_TENS[t]}-{_EN_ONES[rem]}'
    h, rem = divmod(n, 100)
    return f'{_EN_ONES[h]} hundred' if rem == 0 else f'{_EN_ONES[h]} hundred {_english_cardinal(rem)}'


def _spanish_ordinal(n: int, suffix: str) -> str:
    """Expand Spanish ordinal abbreviations (1.º, 2.ª, 1.er) into spoken Spanish words."""
    suf = suffix.lower()
    if suf == 'er' and n in _ES_ORDINAL_APOC:
        return _ES_ORDINAL_APOC[n]
    if suf == 'ª':
        return _ES_ORDINAL_F.get(n) or _spanish_cardinal(n)
    return _ES_ORDINAL_M.get(n) or _spanish_cardinal(n)


def _strip_heading_ornaments(text: str) -> str:
    """Remove symmetric decorative rules/asterisks/bullets around a heading (e.g. '— II —' -> 'II')."""
    s = text.strip()
    s = _SECTION_SIGN_RE.sub('', s).strip()
    m = _ORNAMENT_PAIR_RE.match(s)
    if m and any(ch.isalnum() for ch in m.group(2)):
        return m.group(2).strip()
    return s


def _is_bare_roman_heading(text: str) -> int | None:
    """Return numeric value (1..99) if text is a bare Roman numeral heading, else None."""
    m = _BARE_ROMAN_HEADING_RE.fullmatch(text.strip())
    if not m:
        return None
    tok = m.group(1)
    if tok in _BARE_ROMAN_EXCLUDED:
        return None
    val = _parse_roman(tok)
    return val if val is not None and 1 <= val <= 99 else None


def is_structural_heading(text: str) -> bool:
    """Return True when a standalone block is unmistakably a chapter/section heading.

    Detects non-<h1>..<h6> headings common in Wikisource and classic EPUBs (such as
    <div><b>I</b></div>, <p>Capítulo IV</p>, <p>Primera parte</p>, <p>Prólogo</p>)
    without matching normal narrative prose or dialogue.
    """
    s = normalize(text)
    if not s or len(s) > 120:
        return False
    core = _strip_heading_ornaments(s)
    if not core or _NON_HEADING_END_RE.search(core):
        return False
    if _is_bare_roman_heading(core) is not None:
        return True
    m_arabic = _BARE_ARABIC_HEADING_RE.fullmatch(core)
    if m_arabic and 1 <= int(m_arabic.group(1)) <= 299:
        return True
    if _ES_NUMBERED_HEADING_RE.match(core) or _ES_PREPOSED_ORDINAL_HEADING_RE.match(core):
        return True
    if _EN_NUMBERED_HEADING_RE.match(core):
        return True
    if _STANDALONE_LABEL_RE.fullmatch(core):
        return True
    return False


def _is_all_caps_heading(text: str) -> bool:
    """Return True if a heading is written entirely in uppercase (excluding bare Roman numerals)."""
    s = text.strip()
    if not s or len(s) > 120 or _NON_HEADING_END_RE.search(s):
        return False
    if _is_bare_roman_heading(s) is not None:
        return False
    letters = [ch for ch in s if ch.isalpha()]
    if len(letters) < 4 and not (len(s.split()) >= 2 and len(letters) >= 3):
        return False
    return all(ch.isupper() for ch in letters)


def _sentence_case_heading(text: str, *, language: str = '') -> str:
    """Convert an ALL-CAPS heading into natural sentence case for TTS without mangling numerals."""
    lowered = text.lower()
    # Preserve standalone uppercase Roman numerals in non-initial positions (e.g. FELIPE II, SIGLO XIX)
    # and after structural keywords when language is unspecified (so a later language pass can expand them).
    orig_tokens = text.split()
    low_tokens = lowered.split()
    if len(orig_tokens) == len(low_tokens):
        for idx, (orig, low) in enumerate(zip(orig_tokens, low_tokens)):
            core = orig.strip('.,:;!?¿¡()[]«»"\'—–-')
            if not core:
                continue
            val = _parse_roman(core)
            if val is not None:
                # Keep Roman numeral uppercase for monarchs/centuries (<=30, non-initial)
                # or after a structural keyword when language is not yet known.
                if (idx > 0 and val <= 30 and core not in _BARE_ROMAN_EXCLUDED) or (
                    not language and val <= 399 and idx > 0
                ):
                    low_tokens[idx] = orig
        lowered = ' '.join(low_tokens)

    # Capitalize the first alphabetic character at start and after sentence-ending punctuation.
    chars = list(lowered)
    cap_next = True
    for i, ch in enumerate(chars):
        if cap_next and ch.isalpha():
            chars[i] = ch.upper()
            cap_next = False
        elif ch in '.!?…':
            cap_next = True
    out = ''.join(chars)
    if language == 'en':
        out = re.sub(r"\bi(?=(?:'(?:m|ll|ve|d))?\b)", 'I', out)
    return out


def normalize_heading_text(text: str, *, language: str = '', is_heading: bool = False) -> str:
    """Normalize chapter and section headings for natural, language-aware TTS delivery.

    - Strips decorative symmetric ornaments ('— II —' -> 'II').
    - Expands Roman numerals and common heading abbreviations/ordinals in headings
      ('I' -> 'Uno', 'Capítulo IV' -> 'Capítulo cuatro', 'Chapter IV' -> 'Chapter four')
      without inventing words the book does not have or altering body prose.
    - Converts ALL-CAPS headings ('EL MONTE DE LAS ÁNIMAS') to natural sentence case so
      TTS phonemizers do not spell short uppercase words as acronyms.
    """
    s = normalize(text)
    if not s:
        return s
    heading = is_heading or is_structural_heading(s)
    if not heading:
        return s

    lang = _normalize_language(language)
    s = _strip_heading_ornaments(s)
    was_all_caps = _is_all_caps_heading(s)

    if lang == 'es':
        s = re.sub(r'^(?i:cap\.)\s*(?=[IVXLCDM\d])', 'Capítulo ', s)
        s = re.sub(r'^(?i:vol\.)\s*(?=[IVXLCDM\d])', 'Volumen ', s)
        s = re.sub(r'^(?i:núm\.|n\.º|nº)\s*(?=[IVXLCDM\d])', 'Número ', s)

        def _repl_es_ordinal(m: re.Match) -> str:
            word = _spanish_ordinal(int(m.group(1)), m.group(2))
            return word.capitalize() if m.start() == 0 else word

        s = _ES_ORDINAL_ABBREV_RE.sub(_repl_es_ordinal, s)

        bare_val = _is_bare_roman_heading(s)
        if bare_val is not None:
            s = _spanish_cardinal(bare_val).capitalize()
        else:
            m_kw = _ES_KW_ROMAN_RE.match(s)
            if m_kw:
                val = _parse_roman(m_kw.group(3))
                if val is not None and val <= 399:
                    s = f'{m_kw.group(1)}{m_kw.group(2)}{_spanish_cardinal(val)}{s[m_kw.end():]}'
            elif is_heading:
                m_lead = _LEADING_ROMAN_TITLE_RE.match(s)
                if m_lead:
                    val = _parse_roman(m_lead.group(1))
                    if val is not None and val <= 399 and m_lead.group(1) not in _BARE_ROMAN_EXCLUDED:
                        sep = ': ' if ':' in m_lead.group(2) else '. '
                        s = f'{_spanish_cardinal(val).capitalize()}{sep}{m_lead.group(3)}'
            s = _ES_HEADING_DASH_SEP_RE.sub(r'\1. ', s)
    elif lang == 'en':
        s = re.sub(r'^(?i:ch\.)\s*(?=[IVXLCDM\d])', 'Chapter ', s)
        s = re.sub(r'^(?i:vol\.)\s*(?=[IVXLCDM\d])', 'Volume ', s)

        bare_val = _is_bare_roman_heading(s)
        if bare_val is not None:
            s = _english_cardinal(bare_val).capitalize()
        else:
            m_kw = _EN_KW_ROMAN_RE.match(s)
            if m_kw:
                val = _parse_roman(m_kw.group(3))
                if val is not None and val <= 399:
                    s = f'{m_kw.group(1)}{m_kw.group(2)}{_english_cardinal(val)}{s[m_kw.end():]}'
            elif is_heading:
                m_lead = _LEADING_ROMAN_TITLE_RE.match(s)
                if m_lead:
                    val = _parse_roman(m_lead.group(1))
                    if val is not None and val <= 399 and m_lead.group(1) not in _BARE_ROMAN_EXCLUDED:
                        sep = ': ' if ':' in m_lead.group(2) else '. '
                        s = f'{_english_cardinal(val).capitalize()}{sep}{m_lead.group(3)}'
            s = _EN_HEADING_DASH_SEP_RE.sub(r'\1. ', s)

    if was_all_caps:
        s = _sentence_case_heading(s, language=lang)

    return normalize(s)


def prepare_tts_text(text: str, *, language: str = '', is_heading: bool = False) -> str:
    """Prepare an extracted EPUB paragraph for natural TTS synthesis."""
    lang = _normalize_language(language)
    heading = is_heading or is_structural_heading(text)
    cleaned = normalize_heading_text(text, language=lang, is_heading=heading) if heading else text
    cleaned = normalize_spanish_dialogue(cleaned) if lang != 'en' else cleaned
    cleaned = normalize_tts_typography(cleaned)
    return ensure_heading_punctuation(cleaned, is_heading=heading)


def strip_brackets(text: str) -> str:
    """Optionally strip parentheticals/bracketed footnotes like (cf. p. 12) or [1]."""
    cleaned = text
    for _ in range(3):
        updated = re.sub(r'\s*(?:\([^()]*\)|\[[^\[\]]*\])', '', cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = re.sub(r'\s+([,.;:!?…])', r'\1', cleaned)
    return normalize(cleaned)


class NarrationHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self._blocks = []
        self._cur = []
        self._cur_is_heading = False
        self.heading = None
        self._heading_buf = None

    def _in_heading(self) -> bool:
        return any(tag in HEADINGS and not hidden for tag, hidden in self.stack)

    def _flush_block(self):
        if self._cur:
            text = normalize(''.join(self._cur))
            if text:
                self._blocks.append((text, self._cur_is_heading))
            self._cur = []
        self._cur_is_heading = False

    def handle_starttag(self, tag, attrs):
        tag = tag.split(':')[-1]
        attrs = dict(attrs)
        markers = set((attrs.get('epub:type', '') or '').split()) | set((attrs.get('role', '') or '').split())
        hidden = bool(self.stack and self.stack[-1][1]) or tag in OMIT or 'hidden' in attrs or (attrs.get('aria-hidden', '') or '').lower() == 'true' or bool(markers & MARKERS)
        if not hidden:
            if tag in BLOCKS:
                self._flush_block()
            elif tag in {'br', 'td', 'th'}:
                self._cur.append(' ')
            elif tag == 'img' and attrs.get('alt'):
                self._cur.append(' ' + attrs['alt'] + ' ')
                if self._in_heading():
                    self._cur_is_heading = True
            if self.heading is None and tag in {'h1', 'h2', 'h3'} and self._heading_buf is None:
                self._heading_buf = []
        if tag not in VOID:
            self.stack.append((tag, hidden))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        tag = tag.split(':')[-1]
        if tag in {'h1', 'h2', 'h3'} and self._heading_buf is not None:
            candidate = normalize(''.join(self._heading_buf))
            if candidate and len(candidate) <= 120:
                self.heading = candidate
            self._heading_buf = None
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                hidden = self.stack[i][1]
                del self.stack[i:]
                if not hidden and tag in BLOCKS:
                    self._flush_block()
                break

    def handle_data(self, text):
        if not self.stack or not self.stack[-1][1]:
            # Source formatting is whitespace, not a paragraph boundary.
            text = re.sub(r'(?<=\w)-[ \t]*\r?\n\s*(?=\w)', '-', text)
            clean = re.sub(r'\s+', ' ', text)
            self._cur.append(clean)
            if clean.strip() and self._in_heading():
                self._cur_is_heading = True
            if self._heading_buf is not None:
                self._heading_buf.append(clean)

    def blocks(self):
        self._flush_block()
        return list(self._blocks)

    def paragraphs(self):
        return [text for text, _ in self.blocks()]


def _decode_html(data: bytes) -> str:
    encoding = 'utf-8-sig'
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        encoding = 'utf-16'
    else:
        declaration = re.search(br'^\s*<\?xml[^>]*encoding=[\'"]([^\'"]+)', data[:200])
        if declaration:
            encoding = declaration[1].decode('ascii')
    try:
        return data.decode(encoding)
    except (UnicodeError, LookupError) as exc:
        raise ValueError('Could not read the text encoding of a chapter in the EPUB.') from exc


def html_paragraphs(data):
    parser = NarrationHTML()
    parser.feed(_decode_html(data))
    parser.close()
    return parser.paragraphs()


def html_blocks_and_heading(data):
    parser = NarrationHTML()
    parser.feed(_decode_html(data))
    parser.close()
    return parser.blocks(), parser.heading


def html_paragraphs_and_heading(data):
    blocks, heading = html_blocks_and_heading(data)
    return [text for text, _ in blocks], heading


def archive_path(base, href):
    url = urlsplit(href)
    path = unquote(url.path)
    if url.scheme or url.netloc or path.startswith('/') or '\\' in path or '\0' in path:
        raise ValueError('The EPUB contains an invalid or external path reference.')
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base), path))
    if path in {'.', '..'} or path.startswith('../'):
        raise ValueError('The EPUB references a file outside the book archive.')
    return path


def validate_archive(path):
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 10000 or sum(e.file_size for e in entries) > 100 * 1024**2:
                raise ValueError('EPUB expands beyond the 100 MB limit.')
            if len({e.filename for e in entries}) != len(entries):
                raise ValueError('The EPUB contains duplicate files.')
            for entry in entries:
                if entry.file_size > 20 * 1024**2 or entry.flag_bits & 1:
                    raise ValueError('Oversized or encrypted EPUB entry.')
                if '..' in Path(entry.filename).parts or entry.filename.startswith(('/', '\\')) or '\\' in entry.filename:
                    raise ValueError('Unsafe EPUB paths.')
                with archive.open(entry) as stream:
                    count = 0
                    while block := stream.read(65536):
                        count += len(block)
                        if count > 20 * 1024**2:
                            raise ValueError('EPUB entry is too large.')
            if 'META-INF/container.xml' not in archive.namelist():
                raise ValueError('Not a valid EPUB container.')
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError('Could not open the EPUB. Make sure it is not damaged or DRM-protected.') from exc


def split_paragraph(text):
    """Bound every request while preserving every non-whitespace character."""
    while len(text) > MAX_CHARS:
        window = text[:MAX_CHARS + 1]
        ends = [m.end() for m in re.finditer(r'[.!?…][»”"\']?(?=\s)', window)]
        cut = ends[-1] if ends and ends[-1] >= MAX_CHARS // 2 else window.rfind(' ', 0, MAX_CHARS + 1)
        if cut <= 0:
            cut = MAX_CHARS
        yield text[:cut].rstrip()
        text = text[cut:].lstrip()
    if text:
        yield text


def _normalize_language(raw: str) -> str:
    code = (raw or '').strip().lower().replace('_', '-')
    primary = code.split('-', 1)[0]
    if primary in {'es', 'spa'}:
        return 'es'
    if primary in {'en', 'eng'}:
        return 'en'
    return primary


def _toc_titles(archive: zipfile.ZipFile, package_path: str, manifest: dict) -> dict[str, str]:
    """Map archive chapter paths -> human chapter titles from EPUB 3 nav or EPUB 2 NCX."""
    titles: dict[str, str] = {}

    # 1. EPUB 3 nav document (properties contains 'nav')
    for item in manifest.values():
        props = set((item.get('properties') or '').split())
        if 'nav' in props and item.get('href'):
            try:
                nav_path = archive_path(package_path, item.get('href', ''))
                nav_xml = XML.fromstring(archive.read(nav_path))
                for nav in nav_xml.findall('.//{*}nav'):
                    nav_types = ' '.join(v for k, v in nav.attrib.items() if k.endswith('type') or k == 'role').split()
                    if 'toc' in nav_types or 'doc-toc' in nav_types or not titles:
                        for link in nav.findall('.//{*}a'):
                            href = (link.attrib.get('href') or '').strip()
                            label = normalize(''.join(link.itertext()))
                            if href and label:
                                try:
                                    target = archive_path(nav_path, href)
                                    titles.setdefault(target, label[:120])
                                except ValueError:
                                    pass
                        if titles:
                            return titles
            except (KeyError, ValueError, ParseError, DefusedXmlException):
                pass

    # 2. EPUB 2 NCX table of contents
    for item in manifest.values():
        if item.get('media-type') == 'application/x-dtbncx+xml' and item.get('href'):
            try:
                ncx_path = archive_path(package_path, item.get('href', ''))
                ncx_xml = XML.fromstring(archive.read(ncx_path))
                for point in ncx_xml.findall('.//{*}navPoint'):
                    label = normalize(point.findtext('./{*}navLabel/{*}text', ''))
                    content = point.find('./{*}content')
                    src = (content.attrib.get('src') or '').strip() if content is not None else ''
                    if src and label:
                        try:
                            target = archive_path(ncx_path, src)
                            titles.setdefault(target, label[:120])
                        except ValueError:
                            pass
            except (KeyError, ValueError, ParseError, DefusedXmlException):
                pass
    return titles


def _find_cover_item(package, manifest: dict):
    # EPUB 3: <item properties="cover-image" ...>
    for item in manifest.values():
        if 'cover-image' in set((item.get('properties') or '').split()):
            if (item.get('media-type') or '').lower() in COVER_TYPES:
                return item
    # EPUB 2: <meta name="cover" content="cover-id"/>
    for meta in package.findall('./{*}metadata/{*}meta'):
        if (meta.attrib.get('name') or '').lower() == 'cover':
            cid = meta.attrib.get('content', '').strip()
            item = manifest.get(cid)
            if item is not None and (item.get('media-type') or '').lower() in COVER_TYPES:
                return item
    return None


def extract_cover(path) -> tuple[bytes, str] | None:
    """Safely extract cover image bytes and file extension from an EPUB, if present."""
    validate_archive(path)
    try:
        with zipfile.ZipFile(path) as archive:
            container = XML.fromstring(archive.read('META-INF/container.xml'))
            rootfile = container.find('.//{*}rootfile')
            if rootfile is None:
                return None
            package_path = archive_path('', rootfile.attrib['full-path'])
            package = XML.fromstring(archive.read(package_path))
            manifest = {item.attrib['id']: item for item in package.findall('./{*}manifest/{*}item')}
            cover_item = _find_cover_item(package, manifest)
            if cover_item is None or not cover_item.get('href'):
                return None
            cover_path = archive_path(package_path, cover_item.get('href', ''))
            data = archive.read(cover_path)
            if not data or len(data) > MAX_COVER_BYTES:
                return None
            ext = COVER_TYPES.get((cover_item.get('media-type') or '').lower(), '.jpg')
            return data, ext
    except (KeyError, ValueError, ParseError, DefusedXmlException):
        return None


def extract_book(path):
    validate_archive(path)
    try:
        with zipfile.ZipFile(path) as archive:
            container = XML.fromstring(archive.read('META-INF/container.xml'))
            rootfile = container.find('.//{*}rootfile')
            if rootfile is None:
                raise ValueError('The EPUB is missing its main package document.')
            package_path = archive_path('', rootfile.attrib['full-path'])
            package = XML.fromstring(archive.read(package_path))
            title = normalize(package.findtext('./{*}metadata/{*}title', '')) or Path(path).stem
            author = normalize(package.findtext('./{*}metadata/{*}creator', ''))
            language = _normalize_language(package.findtext('./{*}metadata/{*}language', ''))
            manifest = {item.attrib['id']: item for item in package.findall('./{*}manifest/{*}item')}
            toc_map = _toc_titles(archive, package_path, manifest)
            has_cover = _find_cover_item(package, manifest) is not None
            default_prefix = 'Chapter' if language == 'en' else 'Capítulo'

            passages, chapters = [], []
            for ref in package.findall('./{*}spine/{*}itemref'):
                item = manifest[ref.attrib['idref']]
                visited = set()
                while item.get('media-type') not in {'application/xhtml+xml', 'text/html'}:
                    if item.get('id') in visited or not item.get('fallback'):
                        raise ValueError('A chapter in the EPUB does not contain readable HTML text.')
                    visited.add(item.get('id'))
                    item = manifest[item.attrib['fallback']]
                chapter_path = archive_path(package_path, item.attrib['href'])
                blocks, heading = html_blocks_and_heading(archive.read(chapter_path))
                if not blocks:
                    continue
                chapter = len(chapters)
                ch_title = toc_map.get(chapter_path) or heading or f'{default_prefix} {chapter + 1}'
                toc_title = toc_map.get(chapter_path)
                ch_chars = 0
                for block_idx, (paragraph, is_heading) in enumerate(blocks):
                    block_is_heading = is_heading or is_structural_heading(paragraph)
                    if not block_is_heading:
                        if block_idx <= 2 and toc_title and normalize(paragraph).casefold() == toc_title.casefold():
                            block_is_heading = True
                        elif block_idx == 0 and _is_all_caps_heading(paragraph):
                            block_is_heading = True
                    tts_paragraph = prepare_tts_text(paragraph, language=language, is_heading=block_is_heading)
                    if not tts_paragraph:
                        continue
                    chunks = list(split_paragraph(tts_paragraph))
                    for i, text in enumerate(chunks):
                        ch_chars += len(text)
                        entry = {'text': text, 'chapter': chapter, 'pause_ms': 650 if i == len(chunks) - 1 else 250}
                        if block_is_heading:
                            entry['is_heading'] = True
                        passages.append(entry)
                if ch_chars == 0:
                    continue
                passages[-1]['pause_ms'] = 1200
                chapters.append({'index': chapter, 'source': chapter_path, 'title': ch_title, 'chars': ch_chars})
            if not passages:
                raise ValueError('The EPUB does not contain readable text to narrate.')
            return {
                'title': title,
                'author': author,
                'language': language,
                'has_cover': has_cover,
                'chapters': chapters,
                'plan_version': PLAN_VERSION,
            }, passages
    except (KeyError, ParseError, DefusedXmlException) as exc:
        raise ValueError('The EPUB has an incomplete structure or invalid XML.') from exc


def filter_passages(metadata: dict, passages: list[dict], *, selected_chapters=None, skip_brackets: bool = False):
    """Filter chapters and optionally strip ()/[] notes, re-indexing chapters contiguously."""
    chapters = metadata.get('chapters') or []
    if selected_chapters is not None:
        keep = {int(i) for i in selected_chapters if 0 <= int(i) < len(chapters)}
    else:
        keep = set(range(len(chapters)))
    if not keep:
        raise ValueError('Select at least one chapter to convert.')

    remap = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted(keep))}
    new_chapters = []
    for old_idx in sorted(keep):
        ch = dict(chapters[old_idx])
        ch['index'] = remap[old_idx]
        new_chapters.append(ch)

    filtered = []
    for p in passages:
        if p['chapter'] not in remap:
            continue
        is_heading = bool(p.get('is_heading', False))
        text = strip_brackets(p['text']) if skip_brackets else p['text']
        if skip_brackets and text:
            text = ensure_heading_punctuation(text, is_heading=is_heading)
        if not text:
            continue
        entry = {'text': text, 'chapter': remap[p['chapter']], 'pause_ms': p['pause_ms']}
        if is_heading:
            entry['is_heading'] = True
        filtered.append(entry)

    if not filtered:
        raise ValueError('No readable text remains after applying the selected filters.')

    # Ensure last passage of each chapter has chapter pause
    for i, p in enumerate(filtered):
        if i + 1 == len(filtered) or filtered[i + 1]['chapter'] != p['chapter']:
            p['pause_ms'] = 1200

    # Recompute per-chapter char counts
    counts = {i: 0 for i in range(len(new_chapters))}
    for p in filtered:
        counts[p['chapter']] = counts.get(p['chapter'], 0) + len(p['text'])
    for ch in new_chapters:
        ch['chars'] = counts.get(ch['index'], 0)

    new_meta = {**metadata, 'chapters': new_chapters}
    return new_meta, filtered
