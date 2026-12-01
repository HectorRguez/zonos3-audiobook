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

PLAN_VERSION = 2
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


def prepare_tts_text(text: str, *, language: str = '', is_heading: bool = False) -> str:
    """Prepare an extracted EPUB paragraph for natural TTS synthesis."""
    lang = _normalize_language(language)
    cleaned = normalize_spanish_dialogue(text) if lang != 'en' else text
    cleaned = normalize_tts_typography(cleaned)
    return ensure_heading_punctuation(cleaned, is_heading=is_heading)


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
        raise ValueError('No se pudo leer la codificación de un capítulo del EPUB.') from exc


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
        raise ValueError('El EPUB contiene una referencia externa o una ruta no válida.')
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base), path))
    if path in {'.', '..'} or path.startswith('../'):
        raise ValueError('El EPUB contiene una ruta fuera del libro.')
    return path


def validate_archive(path):
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 10000 or sum(e.file_size for e in entries) > 100 * 1024**2:
                raise ValueError('EPUB expands beyond the 100 MB limit.')
            if len({e.filename for e in entries}) != len(entries):
                raise ValueError('El EPUB contiene archivos duplicados.')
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
        raise ValueError('No se pudo abrir el EPUB. Comprueba que no esté dañado o protegido.') from exc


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
                raise ValueError('El EPUB no contiene un documento principal.')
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
                        raise ValueError('Un capítulo del EPUB no tiene texto HTML legible.')
                    visited.add(item.get('id'))
                    item = manifest[item.attrib['fallback']]
                chapter_path = archive_path(package_path, item.attrib['href'])
                blocks, heading = html_blocks_and_heading(archive.read(chapter_path))
                if not blocks:
                    continue
                chapter = len(chapters)
                ch_title = toc_map.get(chapter_path) or heading or f'{default_prefix} {chapter + 1}'
                ch_chars = 0
                for paragraph, is_heading in blocks:
                    tts_paragraph = prepare_tts_text(paragraph, language=language, is_heading=is_heading)
                    if not tts_paragraph:
                        continue
                    chunks = list(split_paragraph(tts_paragraph))
                    for i, text in enumerate(chunks):
                        ch_chars += len(text)
                        entry = {'text': text, 'chapter': chapter, 'pause_ms': 650 if i == len(chunks) - 1 else 250}
                        if is_heading:
                            entry['is_heading'] = True
                        passages.append(entry)
                if ch_chars == 0:
                    continue
                passages[-1]['pause_ms'] = 1200
                chapters.append({'index': chapter, 'source': chapter_path, 'title': ch_title, 'chars': ch_chars})
            if not passages:
                raise ValueError('El EPUB no contiene texto legible para narrar.')
            return {
                'title': title,
                'author': author,
                'language': language,
                'has_cover': has_cover,
                'chapters': chapters,
                'plan_version': PLAN_VERSION,
            }, passages
    except (KeyError, ParseError, DefusedXmlException) as exc:
        raise ValueError('El EPUB tiene una estructura incompleta o XML no válido.') from exc


def filter_passages(metadata: dict, passages: list[dict], *, selected_chapters=None, skip_brackets: bool = False):
    """Filter chapters and optionally strip ()/[] notes, re-indexing chapters contiguously."""
    chapters = metadata.get('chapters') or []
    if selected_chapters is not None:
        keep = {int(i) for i in selected_chapters if 0 <= int(i) < len(chapters)}
    else:
        keep = set(range(len(chapters)))
    if not keep:
        raise ValueError('Selecciona al menos un capítulo para convertir.')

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
        raise ValueError('No queda texto legible tras aplicar los filtros seleccionados.')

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
