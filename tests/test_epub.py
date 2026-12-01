import zipfile
from pathlib import Path

import pytest

from zonos3_audiobook.epub import (
    ensure_heading_punctuation,
    extract_book,
    filter_passages,
    html_paragraphs,
    is_structural_heading,
    normalize_heading_text,
    normalize_spanish_dialogue,
    prepare_tts_text,
    split_paragraph,
    validate_archive,
)


def archive(tmp_path, files):
    path = tmp_path / 'book.epub'
    with zipfile.ZipFile(path, 'w') as epub:
        for name, text in files.items():
            epub.writestr(name, text)
    return path


def fixture(tmp_path, name):
    root = Path(__file__).parent / 'fixtures' / name
    return archive(tmp_path, {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()})


@pytest.mark.parametrize('name,title,chapters', [('epub2-book', 'Spanish Fixture', 1), ('epub3-book', 'Fixture Book', 2)])
def test_epub_versions_resolve_encoded_paths_and_spine(tmp_path, name, title, chapters):
    metadata, passages = extract_book(fixture(tmp_path, name))
    assert metadata['title'] == title
    assert len(metadata['chapters']) == chapters
    assert passages[0]['chapter'] == 0
    assert passages[-1]['chapter'] == chapters - 1
    if chapters == 2:
        assert metadata['chapters'][0]['title'] == 'The First Chapter'
        assert metadata['chapters'][1]['title'] == 'The Second Chapter'
        assert metadata['chapters'][1]['source'] == 'EPUB/text/chapter 2.xhtml'
        assert passages[0]['text'] == 'The First Chapter.'
        assert passages[3]['text'] == 'The Second Chapter.'
    assert all(p['pause_ms'] == 1200 for i, p in enumerate(passages) if i + 1 == len(passages) or passages[i + 1]['chapter'] != p['chapter'])


def test_semantic_cleanup_preserves_numbers_dialogue_and_notes():
    html = '''<html><head><title>omit</title></head><body>
    <nav><p>Índice</p></nav><div role="doc-toc">omit</div>
    <h1>42</h1><p>—¿Vendrás mañana? —preguntó María.<a epub:type="noteref">1</a></p>
    <p>—Sí. Traeré el manual teórico-\npráctico y el cuaderno azul.<span role="doc-pagebreak">23</span></p>
    <div hidden><p>omit <span>nested</span></p></div><p aria-hidden="true">omit</p>
    <p>co\u00adrazón\u200b &amp; café\u00a0con leche.</p>
    <aside epub:type="footnote"><p>Contenido de la nota.<a role="doc-backlink">volver</a></p></aside>
    <script>omit</script><style>omit</style></body></html>'''
    assert html_paragraphs(html.encode()) == ['42', '—¿Vendrás mañana? —preguntó María.', '—Sí. Traeré el manual teórico-práctico y el cuaderno azul.', 'corazón & café con leche.', 'Contenido de la nota.']


def minimal_files(chapter='<p>A mamá.</p>', href='short.xhtml'):
    return {
        'META-INF/container.xml': '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>',
        'book.opf': f'<package><metadata><title>Corto</title></metadata><manifest><item id="short" href="{href}" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="short" linear="no"/></spine></package>',
        'short.xhtml': f'<html><body>{chapter}</body></html>',
    }


def test_short_and_nonlinear_spine_items_are_never_discarded(tmp_path):
    metadata, passages = extract_book(archive(tmp_path, minimal_files('<h1>42</h1><p>A mamá.</p>')))
    assert metadata['chapters'][0]['title'] == '42'
    assert [p['text'] for p in passages] == ['42.', 'A mamá.']


def test_image_alternative_text_is_read_but_hidden_images_are_not():
    assert html_paragraphs(b'<div><img alt="CARTA" src="map.jpg"/></div><p>Texto <img alt="flor"/> final.</p><img hidden alt="omit"/>') == ['CARTA', 'Texto flor final.']


def test_long_paragraphs_are_complete_and_bounded():
    text = 'El Dr. García llegó a las 3.14. ¿Qué pasó después? ' * 160 + 'x' * 4000
    chunks = list(split_paragraph(text))
    assert all(0 < len(c) <= 1800 for c in chunks)
    assert ''.join(''.join(c.split()) for c in chunks) == ''.join(text.split())


@pytest.mark.parametrize('href', ['missing.xhtml', '../outside.xhtml', 'https://example.com/book.xhtml', '%2fetc/passwd'])
def test_missing_or_external_spine_items_fail_the_whole_book(tmp_path, href):
    with pytest.raises(ValueError):
        extract_book(archive(tmp_path, minimal_files(href=href)))


def test_entities_and_invalid_encoding_are_rejected(tmp_path):
    files = minimal_files()
    files['book.opf'] = '<!DOCTYPE package [<!ENTITY x SYSTEM "file:///etc/passwd">]><package>&x;</package>'
    with pytest.raises(ValueError, match='XML'):
        extract_book(archive(tmp_path, files))
    with pytest.raises(ValueError, match='codificación'):
        html_paragraphs(b'<p>\xff</p>')


def test_duplicate_archive_paths_are_rejected(tmp_path):
    path = archive(tmp_path, minimal_files())
    with pytest.warns(UserWarning), zipfile.ZipFile(path, 'a') as epub:
        epub.writestr('short.xhtml', '<p>replaced</p>')
    with pytest.raises(ValueError, match='duplicados'):
        validate_archive(path)


@pytest.mark.parametrize('raw,expected', [
    ('—Hola —dijo Juan—. ¿Cómo estás?', 'Hola, dijo Juan. ¿Cómo estás?'),
    ('—Hola —dijo Juan—, ¿cómo estás?', 'Hola, dijo Juan, ¿cómo estás?'),
    ('—Esto —dijo Juan— es increíble.', 'Esto, dijo Juan, es increíble.'),
    ('—¿De verdad piensas subir? —le preguntó Clara.', '¿De verdad piensas subir? le preguntó Clara.'),
    ('—¡Cuidado! —gritó Ana—. ¡Que cae!', '¡Cuidado! gritó Ana. ¡Que cae!'),
    ('—No sé… —murmuró Pedro—. Quizá mañana.', 'No sé… murmuró Pedro. Quizá mañana.'),
    ('—Hola, —dijo Juan.', 'Hola, dijo Juan.'),
    ('—Si vienes —dijo ella—; avísame.', 'Si vienes, dijo ella; avísame.'),
    ('—Dime —pidió ella—: ¿qué encontraste?', 'Dime, pidió ella: ¿qué encontraste?'),
    ('— Hola — dijo Juan —. ¿Cómo estás?', 'Hola, dijo Juan. ¿Cómo estás?'),
    ('–Buenos días –saludó Mateo–. ¿Cómo estás?', 'Buenos días, saludó Mateo. ¿Cómo estás?'),
    ('―Solo media hora ―respondió Mateo―. Ayer encontré una carta.', 'Solo media hora, respondió Mateo. Ayer encontré una carta.'),
    ('—Traeré el manual teórico-práctico de 1894–1912 —explicó María.', 'Traeré el manual teórico-práctico de 1894–1912, explicó María.'),
    ('Su abuelo —un hombre callado— guardaba los mapas.', 'Su abuelo, un hombre callado, guardaba los mapas.'),
    ('Su abuelo —un hombre callado—.', 'Su abuelo, un hombre callado.'),
    ('Ella gritó: —¡A babor!', 'Ella gritó: ¡A babor!'),
    # Must NOT mangle regular compound hyphens, numeric ranges, negative numbers, or English dashes:
    ('El manual teórico-práctico sigue vigente.', 'El manual teórico-práctico sigue vigente.'),
    ('For twenty-eight years he kept the ninety-six steps clean.', 'For twenty-eight years he kept the ninety-six steps clean.'),
    ('The lighthouse—built in 1874—still stood.', 'The lighthouse—built in 1874—still stood.'),
    ('Wait—what did you say?', 'Wait—what did you say?'),
    ('The ship — a battered trawler — docked at dawn.', 'The ship — a battered trawler — docked at dawn.'),
    ('The ship – a battered trawler – docked at dawn.', 'The ship – a battered trawler – docked at dawn.'),
    ('Chapter 1 – Introduction', 'Chapter 1 – Introduction'),
    ('Between 1894–1912 the temperature hit –5 degrees.', 'Between 1894–1912 the temperature hit –5 degrees.'),
])
def test_normalize_spanish_dialogue_boundaries_and_preserves_non_dialogue(raw, expected):
    out = normalize_spanish_dialogue(raw)
    assert out == expected
    # Idempotent when applied twice
    assert normalize_spanish_dialogue(out) == expected


def test_heading_terminal_punctuation_and_clean_chapter_metadata(tmp_path):
    files = {
        'META-INF/container.xml': '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>',
        'book.opf': '''<package xmlns="http://www.idpf.org/opf" version="3.0">
          <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
            <dc:title>Biblioteca</dc:title>
            <dc:language>es</dc:language>
          </metadata>
          <manifest>
            <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
            <item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine><itemref idref="c1"/><itemref idref="c2"/></spine>
        </package>''',
        'c1.xhtml': '''<html><body>
          <h1>La biblioteca</h1>
          <p>Primera parte</p>
          <p>—Hola —dijo Juan—. ¿Cómo estás?</p>
          <p>En la noche oscura,</p>
          <p>* * *</p>
        </body></html>''',
        'c2.xhtml': '''<html><body>
          <h1>¿Quién llama?</h1>
          <h2>Prólogo (1920)</h2>
          <p>Todo estaba en silencio.</p>
        </body></html>''',
    }
    metadata, passages = extract_book(archive(tmp_path, files))
    # Raw clean chapter metadata without injected trailing periods
    assert [c['title'] for c in metadata['chapters']] == ['La biblioteca', '¿Quién llama?']
    # TTS passages receive terminal periods on bare headings & short heading-like blocks, not on commas/dividers
    assert [p['text'] for p in passages] == [
        'La biblioteca.',
        'Primera parte.',
        'Hola, dijo Juan. ¿Cómo estás?',
        'En la noche oscura,',
        '* * *',
        '¿Quién llama?',
        'Prólogo (1920).',
        'Todo estaba en silencio.',
    ]
    # Stripping brackets from a heading keeps terminal punctuation
    _, filtered = filter_passages(metadata, passages, selected_chapters=[1], skip_brackets=True)
    assert [p['text'] for p in filtered] == ['¿Quién llama?', 'Prólogo.', 'Todo estaba en silencio.']


def test_english_book_keeps_parenthetical_dashes_untouched(tmp_path):
    files = {
        'META-INF/container.xml': '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>',
        'book.opf': '''<package xmlns="http://www.idpf.org/opf" version="3.0">
          <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
            <dc:title>English Novel</dc:title>
            <dc:language>en-GB</dc:language>
          </metadata>
          <manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/></manifest>
          <spine><itemref idref="c1"/></spine>
        </package>''',
        'c1.xhtml': '''<html><body>
          <h1>The Lighthouse</h1>
          <p>The lighthouse—built in 1874—still stood above the twenty-eight steps.</p>
          <p>The ship – a battered trawler – docked at dawn.</p>
        </body></html>''',
    }
    metadata, passages = extract_book(archive(tmp_path, files))
    assert metadata['chapters'][0]['title'] == 'The Lighthouse'
    assert [p['text'] for p in passages] == [
        'The Lighthouse.',
        'The lighthouse—built in 1874—still stood above the twenty-eight steps.',
        'The ship – a battered trawler – docked at dawn.',
    ]
    assert ensure_heading_punctuation('Capítulo I.') == 'Capítulo I.'
    assert ensure_heading_punctuation('Prólogo:') == 'Prólogo:'
    assert ensure_heading_punctuation('¡Fuego!') == '¡Fuego!'
    assert ensure_heading_punctuation('Continuará…') == 'Continuará…'


@pytest.mark.parametrize('raw,lang,is_heading,expected', [
    # Spanish bare Roman numerals (e.g. Bécquer's Leyendas 1871 Wikisource sections)
    ('I', 'es', False, 'Uno.'),
    ('II', 'es', False, 'Dos.'),
    ('III', 'es', True, 'Tres.'),
    ('IV', 'es', True, 'Cuatro.'),
    ('XII', 'es', True, 'Doce.'),
    ('XXIV', 'es', True, 'Veinticuatro.'),
    ('I.', 'es', True, 'Uno.'),
    ('— II —', 'es', True, 'Dos.'),
    ('· III ·', 'es', False, 'Tres.'),
    ('§ IV', 'es', False, 'Cuatro.'),
    # Spanish explicit keywords, abbreviations, ordinals, and subtitles
    ('Capítulo I', 'es', True, 'Capítulo uno.'),
    ('Capítulo IV. La noche de difuntos', 'es', True, 'Capítulo cuatro. La noche de difuntos.'),
    ('CAPÍTULO IV. LA NOCHE DE DIFUNTOS', 'es', True, 'Capítulo cuatro. La noche de difuntos.'),
    ('Parte II — En el palacio', 'es', True, 'Parte dos. En el palacio.'),
    ('Libro III: Toledo', 'es', True, 'Libro tres: Toledo.'),
    ('Cap. IV', 'es', False, 'Capítulo cuatro.'),
    ('Vol. II', 'es', False, 'Volumen dos.'),
    ('Núm. III', 'es', True, 'Número tres.'),
    ('Capítulo 1.º', 'es', True, 'Capítulo primero.'),
    ('2.ª parte', 'es', False, 'Segunda parte.'),
    ('1.er acto', 'es', False, 'Primer acto.'),
    ('I. El monte de las ánimas', 'es', True, 'Uno. El monte de las ánimas.'),
    ('IV — La catedral', 'es', True, 'Cuatro. La catedral.'),
    ('— Capítulo III —', 'es', False, 'Capítulo tres.'),
    # Spanish ALL-CAPS headings -> sentence case without mangling valid non-initial Roman numerals or words
    ('EL MONTE DE LAS ÁNIMAS', 'es', True, 'El monte de las ánimas.'),
    ('LOS OJOS VERDES', 'es', True, 'Los ojos verdes.'),
    ('LA AJORCA DE ORO', 'es', True, 'La ajorca de oro.'),
    ('PRÓLOGO', 'es', True, 'Prólogo.'),
    ('MI VIDA', 'es', True, 'Mi vida.'),
    ('VI LA LUZ', 'es', True, 'Vi la luz.'),
    ('FELIPE II', 'es', True, 'Felipe II.'),
    ('EL SIGLO XIX', 'es', True, 'El siglo XIX.'),
    # Bare legend/story titles stay faithful (never invent "Capítulo 1")
    ('El monte de las ánimas', 'es', True, 'El monte de las ánimas.'),
    ('Los ojos verdes', 'es', True, 'Los ojos verdes.'),
    # English headings (language-aware, does not break English books)
    ('I', 'en', True, 'One.'),
    ('IV', 'en', False, 'Four.'),
    ('Chapter I', 'en', True, 'Chapter one.'),
    ('Chapter IV — The Storm', 'en', True, 'Chapter four. The Storm.'),
    ('Ch. XII', 'en', False, 'Chapter twelve.'),
    ('CHAPTER II. THE RETURN', 'en', True, 'Chapter two. The return.'),
    ('THE CANTERVILLE GHOST', 'en', True, 'The canterville ghost.'),
    ('WHY I WROTE THIS', 'en', True, 'Why I wrote this.'),
    ('HENRY VIII', 'en', True, 'Henry VIII.'),
    ('The Gift of the Magi', 'en', True, 'The Gift of the Magi.'),
    # Body prose and dialogue must NOT be altered as headings
    ('Felipe II reinó en España.', 'es', False, 'Felipe II reinó en España.'),
    ('El siglo XIX fue turbulento.', 'es', False, 'El siglo XIX fue turbulento.'),
    ('Parte de la tripulación se quedó atrás.', 'es', False, 'Parte de la tripulación se quedó atrás.'),
    ('I am here.', 'en', False, 'I am here.'),
    ('—Hola —dijo Juan—.', 'es', False, 'Hola, dijo Juan.'),
])
def test_prepare_tts_text_heading_normalization_es_and_en(raw, lang, is_heading, expected):
    out = prepare_tts_text(raw, language=lang, is_heading=is_heading)
    assert out == expected
    # Must be idempotent when called again (e.g. extract_book -> rechunk_passages)
    assert prepare_tts_text(out, language=lang, is_heading=is_heading) == expected


def test_extract_book_detects_wikisource_div_titles_and_roman_sections(tmp_path):
    files = {
        'META-INF/container.xml': '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>',
        'book.opf': '''<package xmlns="http://www.idpf.org/opf" version="3.0">
          <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
            <dc:title>Leyendas</dc:title>
            <dc:creator>Gustavo Adolfo Bécquer</dc:creator>
            <dc:language>es</dc:language>
          </metadata>
          <manifest>
            <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
            <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine><itemref idref="c1"/></spine>
        </package>''',
        'nav.xhtml': '<html xmlns:epub="http://www.idpf.org/ops"><body><nav epub:type="toc"><ol><li><a href="c1.xhtml">El monte de las ánimas</a></li></ol></nav></body></html>',
        'c1.xhtml': '''<html><body>
          <div>EL MONTE DE LAS ÁNIMAS</div>
          <p>La noche de difuntos me despertó el doble de las campanas.</p>
          <div><b>I</b></div>
          <p>—Atad los perros.</p>
          <div><b>II</b></div>
          <p>Los servidores acababan de levantar los manteles.</p>
        </body></html>''',
    }
    metadata, passages = extract_book(archive(tmp_path, files))
    assert metadata['chapters'][0]['title'] == 'El monte de las ánimas'
    assert [(p['text'], bool(p.get('is_heading'))) for p in passages] == [
        ('El monte de las ánimas.', True),
        ('La noche de difuntos me despertó el doble de las campanas.', False),
        ('Uno.', True),
        ('Atad los perros.', False),
        ('Dos.', True),
        ('Los servidores acababan de levantar los manteles.', False),
    ]


def test_unspecified_language_preserves_roman_for_later_voice_language():
    # When EPUB metadata omits <dc:language>, ALL-CAPS heading keeps uppercase Roman numeral
    # so rechunk_passages can expand it using the selected voice language.
    stage1 = normalize_heading_text('CAPÍTULO IV', language='', is_heading=True)
    assert stage1 == 'Capítulo IV'
    assert prepare_tts_text(stage1, language='es', is_heading=True) == 'Capítulo cuatro.'
    assert not is_structural_heading('D.')
    assert not is_structural_heading('1871')
    assert not is_structural_heading('Parte de la tripulación se quedó atrás.')
    assert is_structural_heading('IV')
    assert is_structural_heading('— II —')
    assert is_structural_heading('Primera parte')


