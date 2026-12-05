import array
import functools
import hashlib
import io
import json
import math
import re
import subprocess
import wave
import zipfile
from pathlib import Path

import pytest

from zonos3_audiobook import audio, cli, engine, m4b, text


def wav44(seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b'\0\0' * round(44100 * seconds))
    return buf.getvalue()


def pcm_tone(seconds: float, amp: float, freq: float = 320.0, sr: int = 44100) -> bytes:
    n = round(sr * seconds)
    samples = array.array(
        'h',
        (max(-32767, min(32767, round(amp * 32767.0 * math.sin(2.0 * math.pi * freq * i / sr)))) for i in range(n)),
    )
    return samples.tobytes()


def wav_from_pcm(pcm: bytes, sr: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm)
    return buf.getvalue()


def measure_ebur128(path: Path) -> tuple[float, float]:
    out = subprocess.run(
        ['ffmpeg', '-hide_banner', '-i', str(path), '-af', 'ebur128=peak=true:framelog=quiet', '-f', 'null', '-'],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    i_lufs = float(re.findall(r'\bI:\s+([-\d.]+)\s+LUFS', out)[-1])
    tp_dbfs = float(re.findall(r'\bPeak:\s+([-\d.]+)\s+dBFS', out)[-1])
    return i_lufs, tp_dbfs


def test_rechunk_passages_splits_long_paragraphs_at_sentence_boundaries():
    long_p = 'Esta es una frase bastante larga para comprobar el troceado. ' * 15
    raw = [{'text': long_p.strip(), 'chapter': 0, 'pause_ms': 650}]
    chunks = text.rechunk_passages(raw, max_chars=250)
    assert len(chunks) == 15
    assert all(len(c['text']) <= 250 for c in chunks)
    assert chunks[-1]['pause_ms'] == text.PARAGRAPH_PAUSE_MS
    assert all(c['pause_ms'] == text.SENTENCE_PAUSE_MS for c in chunks[:-1])
    assert ' '.join(c['text'] for c in chunks) == long_p.strip()


def test_rechunk_sentence_pauses_headings_abbreviations_dialogue_and_scene_breaks():
    raw = [
        {'text': 'Capítulo I. El manuscrito de la torre', 'chapter': 0, 'pause_ms': 650, 'is_heading': True},
        {
            'text': (
                'El Dr. García y J. K. Rowling caminaron hasta el observatorio antiguo. '
                '¿De verdad piensas subir otra vez con este frío? le preguntó su sobrina Clara desde la puerta. '
                '¡Qué locura tan hermosa! '
                'Aquel cuaderno contenía mapas detallados del puerto viejo y sus callejones.'
            ),
            'chapter': 0,
            'pause_ms': 650,
        },
        {'text': '* * *', 'chapter': 0, 'pause_ms': 650},
        {'text': 'Sí. Claro. Todo estaba en completo silencio cuando abrieron la puerta.', 'chapter': 0, 'pause_ms': 1200},
    ]
    chunks = text.rechunk_passages(raw, language='es')
    # Heading kept whole with Roman numeral expanded and generous heading pause
    assert chunks[0]['text'] == 'Capítulo uno. El manuscrito de la torre.'
    assert chunks[0]['pause_ms'] == text.HEADING_PAUSE_MS
    # Dr. and J. K. never split; '? le preguntó' lowercase tag stays attached to question
    assert chunks[1]['text'] == 'El Dr. García y J. K. Rowling caminaron hasta el observatorio antiguo.'
    assert chunks[1]['pause_ms'] == text.SENTENCE_PAUSE_MS
    assert chunks[2]['text'] == '¿De verdad piensas subir otra vez con este frío? le preguntó su sobrina Clara desde la puerta.'
    assert chunks[2]['pause_ms'] == text.SENTENCE_PAUSE_MS
    # Tiny exclamation (<45 chars) stays cleanly attached to its neighbor instead of isolated 3-word utterance
    assert chunks[3]['text'].startswith('¡Qué locura tan hermosa! Aquel cuaderno')
    # Scene break '* * *' folded into long silence pause on preceding chunk, not spoken by TTS
    assert not any('*' in c['text'] for c in chunks)
    assert chunks[3]['pause_ms'] == text.SCENE_BREAK_PAUSE_MS
    # Tiny 'Sí.' / 'Claro.' stay paired with the following sentence; chapter end gets full chapter pause
    assert chunks[4]['text'] == 'Sí. Claro. Todo estaba en completo silencio cuando abrieron la puerta.'
    assert chunks[4]['pause_ms'] == text.CHAPTER_PAUSE_MS


def test_rechunk_expressive_sentence_pause_and_typography_cleanup():
    raw = [
        {
            'text': (
                '¿Había alguien escondido detrás de aquellas columnas de piedra antigua ? '
                'Nadie respondió . . . . '
                'Solo el viento continuaba soplando suavemente contra los ventanales altos.'
            ),
            'chapter': 0,
            'pause_ms': 650,
        },
    ]
    chunks = text.rechunk_passages(raw, language='es')
    assert chunks[0]['text'] == '¿Había alguien escondido detrás de aquellas columnas de piedra antigua?'
    assert chunks[0]['pause_ms'] == text.EXPRESSIVE_SENTENCE_PAUSE_MS
    assert '…' in chunks[1]['text']
    assert '....' not in chunks[1]['text']
    assert chunks[-1]['pause_ms'] == text.PARAGRAPH_PAUSE_MS


def test_synthesize_book_parallel_resume_and_44khz_m4b(tmp_path):
    epub = _zip_fixture_epub(tmp_path)
    calls = []

    class FakeBatchEngine:
        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, master_gain_db=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for item in items:
                calls.append(item['text'])
                data = wav44(max(0.6, len(item['text']) / 15.0))
                (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': audio.wav_frames(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                    })
            return {'event': 'done', 'stopped': False}

    work = tmp_path / 'work'
    res = engine.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=FakeBatchEngine())
    assert not res['stopped']
    assert res['total_chunks'] >= 6
    m4b_path = work / 'audiobook.m4b'
    assert m4b_path.is_file()
    info = json.loads(
        subprocess.check_output(
            ['ffprobe', '-v', 'error', '-show_chapters', '-show_format', '-of', 'json', str(m4b_path)]
        )
    )
    assert len(info['chapters']) == 2
    assert float(info['format']['duration']) == pytest.approx(res['audio_seconds'], abs=1.0)
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(m4b_path), '-f', 'null', '-'], check=True)

    # Corrupt 1 chunk and resume: only 1 chunk should regenerate
    calls.clear()
    (work / 'chunks/000001.wav').write_bytes(b'corrupt')
    res2 = engine.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=FakeBatchEngine())
    assert len(calls) == 1
    assert res2['resumed_chunks'] == res['total_chunks'] - 1

    # Fully resumed book: nothing to synthesize, every chunk is encoded at the end.
    calls.clear()
    (work / 'audiobook.m4b').unlink()
    res3 = engine.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=FakeBatchEngine())
    assert calls == []
    assert res3['resumed_chunks'] == res['total_chunks']
    assert res3['encode']['pipelined'] is False
    assert res3['audio_seconds'] == pytest.approx(res['audio_seconds'], abs=1e-3)
    assert (work / 'audiobook.m4b').is_file()


def test_cover_art_real_chapter_titles_and_bracket_stripping_in_m4b(tmp_path):
    # Generate a tiny valid PNG cover using ffmpeg
    cover_png = tmp_path / 'cover.png'
    subprocess.run(
        ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=navy:s=64x64:d=0.1', '-frames:v', '1', str(cover_png)],
        check=True,
    )
    epub = tmp_path / 'rich.epub'
    with zipfile.ZipFile(epub, 'w') as z:
        z.writestr('META-INF/container.xml', '<container><rootfiles><rootfile full-path="content.opf"/></rootfiles></container>')
        z.writestr(
            'content.opf',
            '''<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
            <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:title>Mi Novela</dc:title>
              <dc:creator>Autor Ejemplo</dc:creator>
              <dc:language>es-ES</dc:language>
            </metadata>
            <manifest>
              <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
              <item id="cov" href="cover.png" media-type="image/png" properties="cover-image"/>
              <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
              <item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>
            </manifest>
            <spine><itemref idref="c1"/><itemref idref="c2"/></spine>
            </package>''',
        )
        z.writestr(
            'nav.xhtml',
            '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><ol><li><a href="c1.xhtml">Prólogo</a></li><li><a href="c2.xhtml">El viaje</a></li></ol></nav></body></html>',
        )
        z.writestr('cover.png', cover_png.read_bytes())
        z.writestr('c1.xhtml', '<html><body><h1>Prólogo</h1><p>Texto introductorio (nota al pie) [1].</p></body></html>')
        z.writestr('c2.xhtml', '<html><body><h1>El viaje</h1><p>Segundo capítulo sin paréntesis (omitir esto) aquí.</p></body></html>')

    seen = []

    class FakeBatchEngine:
        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, master_gain_db=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(items, key=lambda it: it['index']):
                seen.append(item['text'])
                data = wav44(max(0.6, len(item['text']) / 15.0))
                (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': audio.wav_frames(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                    })
            return {'event': 'done', 'stopped': False}

    work = tmp_path / 'work'
    engine.synthesize_book(
        epub,
        work,
        {'id': 'es-custom', 'language': 'es', 'voice_stem': 'Custom/es'},
        batch_engine=FakeBatchEngine(),
        selected_chapters=[1],
        skip_brackets=True,
    )
    assert all('(omitir esto)' not in s for s in seen)
    info = json.loads(
        subprocess.check_output(
            ['ffprobe', '-v', 'error', '-show_chapters', '-show_streams', '-show_format', '-of', 'json', str(work / 'audiobook.m4b')]
        )
    )
    assert info['format']['tags'].get('artist') == 'Autor Ejemplo'
    assert [c['tags']['title'] for c in info['chapters']] == ['El viaje']
    assert seen[0] == 'El viaje.'
    assert any(s.get('disposition', {}).get('attached_pic') == 1 for s in info['streams'])


def test_rechunk_internal_section_headings_get_pre_and_post_pauses():
    raw = [
        {'text': 'EL MONTE DE LAS ÁNIMAS', 'chapter': 0, 'pause_ms': 650, 'is_heading': True},
        {'text': 'Sea de ello lo que quiera, ahí va, como el caballo de copas.', 'chapter': 0, 'pause_ms': 650},
        {'text': 'I', 'chapter': 0, 'pause_ms': 650},
        {'text': 'Atad los perros.', 'chapter': 0, 'pause_ms': 650},
        {'text': 'II', 'chapter': 0, 'pause_ms': 650},
        {'text': 'Los servidores acababan de levantar los manteles.', 'chapter': 0, 'pause_ms': 1200},
        {'text': 'LA AJORCA DE ORO', 'chapter': 1, 'pause_ms': 650, 'is_heading': True},
        {'text': 'I', 'chapter': 1, 'pause_ms': 650},
        {'text': 'Ella era hermosa.', 'chapter': 1, 'pause_ms': 1200},
    ]
    chunks = text.rechunk_passages(raw, language='es')
    assert [c['text'] for c in chunks] == [
        'El monte de las ánimas.',
        'Sea de ello lo que quiera, ahí va, como el caballo de copas.',
        'Uno.',
        'Atad los perros.',
        'Dos.',
        'Los servidores acababan de levantar los manteles.',
        'La ajorca de oro.',
        'Uno.',
        'Ella era hermosa.',
    ]
    # Opening title gets heading pause
    assert chunks[0]['pause_ms'] == text.HEADING_PAUSE_MS
    # Prose right before internal section headings gets pre-heading pause
    assert chunks[1]['pause_ms'] == text.PRE_HEADING_PAUSE_MS
    assert chunks[2]['pause_ms'] == text.HEADING_PAUSE_MS
    assert chunks[3]['pause_ms'] == text.PRE_HEADING_PAUSE_MS
    assert chunks[4]['pause_ms'] == text.HEADING_PAUSE_MS
    # Chapter end gets full chapter pause
    assert chunks[5]['pause_ms'] == text.CHAPTER_PAUSE_MS
    # Consecutive headings (title + section I) do not inflate the first heading pause
    assert chunks[6]['pause_ms'] == text.HEADING_PAUSE_MS
    assert chunks[7]['pause_ms'] == text.HEADING_PAUSE_MS


def test_synthesize_book_with_batch_engine_and_async_checkpoint(tmp_path):
    fixture = Path(__file__).parent / 'fixtures/epub3-book'
    epub = tmp_path / 'book.epub'
    with zipfile.ZipFile(epub, 'w') as archive:
        for path in fixture.rglob('*'):
            if path.is_file():
                archive.write(path, str(path.relative_to(fixture)))

    import hashlib

    class FakeBatchEngine:
        def __init__(self):
            self.seen = []

        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, master_gain_db=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            total_s = 0.0
            for item in items:
                self.seen.append(item['text'])
                dur = max(0.6, len(item['text']) / 15.0)
                data = wav44(dur)
                out_file = chunks_dir / f"{item['index']:06d}.wav"
                out_file.write_bytes(data)
                frames = audio.wav_frames(data)
                total_s += frames / audio.SAMPLE_RATE
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': frames,
                        'sha256': hashlib.sha256(data).hexdigest(),
                        'audio_s': round(frames / audio.SAMPLE_RATE, 3),
                    })
            return {'event': 'done', 'stopped': False, 'boot_s': 1.2, 'synth_s': 0.5, 'audio_s': total_s}

    saved = []
    work = tmp_path / 'work'
    eng = FakeBatchEngine()
    res = engine.synthesize_book(
        epub,
        work,
        'zonos3-rupert-en',
        batch_engine=eng,
        on_chunk_saved=lambda idx, p: saved.append((idx, p.name)),
    )
    assert not res['stopped']
    assert res['engine']['boot_s'] == 1.2
    assert len(saved) == res['total_chunks']
    assert [c['title'] for c in res['chapters']] == ['The First Chapter', 'The Second Chapter']
    assert (work / 'audiobook.m4b').is_file()
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(work / 'audiobook.m4b'), '-f', 'null', '-'], check=True)


def _encode_book(work: Path, passages, **kwargs) -> tuple[float, list[dict]]:
    """Encode a book whose chunks are all on disk already; returns (duration, chapter marks)."""
    enc = m4b.M4BSegmentEncoder(work, passages, 'ffmpeg', 'ffprobe', **kwargs)
    enc.synthesis_done()
    enc.start(range(len(passages)))
    chapters: list[dict] = []
    return enc.finish(out_chapters=chapters), chapters


def test_parallel_segmented_m4b_preserves_loudness_mastering_and_chapters(tmp_path):
    sr = audio.SAMPLE_RATE
    lead = b'\0\0' * int(sr * 0.15)
    trail = b'\0\0' * int(sr * 0.15)
    quiet_pcm = lead + pcm_tone(1.2, amp=0.032, freq=260.0) + trail
    wav_bytes = wav_from_pcm(quiet_pcm, sr=sr)

    work = tmp_path / 'work_parallel'
    (work / 'chunks').mkdir(parents=True)
    passages = []
    for idx in range(12):
        (work / 'chunks' / f'{idx:06d}.wav').write_bytes(wav_bytes)
        passages.append({'text': f'Párrafo {idx}.', 'chapter': idx // 4, 'pause_ms': 400})

    dur, chapters_out = _encode_book(work, passages, title='Libro Paralelo', chapter_titles=['Uno', 'Dos', 'Tres'],
                                     workers=3)
    m4b_path = work / 'audiobook.m4b'
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(m4b_path), '-f', 'null', '-'], check=True)
    m4b_i, m4b_tp = measure_ebur128(m4b_path)
    assert -19.5 <= m4b_i <= -16.5, f'parallel m4b loudness {m4b_i} out of target range'
    assert m4b_tp <= -1.5, f'parallel m4b peak {m4b_tp} too high'
    assert [c['title'] for c in chapters_out] == ['Uno', 'Dos', 'Tres']
    info = json.loads(
        subprocess.check_output(['ffprobe', '-v', 'error', '-show_chapters', '-show_format', '-of', 'json', str(m4b_path)])
    )
    assert [c['tags']['title'] for c in info['chapters']] == ['Uno', 'Dos', 'Tres']
    assert float(info['format']['duration']) == pytest.approx(dur, abs=0.5)


def test_chunk_edge_trimming_cosine_fades_and_trailing_breath_cleanup():
    sr = audio.SAMPLE_RATE
    # 250 ms dead leading silence + 1.0s active speech (-18 dB) + 100ms soft final /s/ consonant (-34 dB)
    # + 250ms silence gap + 150ms detached low-level trailing breath (-32 dB) + 200ms trailing dead silence
    lead_sil = b'\0\0' * int(sr * 0.25)
    speech = pcm_tone(1.0, amp=0.14, freq=300.0)
    soft_consonant = pcm_tone(0.10, amp=0.025, freq=4200.0)
    gap_sil = b'\0\0' * int(sr * 0.25)
    breath = pcm_tone(0.15, amp=0.022, freq=1800.0)
    trail_sil = b'\0\0' * int(sr * 0.20)
    pcm = lead_sil + speech + soft_consonant + gap_sil + breath + trail_sil

    sf, ef = audio.analyze_chunk_edges(pcm, sample_rate=sr)
    # Leading dead silence (~250ms) should be trimmed while keeping ~25ms pad
    assert 0.18 * sr <= sf <= 0.26 * sr
    # Soft final consonant (ends at 1.35s) must be preserved, while detached trailing breath (1.60s-1.75s) is removed
    assert 1.33 * sr <= ef <= 1.48 * sr

    processed = audio.process_chunk_pcm(pcm, sample_rate=sr, fade_ms=18.0)
    samples = array.array('h')
    samples.frombytes(processed)
    # Cosine fade-in and fade-out hit exact zero at both chunk boundaries
    assert samples[0] == 0
    assert samples[-1] == 0

    # A real spoken final word after a 250ms pause (at full speech level) must NOT be trimmed
    spoken_tail = pcm_tone(0.18, amp=0.13, freq=320.0)
    pcm_with_word = lead_sil + speech + gap_sil + spoken_tail + trail_sil
    _, ef_word = audio.analyze_chunk_edges(pcm_with_word, sample_rate=sr)
    assert ef_word >= int(1.65 * sr)

    # Pure digital silence is kept untouched
    pure_sil = b'\0\0' * sr
    assert audio.analyze_chunk_edges(pure_sil, sample_rate=sr) == (0, sr)


def test_loudness_mastering_normalizes_quiet_and_loud_voices_for_mp3_and_m4b(tmp_path):
    sr = audio.SAMPLE_RATE
    lead = b'\0\0' * int(sr * 0.20)
    trail = b'\0\0' * int(sr * 0.15)
    # Quiet voice (~ -31 LUFS, like Savannah) and loud voice (~ -11 LUFS)
    quiet_pcm = lead + pcm_tone(2.5, amp=0.032, freq=260.0) + trail
    loud_pcm = lead + pcm_tone(2.5, amp=0.38, freq=260.0) + trail

    for label, pcm in [('quiet', quiet_pcm), ('loud', loud_pcm)]:
        # 1) Voice preview MP3 mastering
        mp3_path = tmp_path / f'{label}.mp3'
        audio.encode_mastered_mp3(pcm, mp3_path, 'ffmpeg')
        mp3_i, mp3_tp = measure_ebur128(mp3_path)
        assert -19.5 <= mp3_i <= -16.5, f'{label} mp3 loudness {mp3_i} out of target range'
        assert mp3_tp <= -1.5, f'{label} mp3 peak {mp3_tp} too high'

        # 2) Full M4B mastering + trimmed chapter timing
        work = tmp_path / f'work_{label}'
        (work / 'chunks').mkdir(parents=True)
        wav_bytes = wav_from_pcm(pcm, sr=sr)
        (work / 'chunks' / '000000.wav').write_bytes(wav_bytes)
        (work / 'chunks' / '000001.wav').write_bytes(wav_bytes)
        passages = [
            {'text': 'Capítulo uno.', 'chapter': 0, 'pause_ms': 600},
            {'text': 'Capítulo dos.', 'chapter': 1, 'pause_ms': 600},
        ]
        dur, _ = _encode_book(work, passages, title='Test Book', chapter_titles=['Uno', 'Dos'])
        m4b_path = work / 'audiobook.m4b'
        m4b_i, m4b_tp = measure_ebur128(m4b_path)
        assert -19.5 <= m4b_i <= -16.5, f'{label} m4b loudness {m4b_i} out of target range'
        assert m4b_tp <= -1.5, f'{label} m4b peak {m4b_tp} too high'
        info = json.loads(
            subprocess.check_output(['ffprobe', '-v', 'error', '-show_chapters', '-show_format', '-of', 'json', str(m4b_path)])
        )
        assert [c['tags']['title'] for c in info['chapters']] == ['Uno', 'Dos']
        assert float(info['format']['duration']) == pytest.approx(dur, abs=0.5)
        # Duration reflects trimmed leading/trailing silence (raw 2*(2.85+0.6)=6.90s -> trimmed ~6.35s)
        assert dur < 6.70


def test_rechunk_normalizes_mistagged_spanish_epub_when_using_spanish_voice(tmp_path):
    epub = tmp_path / 'mistagged_es.epub'
    with zipfile.ZipFile(epub, 'w') as z:
        z.writestr('META-INF/container.xml', '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        z.writestr(
            'book.opf',
            '''<package xmlns="http://www.idpf.org/opf" version="3.0">
            <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:title>La Biblioteca</dc:title>
              <dc:language>en</dc:language>
            </metadata>
            <manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/></manifest>
            <spine><itemref idref="c1"/></spine>
            </package>''',
        )
        z.writestr(
            'c1.xhtml',
            '<html><body><h1>La biblioteca</h1><p>—Hola —dijo Juan—. ¿Cómo estás?</p></body></html>',
        )

    seen = []

    class FakeBatchEngine:
        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, master_gain_db=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(items, key=lambda it: it['index']):
                seen.append(item['text'])
                data = wav44(max(0.6, len(item['text']) / 15.0))
                (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': audio.wav_frames(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                    })
            return {'event': 'done', 'stopped': False}

    work = tmp_path / 'work'
    engine.synthesize_book(
        epub,
        work,
        {'id': 'es-custom', 'language': 'es', 'voice_stem': 'Custom/es'},
        batch_engine=FakeBatchEngine(),
    )
    assert seen == ['La biblioteca.', 'Hola, dijo Juan. ¿Cómo estás?']
    info = json.loads(
        subprocess.check_output(['ffprobe', '-v', 'error', '-show_chapters', '-of', 'json', str(work / 'audiobook.m4b')])
    )
    assert [c['tags']['title'] for c in info['chapters']] == ['La biblioteca']




def _write_tone_book(work: Path, n: int, *, chapter_every: int, amp: float = 0.2):
    """Chunks of 0.2 s silence + 0.5 s tone + 0.2 s silence; returns passages."""
    sr = audio.SAMPLE_RATE
    (work / 'chunks').mkdir(parents=True, exist_ok=True)
    pad = b'\0\0' * int(sr * 0.2)
    passages = []
    for idx in range(n):
        tone = pcm_tone(0.5, amp=amp, freq=300.0 + 7 * idx)
        (work / 'chunks' / f'{idx:06d}.wav').write_bytes(wav_from_pcm(pad + tone + pad, sr=sr))
        passages.append({'text': f'Frase número {idx} del libro.' * 3, 'chapter': idx // chapter_every,
                         'pause_ms': 950 if idx % 2 else 580})
    return passages


def _decode_mono(path: Path) -> array.array:
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 's16le', '-ac', '1', '-ar', '44100', '-'])
    samples = array.array('h')
    samples.frombytes(pcm)
    return samples


def test_segmented_m4b_is_frame_exact_and_chapter_marks_hit_speech_onsets(tmp_path):
    sr = audio.SAMPLE_RATE
    work = tmp_path / 'exact'
    passages = _write_tone_book(work, 30, chapter_every=6)
    segments = m4b.plan_encode_segments(passages, target_chars=150)
    assert len(segments) >= 8, 'test must exercise many segment joins'
    enc = m4b.M4BSegmentEncoder(work, passages, 'ffmpeg', 'ffprobe', title='Exacto', segments=segments, workers=3)
    enc.synthesis_done()
    enc.start(range(len(passages)))
    chapters = []
    dur = enc.finish(out_chapters=chapters)

    m4b_path = work / 'audiobook.m4b'
    info = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-show_chapters', '-show_format', '-of', 'json', str(m4b_path)]))
    samples = _decode_mono(m4b_path)
    # Container duration, decoded sample count and planned timeline agree to the sample.
    assert float(info['format']['duration']) == pytest.approx(dur, abs=1e-3)
    assert len(samples) == round(dur * sr)
    assert len(info['chapters']) == 5
    for ch in info['chapters'][1:]:
        mark = round(float(ch['start_time']) * sr)
        onset = next(i for i in range(mark - sr // 2, len(samples)) if abs(samples[i]) > 1500)
        # Trimmed chunk keeps 25 ms of lead-in + an 18 ms fade: speech must start right after the mark.
        assert 0 <= (onset - mark) / sr <= 0.08, f'chapter mark {mark} vs onset {onset}'
    assert not (work / 'segments').exists()


def test_plan_synthesis_order_probes_first_book_order_segments_and_sorted_tail():
    passages = [{'text': 'x' * (40 + (i * 37) % 380), 'chapter': i // 50, 'pause_ms': 950} for i in range(600)]
    segments = m4b.plan_encode_segments(passages, target_chars=3000)
    pending = [i for i in range(600) if i % 7]  # some chunks already resumed
    probes = m4b.loudness_probe_indices(len(passages))
    order = m4b.plan_synthesis_order(passages, pending, segments, batch_size=8, probes=probes, tail_fraction=0.2)
    assert sorted(order) == sorted(pending)
    probe_pending = [i for i in probes if i in set(pending)]
    head = order[:len(probe_pending)]
    assert set(head) == set(probe_pending)
    assert [len(passages[i]['text']) for i in head] == sorted((len(passages[i]['text']) for i in head), reverse=True)
    seg_of = {i: k for k, seg in enumerate(segments) for i in seg}
    body = order[len(probe_pending):]
    # Find the merged tail group: the shortest suffix of whole trailing segments.
    first_tail_seg = min(
        t for t in range(len(segments) + 1)
        if all(seg_of[i] >= t for i in body[sum(1 for j in body if seg_of[j] < t):])
        and all(seg_of[j] < t for j in body[:sum(1 for j in body if seg_of[j] < t)])
        and [len(passages[i]['text']) for i in body if seg_of[i] >= t]
        == sorted((len(passages[i]['text']) for i in body if seg_of[i] >= t), reverse=True)
    )
    head_body = [i for i in body if seg_of[i] < first_tail_seg]
    tail = [i for i in body if seg_of[i] >= first_tail_seg]
    # Before the tail, segments complete strictly in book order (longest-first inside each).
    assert [seg_of[i] for i in head_body] == sorted(seg_of[i] for i in head_body)
    # The tail holds >= 20% of the remaining text, longest-first, so the GPU batch drains on short passages.
    rest_chars = sum(len(passages[i]['text']) for i in body)
    assert sum(len(passages[i]['text']) for i in tail) >= 0.2 * rest_chars
    assert len(head_body) > len(body) // 2


def _zip_fixture_epub(tmp_path: Path) -> Path:
    fixture = Path(__file__).parent / 'fixtures/epub3-book'
    epub = tmp_path / 'book.epub'
    with zipfile.ZipFile(epub, 'w') as archive:
        for path in fixture.rglob('*'):
            if path.is_file():
                archive.write(path, str(path.relative_to(fixture)))
    return epub


class _OrderedFakeEngine:
    """Emits chunks in manifest order with a small delay, like zonos3-batch."""

    batch_size = 4

    def __init__(self, delay_s=0.0, stop_after=None):
        self.delay_s = delay_s
        self.stop_after = stop_after
        self.items = []
        self.manifest = []
        self.master_gain_db = None

    def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, master_gain_db=None):
        import time as _t

        self.items = items
        self.manifest = [it['index'] for it in items]
        self.master_gain_db = master_gain_db
        chunks_dir.mkdir(parents=True, exist_ok=True)
        for n, item in enumerate(items):
            if self.stop_after is not None and n >= self.stop_after:
                return {'event': 'done', 'stopped': True}
            pcm = pcm_tone(max(0.8, len(item['text']) / 40.0), amp=0.1)
            data = wav_from_pcm(b'\0\0' * 4000 + pcm + b'\0\0' * 4000)
            (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
            on_chunk({'event': 'chunk', 'index': item['index'], 'frames': audio.wav_frames(data),
                      'sha256': hashlib.sha256(data).hexdigest()})
            _t.sleep(self.delay_s)
        return {'event': 'done', 'stopped': False, 'boot_s': 0.1, 'synth_s': 0.2}


@pytest.mark.parametrize('voice', ['zonos3-rupert-en', {'id': 'custom', 'language': 'en_gb', 'voice_codes': '/x.codes.npy'}])
def test_pipelined_encode_overlaps_synthesis_and_matches_book_layout(tmp_path, monkeypatch, voice):
    monkeypatch.setattr(m4b, 'plan_encode_segments', functools.partial(m4b.plan_encode_segments, target_chars=40))
    monkeypatch.setattr(m4b, 'LOUDNESS_SAMPLE_CHUNKS', 2)  # tiny fixture: gain known after two chunks
    epub = _zip_fixture_epub(tmp_path)
    eng = _OrderedFakeEngine(delay_s=0.15)
    res = engine.synthesize_book(epub, tmp_path / 'work', voice, batch_engine=eng)
    assert not res['stopped']
    # The manifest is the planned synthesis order, admitted by zonos3-batch as given.
    assert sorted(eng.manifest) == list(range(res['total_chunks']))
    assert all(set(item) == {'index', 'text', 'seed'} for item in eng.items)
    assert res['encode']['pipelined'] is True
    assert res['encode']['segments'] >= 2
    assert res['encode']['segments_encoded_during_synthesis'] >= 1
    assert [c['title'] for c in res['chapters']] == ['The First Chapter', 'The Second Chapter']
    m4b_path = tmp_path / 'work' / 'audiobook.m4b'
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(m4b_path), '-f', 'null', '-'], check=True)
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_format', '-of', 'json', str(m4b_path)]))
    assert float(info['format']['duration']) == pytest.approx(res['audio_seconds'], abs=1e-3)


def test_pipelined_encode_stops_cleanly_when_synthesis_is_paused(tmp_path):
    epub = _zip_fixture_epub(tmp_path)
    work = tmp_path / 'work'
    res = engine.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=_OrderedFakeEngine(stop_after=1))
    assert res['stopped']
    assert not (work / 'segments').exists()
    assert not (work / 'audiobook.m4b').exists()
    # Resuming finishes the book from the checkpointed chunk.
    res2 = engine.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=_OrderedFakeEngine())
    assert not res2['stopped'] and res2['resumed_chunks'] == 1
    assert (work / 'audiobook.m4b').is_file()


def test_resolve_voice_supports_ids_aliases_and_custom_dicts(tmp_path):
    assert list(engine.DEFAULT_VOICES) == ['zonos3-rupert-en', 'zonos3-savannah-en']
    assert engine.resolve_voice('rupert')['id'] == 'zonos3-rupert-en'
    assert engine.resolve_voice('savannah')['language'] == 'en_us'
    custom = {'id': 'my-clone', 'language': 'es', 'voice_codes': str(tmp_path / 'clone.codes.npy')}
    assert engine.resolve_voice(custom) == custom
    eng = engine.Zonos3BatchEngine(voices_dir=str(tmp_path / 'voices'))
    assert eng.voice_codes_path(custom) == str(tmp_path / 'clone.codes.npy')
    assert eng.voice_codes_path(engine.resolve_voice('rupert')) == str(
        tmp_path / 'voices' / 'English' / 'Rupert_en-British_M_1.codes.npy')


def test_cli_list_voices_and_output_path(tmp_path, monkeypatch, capsys):
    assert cli.main(['--list-voices']) == 0
    out = capsys.readouterr().out
    assert 'zonos3-rupert-en' in out
    assert 'zonos3-savannah-en' in out
    assert 'rodrigo' not in out.lower()

    epub = _zip_fixture_epub(tmp_path)
    out_m4b = tmp_path / 'nested' / 'custom_book.m4b'
    monkeypatch.setattr(cli, 'Zonos3BatchEngine', lambda **kwargs: _OrderedFakeEngine())
    assert cli.main([str(epub), '-o', str(out_m4b), '--voice', 'rupert', '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert out_m4b.is_file()
    assert payload['output_path'] == str(out_m4b.resolve())
    assert [c['title'] for c in payload['chapters']] == ['The First Chapter', 'The Second Chapter']


def test_resolve_voice_gain_db_uses_the_calibration_for_the_zac_decoder():
    rupert = engine.resolve_voice('rupert')
    assert engine.resolve_voice_gain_db(rupert, zac_path='/models/gguf/zac-keep2.gguf') == 8.0
    assert engine.resolve_voice_gain_db(rupert, zac_path='/models/gguf/zac.gguf') == 8.6
    assert engine.resolve_voice_gain_db(engine.resolve_voice('savannah'), zac_path='/models/gguf/zac.gguf') == 12.8
    assert engine.resolve_voice_gain_db({'id': 'custom', 'language': 'es', 'voice_codes': '/tmp/x.codes.npy'}) is None


def test_calibrated_voice_is_premastered_and_uncalibrated_voice_is_probed(tmp_path, monkeypatch):
    epub = _zip_fixture_epub(tmp_path)
    probe_calls = []
    real_measure = audio.measure_pcm_loudness

    def spy_measure(*args, **kwargs):
        probe_calls.append(1)
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(m4b, 'measure_pcm_loudness', spy_measure)

    # A calibrated catalog voice is mastered by zonos3-batch with its preset gain: no loudness probe.
    eng = _OrderedFakeEngine()
    res = engine.synthesize_book(epub, tmp_path / 'preset', 'zonos3-rupert-en', batch_engine=eng)
    assert eng.master_gain_db == 8.0
    assert probe_calls == []
    assert res['encode']['premastered'] is True
    assert res['encode']['gain_source'] == 'voice_preset'
    assert res['encode']['loudness_s'] == 0.0
    assert res['encode']['gain_ready_s'] == 0.0
    assert res['encode']['gain_db'] == 8.0

    # An uncalibrated voice gets raw chunks, the arrival-order ebur128 probe and FFmpeg mastering.
    custom_voice = {'id': 'custom', 'language': 'en_gb', 'voice_codes': str(tmp_path / 'c.codes.npy')}
    eng2 = _OrderedFakeEngine()
    res_probe = engine.synthesize_book(epub, tmp_path / 'probe', custom_voice, batch_engine=eng2)
    assert eng2.master_gain_db is None
    assert len(probe_calls) == 1
    assert res_probe['encode']['premastered'] is False
    assert res_probe['encode']['gain_source'] == 'ebur128_probe'
    assert 'in_lufs' in res_probe['encode']


def test_plan_synthesis_order_preserves_early_segments_at_batch_128_for_one_hour_book():
    # ~1-hour book (360 chunks, avg ~145 chars, max 420 chars) with B=128 and no loudness probes.
    passages = [{'text': 'x' * (45 + (i * 41) % 376 if i % 10 else 420), 'chapter': i // 60, 'pause_ms': 600} for i in range(360)]
    segments = m4b.plan_encode_segments(passages, target_chars=3000)
    assert len(segments) >= 15
    order = m4b.plan_synthesis_order(passages, list(range(len(passages))), segments, batch_size=128, probes=[])
    assert sorted(order) == list(range(len(passages)))
    # Segment 0 must finish strictly before the tail rather than collapsing the whole book into the tail.
    pos = {idx: p for p, idx in enumerate(order)}
    seg0_done = max(pos[i] for i in segments[0])
    assert seg0_done < len(passages) // 3


def _fake_fdkaac(tmp_path: Path) -> Path:
    """Stand-in for the `fdkaac` CLI: same flags, 2048-sample priming (1024 of silence + FFmpeg aac's own 1024)."""
    script = tmp_path / 'fake-fdkaac'
    script.write_text(
        '#!/usr/bin/env python3\n'
        'import subprocess, sys\n'
        'args = sys.argv[1:]\n'
        'assert args[:9] == ["--silent", "--raw", "--raw-channels", "1", "--raw-rate", "44100",'
        ' "--raw-format", "S16L", "-p"], args\n'
        'out = args[args.index("-o") + 1]\n'
        'assert args[-1] == "-" and ("-b" in args or "-m" in args)\n'
        'pcm = b"\\0\\0" * 1024 + sys.stdin.buffer.read()\n'
        'subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "44100", "-ac", "1", "-i", "pipe:0",'
        ' "-c:a", "aac", "-aac_coder", "fast", "-b:a", "96k", "-f", "adts", out], input=pcm, check=True)\n'
    )
    script.chmod(0o755)
    return script


@pytest.mark.parametrize('encoder', ['aac', 'fdkaac'])
def test_premastered_segments_stay_frame_exact_for_each_encoder_delay(tmp_path, monkeypatch, encoder):
    sr = audio.SAMPLE_RATE
    if encoder == 'fdkaac':
        monkeypatch.setenv('AUDIOBOOK_FDKAAC', str(_fake_fdkaac(tmp_path)))
    monkeypatch.setenv('AUDIOBOOK_AAC_ENCODER', encoder)
    work = tmp_path / 'pre'
    passages = _write_tone_book(work, 18, chapter_every=6, amp=0.3)
    segments = m4b.plan_encode_segments(passages, target_chars=150)
    enc = m4b.M4BSegmentEncoder(work, passages, 'ffmpeg', 'ffprobe', title='Pre', segments=segments, workers=3,
                               premastered_gain_db=8.0)
    assert enc.mastering_af == '' and enc.delay == m4b.AAC_ENCODER_DELAY[encoder]
    enc.synthesis_done()
    enc.start(range(len(passages)))
    chapters = []
    dur = enc.finish(out_chapters=chapters)
    assert enc.stats['premastered'] is True
    samples = _decode_mono(work / 'audiobook.m4b')
    assert len(samples) == round(dur * sr)
    # Premastered chunks are not re-gained: the 0.3-amplitude tones come out at ~0.3 (no +8 dB).
    assert 0.25 * 32767 < max(abs(v) for v in samples) < 0.36 * 32767
    for ch in chapters[1:]:
        mark = round(ch['start_s'] * sr)
        onset = next(i for i in range(mark - sr // 2, len(samples)) if abs(samples[i]) > 1500)
        assert 0 <= (onset - mark) / sr <= 0.08, f'{encoder}: chapter mark {mark} vs onset {onset}'


def test_aligned_segment_frames_reserves_the_encoder_delay():
    f = m4b.AAC_FRAME_SAMPLES
    for delay in (1024, 2048):
        for planned, pause in ((50_000, 100), (50_000, 30_000), (3 * f, 0)):
            budget = m4b.aligned_segment_frames(planned, pause, delay)
            assert budget % f == 0
            # All speech (planned - pause) fits in the encoded part (budget - delay).
            assert budget - delay >= planned - pause


def test_unknown_aac_encoder_is_rejected(monkeypatch):
    monkeypatch.setenv('AUDIOBOOK_AAC_ENCODER', 'lame')
    with pytest.raises(ValueError):
        m4b.aac_encoder_settings()


def test_batch_engine_command_line(tmp_path, monkeypatch):
    calls = {}

    class FakeProc:
        stdout = iter(['{"event":"done","stopped":false}\n'])

        def __init__(self, cmd, **kw):
            calls['cmd'] = cmd
            calls['manifest'] = json.loads(Path(cmd[cmd.index('--manifest') + 1]).read_text())

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(engine.subprocess, 'Popen', FakeProc)
    eng = engine.Zonos3BatchEngine(batch_bin='/bin/zb', model_path='m.gguf', zac_path='z.gguf', voices_dir='/v')
    items = [{'index': 3, 'text': 'b', 'seed': 7}, {'index': 1, 'text': 'a', 'seed': 9}]
    chunks = tmp_path / 'chunks'
    eng.synthesize_batch(items, chunks, voice=engine.resolve_voice('rupert'), master_gain_db=8.0)
    assert calls['cmd'] == [
        '/bin/zb', '--model', 'm.gguf', '--zac', 'z.gguf',
        '--manifest', str(tmp_path / 'batch_manifest.json'), '--out-dir', str(chunks),
        '--batch', '256', '--zac-threads', '2', '--max-frames', '1000',
        '--stop-file', str(tmp_path / 'batch.stop'),
        '--voice-codes', '/v/English/Rupert_en-British_M_1.codes.npy', '--language', 'en_gb',
        '--master-gain-db', '8.000', '--master-ceiling-dbtp', '-3.00',
    ]
    assert calls['manifest'] == items
    eng.synthesize_batch(items, chunks)
    assert '--master-gain-db' not in calls['cmd'] and '--voice-codes' not in calls['cmd']
