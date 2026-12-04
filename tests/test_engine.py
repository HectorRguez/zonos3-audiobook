import array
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

from zonos3_audiobook import cli, engine as zw


def wav44(seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(44100)
        audio.writeframes(b'\0\0' * round(44100 * seconds))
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
    with wave.open(buf, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sr)
        audio.writeframes(pcm)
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
    chunks = zw.rechunk_passages(raw, max_chars=250)
    assert len(chunks) == 15
    assert all(len(c['text']) <= 250 for c in chunks)
    assert chunks[-1]['pause_ms'] == zw.PARAGRAPH_PAUSE_MS
    assert all(c['pause_ms'] == zw.SENTENCE_PAUSE_MS for c in chunks[:-1])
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
    chunks = zw.rechunk_passages(raw, language='es')
    # Heading kept whole with Roman numeral expanded and generous heading pause
    assert chunks[0]['text'] == 'Capítulo uno. El manuscrito de la torre.'
    assert chunks[0]['pause_ms'] == zw.HEADING_PAUSE_MS
    # Dr. and J. K. never split; '? le preguntó' lowercase tag stays attached to question
    assert chunks[1]['text'] == 'El Dr. García y J. K. Rowling caminaron hasta el observatorio antiguo.'
    assert chunks[1]['pause_ms'] == zw.SENTENCE_PAUSE_MS
    assert chunks[2]['text'] == '¿De verdad piensas subir otra vez con este frío? le preguntó su sobrina Clara desde la puerta.'
    assert chunks[2]['pause_ms'] == zw.SENTENCE_PAUSE_MS
    # Tiny exclamation (<45 chars) stays cleanly attached to its neighbor instead of isolated 3-word utterance
    assert chunks[3]['text'].startswith('¡Qué locura tan hermosa! Aquel cuaderno')
    # Scene break '* * *' folded into long silence pause on preceding chunk, not spoken by TTS
    assert not any('*' in c['text'] for c in chunks)
    assert chunks[3]['pause_ms'] == zw.SCENE_BREAK_PAUSE_MS
    # Tiny 'Sí.' / 'Claro.' stay paired with the following sentence; chapter end gets full chapter pause
    assert chunks[4]['text'] == 'Sí. Claro. Todo estaba en completo silencio cuando abrieron la puerta.'
    assert chunks[4]['pause_ms'] == zw.CHAPTER_PAUSE_MS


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
    chunks = zw.rechunk_passages(raw, language='es')
    assert chunks[0]['text'] == '¿Había alguien escondido detrás de aquellas columnas de piedra antigua?'
    assert chunks[0]['pause_ms'] == zw.EXPRESSIVE_SENTENCE_PAUSE_MS
    assert '…' in chunks[1]['text']
    assert '....' not in chunks[1]['text']
    assert chunks[-1]['pause_ms'] == zw.PARAGRAPH_PAUSE_MS


def test_validate_passage_audio_checks_format_and_plausible_duration():
    text = 'Una frase de prueba en español con suficiente longitud para validar.'
    assert zw.validate_passage_audio(wav44(4.0), text) == 44100 * 4
    # Wildly truncated audio for a 68-char sentence should be rejected
    with pytest.raises(ValueError, match='Anomalous chunk duration'):
        zw.validate_passage_audio(wav44(0.1), text)
    # Runaway looping audio should be rejected
    with pytest.raises(ValueError, match='Anomalous chunk duration'):
        zw.validate_passage_audio(wav44(40.0), text)
    # Wrong sample rate rejected
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b'\0\0' * 24000)
    with pytest.raises(ValueError, match='Unexpected audio format'):
        zw.validate_passage_audio(buf.getvalue(), 'Hola.')


def test_synthesize_book_parallel_resume_and_44khz_m4b(tmp_path):
    epub = _zip_fixture_epub(tmp_path)
    calls = []

    class FakeBatchEngine:
        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, order=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for item in items:
                calls.append(item['text'])
                data = wav44(max(0.6, len(item['text']) / 15.0))
                (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': zw.wav_frames(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                    })
            return {'event': 'done', 'stopped': False}

    work = tmp_path / 'work'
    res = zw.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=FakeBatchEngine(), pipelined_encode=False)
    assert not res['stopped']
    assert res['total_chunks'] >= 6
    m4b = work / 'audiobook.m4b'
    assert m4b.is_file()
    info = json.loads(
        subprocess.check_output(
            ['ffprobe', '-v', 'error', '-show_chapters', '-show_format', '-of', 'json', str(m4b)]
        )
    )
    assert len(info['chapters']) == 2
    assert float(info['format']['duration']) == pytest.approx(res['audio_seconds'], abs=1.0)
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(m4b), '-f', 'null', '-'], check=True)

    # Corrupt 1 chunk and resume: only 1 chunk should regenerate
    calls.clear()
    (work / 'chunks/000001.wav').write_bytes(b'corrupt')
    res2 = zw.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=FakeBatchEngine(), pipelined_encode=False)
    assert len(calls) == 1
    assert res2['resumed_chunks'] == res['total_chunks'] - 1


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
        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, order=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(items, key=lambda it: it['index']):
                seen.append(item['text'])
                data = wav44(max(0.6, len(item['text']) / 15.0))
                (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': zw.wav_frames(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                    })
            return {'event': 'done', 'stopped': False}

    work = tmp_path / 'work'
    zw.synthesize_book(
        epub,
        work,
        {'id': 'es-custom', 'language': 'es', 'voice_stem': 'Custom/es'},
        batch_engine=FakeBatchEngine(),
        selected_chapters=[1],
        skip_brackets=True,
        pipelined_encode=False,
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


def test_rechunk_passages_merges_short_paragraphs_within_chapter_only():
    raw = [
        {'text': 'Capítulo 1', 'chapter': 0, 'pause_ms': 950},
        {'text': '—Hola —dijo Ana.', 'chapter': 0, 'pause_ms': 650},
        {'text': '—¿Cómo estás? —respondió Luis.', 'chapter': 0, 'pause_ms': 650},
        {'text': 'Una tercera línea breve.', 'chapter': 0, 'pause_ms': 650},
        {'text': 'Capítulo 2', 'chapter': 1, 'pause_ms': 950},
        {'text': 'Texto del segundo capítulo.', 'chapter': 1, 'pause_ms': 650},
    ]
    chunks = zw.rechunk_passages(raw, max_chars=250, merge_min_chars=150)
    # Chapter headings with long pause (>=800ms) are never merged into body prose,
    # and merging never crosses chapter boundaries.
    assert chunks[0]['text'] == 'Capítulo 1'
    assert chunks[0]['chapter'] == 0
    assert chunks[1]['chapter'] == 0
    assert '—Hola —dijo Ana.' in chunks[1]['text']
    assert '—¿Cómo estás? —respondió Luis.' in chunks[1]['text']
    assert 'Una tercera línea breve.' in chunks[1]['text']
    assert chunks[2]['text'] == 'Capítulo 2'
    assert chunks[2]['chapter'] == 1
    assert chunks[3]['text'] == 'Texto del segundo capítulo.'
    assert chunks[3]['chapter'] == 1


def test_rechunk_internal_section_headings_get_pre_and_post_pauses_and_never_merge():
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
    chunks = zw.rechunk_passages(raw, language='es', merge_min_chars=150)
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
    assert chunks[0]['pause_ms'] == zw.HEADING_PAUSE_MS
    # Prose right before internal section headings gets pre-heading pause
    assert chunks[1]['pause_ms'] == zw.PRE_HEADING_PAUSE_MS
    assert chunks[2]['pause_ms'] == zw.HEADING_PAUSE_MS
    assert chunks[3]['pause_ms'] == zw.PRE_HEADING_PAUSE_MS
    assert chunks[4]['pause_ms'] == zw.HEADING_PAUSE_MS
    # Chapter end gets full chapter pause
    assert chunks[5]['pause_ms'] == zw.CHAPTER_PAUSE_MS
    # Consecutive headings (title + section I) do not inflate the first heading pause
    assert chunks[6]['pause_ms'] == zw.HEADING_PAUSE_MS
    assert chunks[7]['pause_ms'] == zw.HEADING_PAUSE_MS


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

        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, order=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            total_s = 0.0
            for item in items:
                self.seen.append(item['text'])
                dur = max(0.6, len(item['text']) / 15.0)
                data = wav44(dur)
                out_file = chunks_dir / f"{item['index']:06d}.wav"
                out_file.write_bytes(data)
                frames = zw.wav_frames(data)
                total_s += frames / zw.SAMPLE_RATE
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': frames,
                        'sha256': hashlib.sha256(data).hexdigest(),
                        'audio_s': round(frames / zw.SAMPLE_RATE, 3),
                    })
            return {'event': 'done', 'stopped': False, 'boot_s': 1.2, 'synth_s': 0.5, 'audio_s': total_s}

    saved = []
    work = tmp_path / 'work'
    eng = FakeBatchEngine()
    res = zw.synthesize_book(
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


def test_parallel_segmented_m4b_preserves_loudness_mastering_and_chapters(tmp_path, monkeypatch):
    monkeypatch.setenv('AUDIOBOOK_AAC_WORKERS', '3')
    sr = zw.SAMPLE_RATE
    lead = b'\0\0' * int(sr * 0.15)
    trail = b'\0\0' * int(sr * 0.15)
    quiet_pcm = lead + pcm_tone(1.2, amp=0.032, freq=260.0) + trail
    wav_bytes = wav_from_pcm(quiet_pcm, sr=sr)
    frames = zw.wav_frames(wav_bytes)

    work = tmp_path / 'work_parallel'
    (work / 'chunks').mkdir(parents=True)
    passages = []
    for idx in range(12):
        (work / 'chunks' / f'{idx:06d}.wav').write_bytes(wav_bytes)
        passages.append({'text': f'Párrafo {idx}.', 'chapter': idx // 4, 'pause_ms': 400})

    chapters_out = []
    dur = zw.encode_m4b(
        work,
        passages,
        [frames] * len(passages),
        'Libro Paralelo',
        'ffmpeg',
        'ffprobe',
        chapter_titles=['Uno', 'Dos', 'Tres'],
        out_chapters=chapters_out,
    )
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
    sr = zw.SAMPLE_RATE
    # 250 ms dead leading silence + 1.0s active speech (-18 dB) + 100ms soft final /s/ consonant (-34 dB)
    # + 250ms silence gap + 150ms detached low-level trailing breath (-32 dB) + 200ms trailing dead silence
    lead_sil = b'\0\0' * int(sr * 0.25)
    speech = pcm_tone(1.0, amp=0.14, freq=300.0)
    soft_consonant = pcm_tone(0.10, amp=0.025, freq=4200.0)
    gap_sil = b'\0\0' * int(sr * 0.25)
    breath = pcm_tone(0.15, amp=0.022, freq=1800.0)
    trail_sil = b'\0\0' * int(sr * 0.20)
    pcm = lead_sil + speech + soft_consonant + gap_sil + breath + trail_sil

    sf, ef = zw.analyze_chunk_edges(pcm, sample_rate=sr)
    # Leading dead silence (~250ms) should be trimmed while keeping ~25ms pad
    assert 0.18 * sr <= sf <= 0.26 * sr
    # Soft final consonant (ends at 1.35s) must be preserved, while detached trailing breath (1.60s-1.75s) is removed
    assert 1.33 * sr <= ef <= 1.48 * sr

    processed = zw.process_chunk_pcm(pcm, sample_rate=sr, fade_ms=18.0)
    samples = array.array('h')
    samples.frombytes(processed)
    # Cosine fade-in and fade-out hit exact zero at both chunk boundaries
    assert samples[0] == 0
    assert samples[-1] == 0

    # A real spoken final word after a 250ms pause (at full speech level) must NOT be trimmed
    spoken_tail = pcm_tone(0.18, amp=0.13, freq=320.0)
    pcm_with_word = lead_sil + speech + gap_sil + spoken_tail + trail_sil
    _, ef_word = zw.analyze_chunk_edges(pcm_with_word, sample_rate=sr)
    assert ef_word >= int(1.65 * sr)

    # Pure digital silence is kept untouched
    pure_sil = b'\0\0' * sr
    assert zw.analyze_chunk_edges(pure_sil, sample_rate=sr) == (0, sr)


def test_loudness_mastering_normalizes_quiet_and_loud_voices_for_mp3_and_m4b(tmp_path):
    sr = zw.SAMPLE_RATE
    lead = b'\0\0' * int(sr * 0.20)
    trail = b'\0\0' * int(sr * 0.15)
    # Quiet voice (~ -31 LUFS, like Savannah) and loud voice (~ -11 LUFS)
    quiet_pcm = lead + pcm_tone(2.5, amp=0.032, freq=260.0) + trail
    loud_pcm = lead + pcm_tone(2.5, amp=0.38, freq=260.0) + trail

    for label, pcm in [('quiet', quiet_pcm), ('loud', loud_pcm)]:
        # 1) Voice preview MP3 mastering
        mp3_path = tmp_path / f'{label}.mp3'
        zw.encode_mastered_mp3(pcm, mp3_path, 'ffmpeg')
        mp3_i, mp3_tp = measure_ebur128(mp3_path)
        assert -19.5 <= mp3_i <= -16.5, f'{label} mp3 loudness {mp3_i} out of target range'
        assert mp3_tp <= -1.5, f'{label} mp3 peak {mp3_tp} too high'

        # 2) Full M4B mastering + trimmed chapter timing
        work = tmp_path / f'work_{label}'
        (work / 'chunks').mkdir(parents=True)
        wav_bytes = wav_from_pcm(pcm, sr=sr)
        frames = zw.wav_frames(wav_bytes)
        (work / 'chunks' / '000000.wav').write_bytes(wav_bytes)
        (work / 'chunks' / '000001.wav').write_bytes(wav_bytes)
        passages = [
            {'text': 'Capítulo uno.', 'chapter': 0, 'pause_ms': 600},
            {'text': 'Capítulo dos.', 'chapter': 1, 'pause_ms': 600},
        ]
        dur = zw.encode_m4b(
            work,
            passages,
            [frames, frames],
            'Test Book',
            'ffmpeg',
            'ffprobe',
            chapter_titles=['Uno', 'Dos'],
        )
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
        def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, order=None):
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(items, key=lambda it: it['index']):
                seen.append(item['text'])
                data = wav44(max(0.6, len(item['text']) / 15.0))
                (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
                if on_chunk:
                    on_chunk({
                        'event': 'chunk',
                        'index': item['index'],
                        'frames': zw.wav_frames(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                    })
            return {'event': 'done', 'stopped': False}

    work = tmp_path / 'work'
    zw.synthesize_book(
        epub,
        work,
        {'id': 'es-custom', 'language': 'es', 'voice_stem': 'Custom/es'},
        batch_engine=FakeBatchEngine(),
        pipelined_encode=False,
    )
    assert seen == ['La biblioteca.', 'Hola, dijo Juan. ¿Cómo estás?']
    info = json.loads(
        subprocess.check_output(['ffprobe', '-v', 'error', '-show_chapters', '-of', 'json', str(work / 'audiobook.m4b')])
    )
    assert [c['tags']['title'] for c in info['chapters']] == ['La biblioteca']




def _write_tone_book(work: Path, n: int, *, chapter_every: int, amp: float = 0.2):
    """Chunks of 0.2 s silence + 0.5 s tone + 0.2 s silence; returns passages."""
    sr = zw.SAMPLE_RATE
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
    sr = zw.SAMPLE_RATE
    work = tmp_path / 'exact'
    passages = _write_tone_book(work, 30, chapter_every=6)
    segments = zw.plan_encode_segments(passages, target_chars=150)
    assert len(segments) >= 8, 'test must exercise many segment joins'
    enc = zw.M4BSegmentEncoder(work, passages, 'ffmpeg', 'ffprobe', title='Exacto', segments=segments, workers=3)
    enc.synthesis_done()
    enc.start(range(len(passages)))
    chapters = []
    dur = enc.finish(out_chapters=chapters)

    m4b = work / 'audiobook.m4b'
    info = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-show_chapters', '-show_format', '-of', 'json', str(m4b)]))
    samples = _decode_mono(m4b)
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
    segments = zw.plan_encode_segments(passages, target_chars=3000)
    pending = [i for i in range(600) if i % 7]  # some chunks already resumed
    probes = zw.loudness_probe_indices(len(passages))
    order = zw.plan_synthesis_order(passages, pending, segments, batch_size=8, probes=probes, tail_fraction=0.2)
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
    """Emits chunks in manifest order with a small delay, like zonos3-batch --order fifo."""

    batch_size = 4

    def __init__(self, delay_s=0.0, stop_after=None):
        self.delay_s = delay_s
        self.stop_after = stop_after
        self.manifest = []
        self.order = None

    def synthesize_batch(self, items, chunks_dir, *, voice=None, on_chunk=None, should_stop=None, order=None):
        import hashlib
        import time as _t

        self.manifest = [it['index'] for it in items]
        self.order = order
        chunks_dir.mkdir(parents=True, exist_ok=True)
        for n, item in enumerate(items):
            if self.stop_after is not None and n >= self.stop_after:
                return {'event': 'done', 'stopped': True}
            pcm = pcm_tone(max(0.8, len(item['text']) / 40.0), amp=0.1)
            data = wav_from_pcm(b'\0\0' * 4000 + pcm + b'\0\0' * 4000)
            (chunks_dir / f"{item['index']:06d}.wav").write_bytes(data)
            on_chunk({'event': 'chunk', 'index': item['index'], 'frames': zw.wav_frames(data),
                      'sha256': hashlib.sha256(data).hexdigest()})
            _t.sleep(self.delay_s)
        return {'event': 'done', 'stopped': False, 'boot_s': 0.1, 'synth_s': 0.2}


def test_pipelined_encode_overlaps_synthesis_and_matches_book_layout(tmp_path, monkeypatch):
    monkeypatch.setenv('AUDIOBOOK_ENCODE_SEGMENT_CHARS', '40')
    monkeypatch.setattr(zw, 'LOUDNESS_SAMPLE_CHUNKS', 2)  # tiny fixture: gain known after two chunks
    epub = _zip_fixture_epub(tmp_path)
    eng = _OrderedFakeEngine(delay_s=0.15)
    res = zw.synthesize_book(epub, tmp_path / 'work', 'zonos3-rupert-en', batch_engine=eng, pipelined_encode=True)
    assert not res['stopped']
    assert eng.order == 'fifo'
    assert sorted(eng.manifest) == list(range(res['total_chunks']))
    assert res['encode']['pipelined'] is True
    assert res['encode']['segments'] >= 2
    assert res['encode']['segments_encoded_during_synthesis'] >= 1
    assert [c['title'] for c in res['chapters']] == ['The First Chapter', 'The Second Chapter']
    m4b = tmp_path / 'work' / 'audiobook.m4b'
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(m4b), '-f', 'null', '-'], check=True)
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_format', '-of', 'json', str(m4b)]))
    assert float(info['format']['duration']) == pytest.approx(res['audio_seconds'], abs=1e-3)


def test_pipelined_encode_stops_cleanly_when_synthesis_is_paused(tmp_path):
    epub = _zip_fixture_epub(tmp_path)
    work = tmp_path / 'work'
    res = zw.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=_OrderedFakeEngine(stop_after=1),
                             pipelined_encode=True)
    assert res['stopped']
    assert not (work / 'segments').exists()
    assert not (work / 'audiobook.m4b').exists()
    # Resuming finishes the book from the checkpointed chunk.
    res2 = zw.synthesize_book(epub, work, 'zonos3-rupert-en', batch_engine=_OrderedFakeEngine(), pipelined_encode=True)
    assert not res2['stopped'] and res2['resumed_chunks'] == 1
    assert (work / 'audiobook.m4b').is_file()


def test_resolve_voice_supports_ids_aliases_and_custom_dicts(tmp_path):
    assert list(zw.DEFAULT_VOICES) == ['zonos3-rupert-en', 'zonos3-savannah-en']
    assert zw.resolve_voice('rupert')['id'] == 'zonos3-rupert-en'
    assert zw.resolve_voice('savannah')['language'] == 'en_us'
    custom = {'id': 'my-clone', 'language': 'es', 'voice_codes': str(tmp_path / 'clone.codes.npy')}
    assert zw.resolve_voice(custom) == custom
    eng = zw.Zonos3BatchEngine()
    assert eng.voice_file(custom) == ('--voice-codes', str(tmp_path / 'clone.codes.npy'))
    custom_emb = {'id': 'my-emb', 'language': 'en_us', 'voice_embedding': str(tmp_path / 'clone.embedding.npy')}
    assert eng.voice_file(custom_emb) == ('--voice-embedding', str(tmp_path / 'clone.embedding.npy'))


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


def test_resolve_voice_gain_db_handles_reference_full_mr_embedding_and_override(monkeypatch):
    rupert = zw.resolve_voice('rupert')
    assert zw.resolve_voice_gain_db(rupert, speaker_mode='reference', zac_path='/models/gguf/zac-keep2.gguf') == 8.0
    assert zw.resolve_voice_gain_db(rupert, speaker_mode='reference', zac_path='/models/gguf/zac.gguf') == 8.6
    assert zw.resolve_voice_gain_db(rupert, speaker_mode='embedding', zac_path='/models/gguf/zac-keep2.gguf') is None
    assert zw.resolve_voice_gain_db({'id': 'custom', 'language': 'es', 'voice_codes': '/tmp/x.codes.npy'}) is None
    assert zw.resolve_voice_gain_db({'id': 'custom', 'language': 'es', 'voice_embedding': '/tmp/x.npy', 'gain_db': 3.0}) is None
    monkeypatch.setenv('AUDIOBOOK_FORCE_LOUDNESS_PROBE', '1')
    assert zw.resolve_voice_gain_db(rupert, speaker_mode='reference', zac_path='/models/gguf/zac-keep2.gguf') is None


def test_static_gain_preset_skips_loudness_probe_and_custom_voice_falls_back(tmp_path, monkeypatch):
    epub = _zip_fixture_epub(tmp_path)
    probe_calls = []
    real_measure = zw.measure_pcm_loudness

    def spy_measure(*args, **kwargs):
        probe_calls.append(1)
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(zw, 'measure_pcm_loudness', spy_measure)

    # Known catalog voice uses preset gain_db and never spawns the loudness probe.
    res_preset = zw.synthesize_book(
        epub, tmp_path / 'preset', 'zonos3-rupert-en', batch_engine=_OrderedFakeEngine(), pipelined_encode=True
    )
    assert probe_calls == []
    assert res_preset['encode']['gain_source'] == 'voice_preset'
    assert res_preset['encode']['loudness_s'] == 0.0
    assert res_preset['encode']['gain_ready_s'] == 0.0
    assert res_preset['encode']['gain_db'] == 8.0

    # Custom uncalibrated voice falls back to the arrival-order ebur128 probe.
    custom_voice = {'id': 'custom', 'language': 'en_gb', 'voice_codes': str(tmp_path / 'c.codes.npy')}
    res_probe = zw.synthesize_book(
        epub, tmp_path / 'probe', custom_voice, batch_engine=_OrderedFakeEngine(), pipelined_encode=True
    )
    assert len(probe_calls) == 1
    assert res_probe['encode']['gain_source'] == 'ebur128_probe'
    assert 'in_lufs' in res_probe['encode']


def test_plan_synthesis_order_preserves_early_segments_at_batch_128_for_one_hour_book():
    # ~1-hour book (360 chunks, avg ~145 chars, max 420 chars) with B=128 and no loudness probes.
    passages = [{'text': 'x' * (45 + (i * 41) % 376 if i % 10 else 420), 'chapter': i // 60, 'pause_ms': 600} for i in range(360)]
    segments = zw.plan_encode_segments(passages, target_chars=3000)
    assert len(segments) >= 15
    order = zw.plan_synthesis_order(passages, list(range(len(passages))), segments, batch_size=128, probes=[])
    assert sorted(order) == list(range(len(passages)))
    # Segment 0 must finish strictly before the tail rather than collapsing the whole book into the tail.
    pos = {idx: p for p, idx in enumerate(order)}
    seg0_done = max(pos[i] for i in segments[0])
    assert seg0_done < len(passages) // 3
