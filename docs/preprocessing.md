# EPUB Processing & Text Normalization

`zonos3_audiobook/epub.py` reads EPUB 2 and EPUB 3 archives directly in pure Python (`defusedxml` is the only non-stdlib dependency).

## Extraction Rules
- Reads the OPF spine in authored order (including `linear="no"` entries), resolving percent-encoded filenames and relative paths inside the archive.
- Extracts real chapter titles from EPUB 3 `nav.xhtml` or EPUB 2 `toc.ncx` (falling back to the first heading), plus `dc:title`, `dc:creator`, `dc:language`, and cover image (`properties="cover-image"` or `<meta name="cover">`).
- Strips `<head>`, `<script>`, `<style>`, `<nav>`, `<template>`, explicit `hidden` / `aria-hidden="true"` elements, and semantic markers (`noteref`, `backlink`, `pagebreak`, `toc`, `doc-noteref`, etc.) while keeping footnote prose in spine order.
- Validates archive size/entry limits and CRCs, rejects duplicate/unsafe paths, encrypted entries, and XML entities/external references. Never unpacks EPUB paths to disk or makes network requests.

## Speech Normalization (`prepare_tts_text` + `rechunk_passages`)
- **Spanish dialogue dashes (*rayas*):** converts em-dash/en-dash dialogue markers (`—`, `―`, `–`) into natural clause pauses while preserving compound hyphens, numeric ranges (`1894–1912`), and negative numbers.
- **Typography cleanup:** collapses spaced/runaway ellipses (`. . . .` → `…`), strips stray spaces before punctuation and after `¿`/`¡`, and strips soft hyphens / zero-width spaces / BOM.
- **Standalone headings:** ensures headings end with terminal punctuation to avoid unnatural rising intonation.
- **Scene dividers:** folds purely decorative dividers (`* * *`, `---`, `• • •`) into a 1,600 ms silent pause instead of speaking punctuation.
- **Sentence chunking:** splits paragraphs at abbreviation-safe, dialogue-tag-safe sentence boundaries (`max_chars=420`, `min_sentence_chars=45`) with distinct pauses for clauses (260 ms), sentences (580 ms), expressive `?`/`!`/`…` sentences (680 ms), paragraphs (950 ms), headings (1,150 ms), scene breaks (1,600 ms), and chapter ends (1,800 ms).
