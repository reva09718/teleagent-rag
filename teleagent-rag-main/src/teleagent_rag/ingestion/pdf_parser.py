"""PDF ingestion pipeline for 3GPP documents."""

import os
import re
import json
import unicodedata
from typing import List, Dict, Optional
from pathlib import Path


# Common mojibake / glyph artifacts seen in 3GPP/ETSI PDF extraction.
_MOJIBAKE = {
    "�": "",       # Unicode replacement char (unrecoverable glyph)
    "­": "",       # soft hyphen
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-",
    " ": " ",      # non-breaking space
    "\x0c": "\n",       # form feed
}


def clean_text(text: str) -> str:
    """Normalize unicode and strip extraction artifacts from PDF text."""
    text = unicodedata.normalize("NFKC", text)
    for bad, good in _MOJIBAKE.items():
        text = text.replace(bad, good)
    # Collapse runs of spaces/tabs and excessive blank lines.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_BOILERPLATE_MARKERS = (
    "route des lucioles", "sophia antipolis", "intellectual property",
    "the present document", "etsi deliverable", "mobile competence centre",
    "gsm logo", "legal notice", "copyright notification", "all rights reserved",
    "disclaimer", "internet \n", "grant of licence",
)


def is_boilerplate(text: str) -> bool:
    """True for 3GPP/ETSI front-matter, TOC, reference lists, change history, etc.

    These chunks carry no answerable technical content and pollute retrieval, so
    they are dropped at ingestion and excluded from the retrieval benchmark.
    """
    t = text.strip()
    if len(t) < 120:
        return True
    low = t.lower()
    # ETSI/legal front matter.
    if any(m in low for m in _BOILERPLATE_MARKERS):
        return True
    # Table of contents (dotted leaders) or "Contents" / "Change history".
    if t.count(".") > 0.12 * len(t):
        return True
    if low.startswith("contents") or low.startswith("foreword"):
        return True
    if "change history" in low[:40]:
        return True
    if re.match(r"^\[\d+\]", t):
        return True
    # Mostly non-prose (tables, numeric, symbols).
    alpha = sum(c.isalpha() or c.isspace() for c in t)
    if alpha / max(1, len(t)) < 0.62:
        return True
    return False


def extract_text_pymupdf(pdf_path: str) -> str:
    """Extract text from PDF using PyMuPDF."""
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return clean_text("\n".join(text_parts))


def extract_text_pdfplumber(pdf_path: str) -> str:
    """Extract text from PDF using pdfplumber (better table extraction)."""
    import pdfplumber
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
    return clean_text("\n".join(text_parts))


def detect_sections(text: str) -> List[Dict]:
    """Detect numbered sections in 3GPP-style documents."""
    section_pattern = re.compile(
        r'^(\d+(?:\.\d+)*)\s+(.+?)$',
        re.MULTILINE
    )
    sections = []
    matches = list(section_pattern.finditer(text))

    for i, match in enumerate(matches):
        section_id = match.group(1)
        title = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        sections.append({
            'section_id': section_id,
            'title': title,
            'text': text[start:end].strip(),
            'start': start,
            'end': end,
            'level': section_id.count('.') + 1
        })

    return sections


def chunk_3gpp_document(pdf_path: str, chunk_size: int = 512,
                        overlap: int = 128, method: str = "pymupdf") -> List[Dict]:
    """Full pipeline: PDF → text → sections → chunks."""
    if method == "pdfplumber":
        raw_text = extract_text_pdfplumber(pdf_path)
    else:
        raw_text = extract_text_pymupdf(pdf_path)

    sections = detect_sections(raw_text)
    doc_name = Path(pdf_path).stem

    all_chunks = []
    for sec in sections:
        # Section-level chunk (skip boilerplate front-matter/TOC/references).
        if len(sec['text']) > 50 and not is_boilerplate(sec['text']):
            all_chunks.append({
                'text': sec['text'][:2048],  # Cap section size
                'level': 'section',
                'section_id': sec['section_id'],
                'title': sec['title'],
                'doc': doc_name,
                'length': len(sec['text'])
            })

        # Paragraph-level chunks within section
        if len(sec['text']) > chunk_size:
            paragraphs = _split_into_paragraphs(sec['text'], chunk_size, overlap)
            for j, para in enumerate(paragraphs):
                if is_boilerplate(para):
                    continue
                all_chunks.append({
                    'text': para,
                    'level': 'paragraph',
                    'section_id': sec['section_id'],
                    'title': sec['title'],
                    'doc': doc_name,
                    'para_id': j,
                    'length': len(para)
                })

    return all_chunks


def _split_into_paragraphs(text: str, max_len: int, overlap: int) -> List[str]:
    """Split text into overlapping paragraphs by sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    paragraphs = []
    current = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > max_len and current:
            paragraphs.append(' '.join(current))
            # Keep overlap
            overlap_sents = []
            ol = 0
            for s in reversed(current):
                if ol + len(s) > overlap:
                    break
                overlap_sents.insert(0, s)
                ol += len(s)
            current = overlap_sents
            current_len = ol

        current.append(sent)
        current_len += len(sent)

    if current:
        paragraphs.append(' '.join(current))

    return paragraphs


def ingest_directory(pdf_dir: str, output_path: str, **kwargs) -> List[Dict]:
    """Ingest all PDFs in a directory."""
    all_chunks = []
    pdf_files = list(Path(pdf_dir).glob("*.pdf"))

    print(f"[*] Found {len(pdf_files)} PDFs in {pdf_dir}")

    for pdf_file in pdf_files:
        print(f"  Processing: {pdf_file.name}")
        try:
            chunks = chunk_3gpp_document(str(pdf_file), **kwargs)
            for c in chunks:
                c['source_file'] = pdf_file.name
            all_chunks.extend(chunks)
            print(f"    -> {len(chunks)} chunks")
        except Exception as e:
            print(f"    ERROR: {e}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n[*] Total: {len(all_chunks)} chunks saved to {output_path}")
    return all_chunks
