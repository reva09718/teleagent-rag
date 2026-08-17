"""Text chunking for RAG pipeline."""

from typing import List, Dict
import re


def chunk_by_sentences(text: str, chunk_size: int = 512, overlap: int = 50) -> List[Dict]:
    """Split text into overlapping chunks by sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > chunk_size and current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start_char': max(0, len(chunk_text) - overlap),
                'length': len(chunk_text)
            })
            # Keep overlap
            overlap_sents = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) > overlap:
                    break
                overlap_sents.insert(0, s)
                overlap_len += len(s)
            current_chunk = overlap_sents
            current_len = overlap_len

        current_chunk.append(sent)
        current_len += len(sent)

    if current_chunk:
        chunk_text = ' '.join(current_chunk)
        chunks.append({
            'text': chunk_text,
            'start_char': 0,
            'length': len(chunk_text)
        })

    return chunks


def chunk_by_sections(text: str, section_pattern: str = r'\n(?=\d+\.\d+)') -> List[Dict]:
    """Split text by numbered sections (e.g., 3GPP spec sections)."""
    sections = re.split(section_pattern, text)
    chunks = []
    for i, section in enumerate(sections):
        section = section.strip()
        if len(section) > 50:  # Skip tiny fragments
            chunks.append({
                'text': section,
                'section_id': i,
                'length': len(section)
            })
    return chunks


def hierarchical_chunk(text: str, section_size: int = 2048,
                       paragraph_size: int = 512, overlap: int = 128) -> List[Dict]:
    """Two-level chunking: sections first, then paragraphs within each section."""
    sections = chunk_by_sections(text)
    all_chunks = []

    for sec in sections:
        # Section-level chunk
        all_chunks.append({
            'text': sec['text'],
            'level': 'section',
            'section_id': sec.get('section_id', 0),
            'length': sec['length']
        })
        # Paragraph-level chunks within section
        if sec['length'] > paragraph_size:
            para_chunks = chunk_by_sentences(sec['text'], paragraph_size, overlap)
            for j, para in enumerate(para_chunks):
                para['level'] = 'paragraph'
                para['parent_section'] = sec.get('section_id', 0)
                para['para_id'] = j
                all_chunks.append(para)

    return all_chunks
