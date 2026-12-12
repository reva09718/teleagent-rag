"""In-memory BM25 postings for the chunks shared with FAISS."""

import hashlib
import heapq
import math
import re
from array import array
from collections import Counter


_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+(?:[-‐‑][^\W_]+)*")
_HYPHENS = str.maketrans("‐‑", "--")


def tokenize(text):
    """Keep dotted spec numbers and hyphenated telecom identifiers intact."""
    return _TOKEN.findall(text.casefold().translate(_HYPHENS))


def chunk_id(chunk):
    """Identify the same source passage in both indexes and across searches."""
    if chunk.get("chunk_id"):
        return chunk["chunk_id"]
    fields = ("doc", "source_file", "section_id", "title", "text")
    identity = "\0".join(str(chunk.get(field, "")) for field in fields)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


class KeywordIndex:
    """BM25 over chunk text, spec identifiers, and section headings."""

    def __init__(self, chunks):
        self.postings = {}
        lengths = []
        for index, chunk in enumerate(chunks):
            doc = str(chunk.get("doc", ""))
            spec = re.search(r"(?<!\d)1?(\d{2})(\d{3})(?!\d)", doc)
            spec_number = ".".join(spec.groups()) if spec else ""
            fields = ("spec_number", "section_id", "title", "heading", "text")
            text = " ".join(str(chunk.get(field) or "") for field in fields)
            counts = Counter(tokenize(f"{doc} {spec_number} {text}"))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                if term not in self.postings:
                    self.postings[term] = array("I")
                self.postings[term].extend((index, count))

        self.size = len(lengths)
        avg_length = sum(lengths) / self.size if self.size else 0
        self.normalizers = [
            1.5 * (0.25 + 0.75 * length / avg_length)
            for length in lengths
        ] if avg_length else []

    def search(self, query, k):
        scores = {}
        for term in dict.fromkeys(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            frequency = len(posting) // 2
            idf = math.log1p((self.size - frequency + 0.5) / (frequency + 0.5))
            pairs = iter(posting)
            for index, count in zip(pairs, pairs):
                contribution = idf * 2.5 * count / (count + self.normalizers[index])
                scores[index] = scores.get(index, 0.0) + contribution
        return heapq.nlargest(k, scores, key=lambda index: (scores[index], -index))
