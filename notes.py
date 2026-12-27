"""PDF extraction, text-quality checks, and context selection for study notes.

This module has no UI code and never calls an AI model.
"""

from __future__ import annotations

import io
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pdfplumber

# Cost rules from AGENTS.md.
WHOLE_NOTE_TOKEN_LIMIT = 8_000
SELECTED_PAGES_TOKEN_BUDGET = 3_200

# Conservative token estimates: Devanagari uses more tokens per character than English.
_DEVANAGARI_CHARS_PER_TOKEN = 1.6
_OTHER_CHARS_PER_TOKEN = 4.0

# Pages with fewer letters than this are treated as scanned/empty.
_MIN_PAGE_LETTERS = 25

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WORD_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z]+|\d+")
_PREETI_SYMBOLS_RE = re.compile(r"[\]}{\[^|~`\\<>@#$%&*_=+]")


class NoteError(Exception):
    """A PDF could not be read. The message is safe to show to the user."""


@dataclass(frozen=True)
class Page:
    """One PDF page. ``number`` is the real 1-based page number used for citations."""

    number: int
    text: str


@dataclass(frozen=True)
class Note:
    name: str
    pages: tuple[Page, ...]  # readable pages only
    page_count: int
    warnings: tuple[str, ...]
    total_tokens: int
    dominant_script: str  # "devanagari", "latin" or "other"


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Rough, deliberately conservative token estimate (no tokenizer needed)."""
    if not text or not text.strip():
        return 0
    devanagari = sum(1 for ch in text if _DEVANAGARI_RE.match(ch))
    other = len(text) - devanagari
    tokens = devanagari / _DEVANAGARI_CHARS_PER_TOKEN + other / _OTHER_CHARS_PER_TOKEN
    return max(1, math.ceil(tokens))


# ---------------------------------------------------------------------------
# Extraction and page-quality checks
# ---------------------------------------------------------------------------


def _clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def _page_problem(text: str) -> str | None:
    """Return a short reason if the page text is unusable, otherwise None."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return "no text could be extracted (scanned or image-only page)"
    letters = sum(1 for ch in compact if ch.isalpha())
    if letters < _MIN_PAGE_LETTERS:
        return "almost no readable text (possibly scanned or image-only)"

    # Broken Unicode: replacement characters, control/private-use characters.
    bad_chars = sum(
        1
        for ch in compact
        if ch == "\ufffd" or unicodedata.category(ch) in {"Cc", "Co", "Cn", "Cs"}
    )
    if bad_chars / len(compact) > 0.01:
        return "text looks garbled (broken or badly encoded characters)"

    # Mojibake, e.g. UTF-8 Nepali read as Latin-1 ("à¤¨").
    mojibake = compact.count("à¤") + compact.count("à¥") + compact.count("â€")
    if mojibake >= 2 and mojibake / len(compact) > 0.005:
        return "text looks garbled (wrong character encoding)"

    # Legacy fonts such as Preeti map Nepali to Latin gibberish with many
    # symbols/digits and very few vowels. Conversion is out of scope, so warn.
    latin = sum(1 for ch in compact if ch.isascii() and ch.isalpha())
    if latin >= 60:
        vowels = sum(1 for ch in compact if ch in "aeiouAEIOU")
        symbols_and_digits = sum(
            1 for ch in compact if ch.isdigit() or _PREETI_SYMBOLS_RE.match(ch)
        )
        if vowels / latin < 0.12 and symbols_and_digits / len(compact) > 0.08:
            return "text looks garbled (possibly a legacy font such as Preeti)"

    return None


def _dominant_script(pages: Sequence[Page]) -> str:
    devanagari = latin = 0
    for page in pages:
        for ch in page.text:
            if _DEVANAGARI_RE.match(ch):
                devanagari += 1
            elif ch.isascii() and ch.isalpha():
                latin += 1
    if devanagari == 0 and latin == 0:
        return "other"
    return "devanagari" if devanagari >= latin else "latin"


def build_note(raw_pages: Sequence[tuple[int, str]], name: str) -> Note:
    """Analyse extracted page texts, flag bad pages and build a Note."""
    usable: list[Page] = []
    warnings: list[str] = []
    for number, raw_text in raw_pages:
        text = _clean_text(raw_text)
        problem = _page_problem(text)
        if problem is not None:
            warnings.append(f"Page {number}: {problem}. This page was left out.")
            continue
        usable.append(Page(number=number, text=text))

    pages = tuple(usable)
    total_tokens = sum(estimate_tokens(page.text) for page in pages)
    return Note(
        name=name,
        pages=pages,
        page_count=len(raw_pages),
        warnings=tuple(warnings),
        total_tokens=total_tokens,
        dominant_script=_dominant_script(pages),
    )


def load_note_from_bytes(pdf_bytes: bytes, name: str) -> Note:
    """Read a PDF from memory and return a Note. Raises NoteError on failure."""
    if not pdf_bytes:
        raise NoteError(f"'{name}' is empty.")
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            raw_pages = [
                (index, page.extract_text() or "")
                for index, page in enumerate(pdf.pages, start=1)
            ]
    except Exception as exc:  # pdfplumber/pdfminer raise many exception types
        raise NoteError(f"Could not read '{name}' as a PDF: {exc}") from exc
    if not raw_pages:
        raise NoteError(f"'{name}' has no pages.")
    return build_note(raw_pages, name)


def load_note_from_path(path: str | Path) -> Note:
    """Read a PDF file from disk and return a Note. Raises NoteError on failure."""
    pdf_path = Path(path)
    try:
        data = pdf_path.read_bytes()
    except OSError as exc:
        raise NoteError(f"Could not open '{pdf_path.name}': {exc}") from exc
    return load_note_from_bytes(data, pdf_path.name)


# ---------------------------------------------------------------------------
# Query helpers: text normalisation, keyword scoring, page selection
# ---------------------------------------------------------------------------

_EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "am", "of", "to", "in", "on", "at", "for", "and", "or", "but", "with",
    "by", "from", "as", "about", "into", "than", "then", "this", "that",
    "these", "those", "it", "its", "i", "me", "my", "we", "our", "you",
    "your", "he", "she", "they", "them", "his", "her", "their", "what",
    "which", "who", "whom", "whose", "why", "how", "when", "where", "does",
    "do", "did", "can", "could", "should", "would", "will", "shall", "may",
    "might", "please", "explain", "define", "meaning", "tell", "describe",
    "discuss", "write", "short", "note", "notes", "difference", "between",
    "give", "list", "state", "mention", "example", "examples",
}

_NE_STOPWORDS = {
    "के", "को", "का", "की", "मा", "छ", "छन्", "छिन्", "हो", "हुन्", "होइन",
    "होइनन्", "गर्न", "गर्ने", "गरेको", "भनेको", "भन्नाले", "कसरी", "किन",
    "कहाँ", "कुन", "कति", "भने", "र", "त", "पनि", "लाई", "बाट", "यो", "त्यो",
    "यस", "त्यस", "यसको", "त्यसको", "मलाई", "मेरो", "हामी", "तिमी", "उहाँ",
    "फरक", "अर्थ", "बारे", "बुझाउनुहोस्", "व्याख्या", "गर्नुहोस्", "लिख्नुहोस्",
    "छोटकरीमा", "भन्नुहोस्", "केहो", "केहरू", "कुनकुन", "कस्तो", "कसले",
}

# Longest first so the most specific suffix wins.
_NE_SUFFIXES = tuple(
    sorted(
        {
            "हरूलाई", "हरूबाट", "हरूको", "हरूमा", "हरूले", "हरूसँग", "हरू",
            "लाई", "बाट", "द्वारा", "सँग", "को", "का", "की", "मा", "ले",
            "छन्", "छिन्", "छ", "थियो", "थिए", "हुन्छ", "हुन्",
        },
        key=len,
        reverse=True,
    )
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").lower()


def _stem_english(word: str) -> str:
    if len(word) >= 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) >= 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _stem_nepali(word: str) -> str:
    for suffix in _NE_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)]
    return word


def _terms(text: str) -> set[str]:
    """Extract meaningful, lightly stemmed search terms."""
    terms: set[str] = set()
    for word in _WORD_RE.findall(_normalize(text)):
        if word.isdigit() or len(word) < 2:
            continue
        if word in _EN_STOPWORDS or word in _NE_STOPWORDS:
            continue
        if _DEVANAGARI_RE.search(word):
            stem = _stem_nepali(word)
            if stem in _NE_STOPWORDS:
                continue
        else:
            stem = _stem_english(word)
            if stem in _EN_STOPWORDS:
                continue
        if len(stem) >= 2:
            terms.add(stem)
    return terms


def _term_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for word in _WORD_RE.findall(_normalize(text)):
        if word.isdigit() or len(word) < 2:
            continue
        if word in _EN_STOPWORDS or word in _NE_STOPWORDS:
            continue
        stem = _stem_nepali(word) if _DEVANAGARI_RE.search(word) else _stem_english(word)
        if len(stem) >= 2 and stem not in _EN_STOPWORDS and stem not in _NE_STOPWORDS:
            counts[stem] += 1
    return counts


def is_long_note(note: Note) -> bool:
    """Long notes are sent page-by-page instead of whole."""
    return note.total_tokens > WHOLE_NOTE_TOKEN_LIMIT


def score_page(query: str, page_text: str) -> float:
    """Keyword relevance score of one page for a search query (higher is better)."""
    query_terms = _terms(query)
    if not query_terms:
        return 0.0
    page_counts = _term_counts(page_text)
    if not page_counts:
        return 0.0
    matched = [term for term in query_terms if term in page_counts]
    if not matched:
        return 0.0
    coverage = len(matched) / len(query_terms)
    frequency = sum(min(page_counts[term], 3) for term in matched) / (3 * len(query_terms))
    norm_query = re.sub(r"\s+", " ", _normalize(query)).strip()
    norm_page = re.sub(r"\s+", " ", _normalize(page_text))
    phrase_bonus = 1.0 if len(norm_query) >= 4 and norm_query in norm_page else 0.0
    return coverage + 0.25 * frequency + 0.15 * phrase_bonus


def select_pages(note: Note, query: str) -> list[Page]:
    """Pick pages to send to the model: all pages for short notes, best pages for long ones."""
    pages = list(note.pages)
    if not pages or not is_long_note(note):
        return pages

    scored = [(score_page(query, page.text), page) for page in pages]
    scored.sort(key=lambda item: (-item[0], item[1].number))

    top_score = scored[0][0]
    if top_score <= 0.0:
        # Nothing matched: send the first page so the model can see the note's
        # topic and honestly say it does not cover the question.
        return [pages[0]]

    min_score = top_score * 0.5
    selected: list[Page] = []
    used_tokens = 0
    for score, page in scored:
        if score < min_score:
            break
        page_tokens = estimate_tokens(page.text)
        if selected and used_tokens + page_tokens > SELECTED_PAGES_TOKEN_BUDGET:
            continue
        selected.append(page)
        used_tokens += page_tokens
        if used_tokens >= SELECTED_PAGES_TOKEN_BUDGET:
            break

    selected.sort(key=lambda page: page.number)
    return selected


# ---------------------------------------------------------------------------
# Search-query rewrite trigger
# ---------------------------------------------------------------------------

# Romanized Nepali markers (checked on lowercase Latin words).
_ROMANIZED_STRONG = {
    "ho", "cha", "chha", "xa", "xaina", "chhaina", "hoina", "huncha",
    "hudaina", "garcha", "garnu", "garne", "bhayo", "bhayeko", "thiyo",
    "kasari", "kina", "kati", "bujh", "bujhena", "bujhina", "bujhnu",
    "mero", "malai", "hamro", "timro", "tapai", "yesto", "kasto", "bhane",
    "vaneko", "pheri", "kripaya", "dhanyabad", "bata", "pani", "tara",
    "sathi", "sathilai", "bujha", "bujhau",
}
_ROMANIZED_WEAK = {"ma", "ko", "ka", "ki", "le", "lai", "ra", "ani", "yo", "tyo", "ke", "na", "hola", "sanga"}


def contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def looks_romanized_nepali(text: str) -> bool:
    """Heuristic: Latin-script text that looks like romanized Nepali."""
    if not text or contains_devanagari(text):
        return False
    words = [word.lower() for word in re.findall(r"[A-Za-z]+", text)]
    if not words:
        return False
    strong = sum(1 for word in words if word in _ROMANIZED_STRONG)
    weak = sum(1 for word in words if word in _ROMANIZED_WEAK)
    return strong >= 1 or weak >= 2


def should_rewrite_query(question: str, *, is_follow_up: bool, note: Note) -> bool:
    """Whether the question needs a Devanagari search query for long-note search.

    On long notes we rewrite:
    - any follow-up question (needs earlier context to search well),
    - romanized Nepali questions,
    - Latin-script questions about a Devanagari note (cross-script lookup).
    Short notes are always sent whole, so they never need a rewrite.
    """
    if not is_long_note(note) or not question.strip():
        return False
    if contains_devanagari(question):
        return False
    if is_follow_up:
        return True
    if looks_romanized_nepali(question):
        return True
    if note.dominant_script == "devanagari":
        return True
    # Latin-dominant note with a question that is neither clearly English nor
    # Romanized Nepali: leave it alone, the raw question is a fine search query.
    return False
