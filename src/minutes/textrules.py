"""What is kept of the model's output, and how the record is laid out. No model, no files.

The page has its own copy of the paragraph rule (web/app.js).
"""
import re
import unicodedata

# too short for the word count; invented in the same way as the Japanese stock phrases
_ENGLISH_STOCK = ("Thank you", "Thanks for watching", "Thank you for watching", "you", "Bye")


def letters(text: str) -> str:
    """Without punctuation, symbols and spaces; full and half width treated alike."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower()
                   if unicodedata.category(c)[0] in "LNM")


def _sentences(text):
    return [s for s in (letters(part) for part in re.split(r"[。.!?！？\n]+", text)) if s]


def _is_stock(text, phrases):
    """Nothing but phrases the model is known to invent."""
    known = {letters(p) for p in phrases}
    sentences = _sentences(text)
    return bool(sentences) and (letters(text) in known or all(s in known for s in sentences))


def _is_foreign(text, words):
    """A sentence of Latin words with no Japanese in it. A name such as "OpenSSL" is not one."""
    if re.search(r"[぀-ヿ㐀-鿿ｦ-ﾟ々]", text):
        return False
    found = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    # lower-case words tell a sentence from a list of names
    return len(found) >= words and sum(w.islower() for w in found) * 2 >= len(found)


def _is_echo(text, terms):
    """Three or more glossary terms and nothing else: the model repeating its prompt."""
    rest, count = letters(text), 0
    for term in sorted((letters(t) for t in terms), key=len, reverse=True):
        if term:
            count += rest.count(term)
            rest = rest.replace(term, "\0")
    return count >= 3 and not rest.strip("\0")


def drop_reason(segment, config) -> str | None:
    """Why this segment is left out of the record, or None to keep it."""
    text = segment.text.strip()
    if segment.no_speech_prob > config.max_no_speech_prob:
        return "no_speech_prob"
    if segment.avg_logprob < config.min_avg_logprob:
        return "avg_logprob"
    if _is_stock(text, config.drop_phrases):
        return "stock_phrase"
    if config.language == "ja" and config.drop_foreign_words and (
            _is_stock(text, _ENGLISH_STOCK) or _is_foreign(text, config.drop_foreign_words)):
        return "english"
    if _is_echo(text, config.terms):
        return "term_echo"
    return None


def _fold(text):
    return re.sub("ー+", "ー", letters(text))  # "えーーと" is "えーと"


def is_filler(text: str, fillers) -> bool:
    """True if every part between punctuation marks is a filler. Short is not enough:
    "了解" or "反対" must stay."""
    known = {_fold(f) for f in fillers}
    parts = [_fold(part) for part in re.split(r"[\s、。,.!?！？…・]+", text)]
    return all(part in known for part in parts if part)


def join(first: str, second: str) -> str:
    # no space after Japanese punctuation; elsewhere one keeps two utterances apart
    glue = "" if first.endswith(("。", "、", "？", "！")) and not second[:1].isascii() else " "
    return first + glue + second


def paragraphs(rows, gap_sec: float):
    """rows are (started_at, ended_at, speaker, text) in any order.
    Returns (started_at, speaker, text), in speaking order."""
    found = []  # [started_at, ended_at, speaker, text]
    for start, end, speaker, text in sorted(rows):
        last = found[-1] if found else None
        if last and gap_sec > 0 and last[2] == speaker and start - last[1] <= gap_sec:
            last[1], last[3] = max(last[1], end), join(last[3], text)
        else:
            found.append([start, end, speaker, text])
    return [(start, speaker, text) for start, _, speaker, text in found]
