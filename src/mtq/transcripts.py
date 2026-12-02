"""Clean up speech-recognition transcripts of voice-mode questions before answering.

Two steps, both optional:

1. ``strip_fillers`` deterministically removes laughter ("ha ha", "hehehe") and filler
   words ("uh", "um", "uh-huh") that the server inserts into the recordings.
2. ``TranscriptRepair`` asks the local chat model to undo recognition errors such as
   sound-alike words and misspelled names and terms.

The model's rewrite is never taken as a whole. A live run showed Ministral reordering
options, "correcting" distractors into true statements and replacing names, which
changes the answer. Only word-level edits that look like a recognition fix are kept:
each changed span of up to three words must be spelled similarly to the original
span. Insertions, deletions and rewordings are dropped, and a failed or late repair
keeps the cleaned transcript.
"""

import json
import re
import time
from difflib import SequenceMatcher

MAX_EDIT_WORDS = 3
MIN_EDIT_SIMILARITY = 0.6
_OPTION_PREFIX = re.compile(r"^\s*option\s*\d+\s*[:.)\-]\s*", re.IGNORECASE)

_LAUGH = r"(?:hah|heh|ha|ho)"  # Bare "he" is left alone: it is usually the pronoun.
_PATTERNS = (
    # Two or more laugh syllables in a row: "ha ha", "Heh heh.", "ha-ha", "Ha ha ha ha ha!".
    re.compile(rf"\b{_LAUGH}(?:[\s,!.\-]+{_LAUGH})+\b", re.IGNORECASE),
    # Laughter written as one word: "hahaha", "Hehehehe", "heh".
    re.compile(r"\b(?:(?:ha){2,}h?|(?:he){2,}h?|heh)\b", re.IGNORECASE),
    # Filler words anywhere; "uh-huh" first so that "uh" does not split it.
    re.compile(r"\b(?:uh-huh|uh|uhm|umm|um|erm|hmm+|mhm|mm+)\b", re.IGNORECASE),
)
# A single "Ha," only counts as laughter at the very start ("Ha, 625.").
_LEADING_LAUGH = re.compile(r"^\s*(?:hah|heh|ha)\b(?=\s*[,!.?]|\s*$)", re.IGNORECASE)


def strip_fillers(text: str) -> str:
    """Remove laughter and filler words, then tidy the punctuation they leave behind."""
    original = text.strip()
    cleaned = _LEADING_LAUGH.sub("", original)
    for pattern in _PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    # Removing "Haha" from "Haha ha, ..." can leave a single laugh at the new start.
    cleaned = _LEADING_LAUGH.sub("", cleaned.lstrip(" ,.!?"))
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])[\s,.!?;:]*[.!?,]+", r"\1", cleaned)
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r"^[\s,.!?;:\-]+", "", cleaned)
    cleaned = re.sub(r"[\s,;:\-]+$", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if cleaned and cleaned != original and original[:1].isupper():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _prompt(category, question, options):
    lines = [f"Option {index}: {text}" for index, text in enumerate(options, 1)]
    return (
        "You repair speech-recognition transcripts of a multiple-choice quiz question that a "
        "synthetic voice read aloud. The recordings contain inserted noise such as laughter "
        "and filler words. The recognizer also confuses words that sound alike, misspells "
        "names and technical terms, and writes numbers and mathematics as spoken words.\n\n"
        f"Category: {category or 'unknown'}\n"
        f"Question: {question}\n" + "\n".join(lines) + "\n\n"
        "Correct only the spelling of words the recognizer misheard, such as a name, term "
        "or word written as a sound-alike (for example 'Platinism' for Platonism).\n"
        "- Copy every other word exactly. Do not reword, shorten, extend or explain.\n"
        "- Several options are deliberately wrong. Never make an option more correct, "
        "never replace a name with a different one, and never answer the question.\n"
        "- Keep each option at its position. Never reorder, merge or drop options; keep "
        "an empty option empty.\n"
        "- Plain text only: no Markdown, quotation marks or option labels.\n"
        f'Return only a JSON object with "question" and "options", a list of exactly '
        f"{len(options)} strings in the same order."
    )


def _word_key(word):
    return re.sub(r"[^\w]", "", word.casefold())


def merge_word_edits(original: str, repaired: str):
    """Keep only the repair's edits that look like recognition fixes.

    Returns the merged text and the numbers of accepted and rejected edits. An edit is
    a replaced span; it is accepted when both sides have at most ``MAX_EDIT_WORDS``
    words and their letters are at least ``MIN_EDIT_SIMILARITY`` alike, as in
    'Cast grain' -> 'Cassegrain' or 'Hicksos' -> 'Hyksos'. Inserted and deleted words
    are always rejected.
    """
    source = original.split()
    target = _OPTION_PREFIX.sub("", repaired).replace("*", "").split()
    matcher = SequenceMatcher(None, [_word_key(w) for w in source],
                              [_word_key(w) for w in target], autojunk=False)
    merged, accepted, rejected = [], 0, 0
    for operation, i1, i2, j1, j2 in matcher.get_opcodes():
        if operation == "equal":
            merged += source[i1:i2]  # Same letters: keep the original casing and punctuation.
            continue
        before = "".join(_word_key(w) for w in source[i1:i2])
        after = "".join(_word_key(w) for w in target[j1:j2])
        if (operation == "replace" and before and after
                and i2 - i1 <= MAX_EDIT_WORDS and j2 - j1 <= MAX_EDIT_WORDS
                and SequenceMatcher(None, before, after).ratio() >= MIN_EDIT_SIMILARITY):
            merged += target[j1:j2]
            accepted += 1
        else:
            merged += source[i1:i2]
            rejected += 1
    return " ".join(merged), accepted, rejected


class TranscriptRepair:
    """Strip fillers and optionally repair a transcribed question with the chat model."""

    name = "transcript_repair"

    def __init__(self, llm=None, *, strip=True, seconds=8.0, max_tokens=512):
        if seconds <= 0 or type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("seconds and max_tokens must be positive")
        self.llm = llm
        self.strip = strip
        self.seconds = seconds
        self.max_tokens = max_tokens

    def configuration(self):
        return {"strip_fillers": self.strip,
                "llm_model": getattr(self.llm, "model", None) if self.llm is not None else None,
                "seconds": self.seconds, "max_tokens": self.max_tokens}

    def _ask_model(self, category, texts, timeout):
        count = len(texts) - 1
        schema = {"type": "object", "properties": {
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"},
                        "minItems": count, "maxItems": count}},
            "required": ["question", "options"], "additionalProperties": False}
        raw = self.llm.generate(_prompt(category, texts[0], texts[1:]), timeout=timeout,
                                format_schema=schema, max_tokens=self.max_tokens,
                                temperature=0)
        parsed = json.loads(raw)
        if (not isinstance(parsed, dict) or not isinstance(parsed.get("question"), str)
                or not isinstance(parsed.get("options"), list)
                or len(parsed["options"]) != count
                or not all(isinstance(text, str) for text in parsed["options"])):
            raise ValueError("Malformed transcript repair")
        return [parsed["question"].strip(), *(text.strip() for text in parsed["options"])]

    def apply(self, question, *, timeout):
        """Return the question with cleaned or repaired text, and details for the trace."""
        options = question["options"]
        texts = [question["text"], *(option["text"] for option in options)]
        details = {}
        if self.strip:
            # Keep the raw text when it was nothing but noise, so an option is never dropped.
            texts = [strip_fillers(text) or text for text in texts]
            details["cleaned_question"], details["cleaned_options"] = texts[0], texts[1:]
        if self.llm is not None:
            budget = min(self.seconds, timeout)
            started = time.monotonic()
            if budget <= 0:
                details["repair_status"] = "no_time"
            else:
                try:
                    repaired = self._ask_model(question.get("category"), texts, budget)
                except TimeoutError:
                    details["repair_status"] = "timeout"
                except Exception as exc:  # Any model or parsing failure keeps the cleaned text.
                    details["repair_status"] = "failed"
                    details["repair_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                else:
                    accepted, edits, rejected = [], 0, 0
                    for original, new in zip(texts, repaired):
                        if not original:
                            accepted.append(original)  # Never invent an option.
                            continue
                        merged, kept, dropped = merge_word_edits(original, new)
                        accepted.append(merged if merged else original)
                        edits, rejected = edits + kept, rejected + dropped
                    originals = {text.casefold() for text in texts[1:]}
                    if len({text.casefold() for text in accepted[1:]}) < len(originals):
                        accepted[1:] = texts[1:]  # A repair must not merge distinct options.
                    details["repair_status"] = "repaired" if accepted != texts else "unchanged"
                    details["accepted_edits"], details["rejected_edits"] = edits, rejected
                    details["model_question"], details["model_options"] = repaired[0], repaired[1:]
                    texts = accepted
            details["repair_seconds"] = round(time.monotonic() - started, 3)
        details["question_text"], details["option_texts"] = texts[0], texts[1:]
        repaired_question = {**question, "text": texts[0],
                             "options": [{**option, "text": text}
                                         for option, text in zip(options, texts[1:])]}
        return repaired_question, details
