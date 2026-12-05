"""The submitted review: the format the prompt states, checked before anything is graded."""

import json
import re
import unicodedata

from pydantic import BaseModel

LIMITS = {"title": (20, 120), "explanation": (150, 1800)}
"""Each field's limits as (words, characters), the ones in the schema the prompt shows."""

MARKDOWN_BLOCK = re.compile(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|```|~~~|\|)")
MARKUP = re.compile(r"<!--|</?[A-Za-z][^>]*>|!?\[[^\]]*\]\s*[\[(]|\[\^|https?://|www\.")


class Concern(BaseModel):
    title: str
    explanation: str


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON value: {value}")


def check_text(field: str, text: object) -> None:
    words, characters = LIMITS[field]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{field} is empty or not a string")
    if len(text) > characters or len(text.split()) > words:
        raise ValueError(f"{field} is over {words} words or {characters} characters")
    if any(unicodedata.category(char).startswith("C") and char != "\n" for char in text):
        raise ValueError(f"{field} has control or invisible characters")
    paragraphs = text.split("\n\n")
    if field == "title" and "\n" in text:
        raise ValueError("title spans more than one line")
    if field == "explanation" and (len(paragraphs) > 2 or any(not p.strip() or "\n" in p for p in paragraphs)):
        raise ValueError("explanation is not one or two paragraphs")
    if MARKDOWN_BLOCK.search(text):
        raise ValueError(f"{field} uses Markdown blocks, not prose")
    if MARKUP.search(text):
        raise ValueError(f"{field} has HTML, links or footnotes")


def parse_review(text: str) -> list[Concern]:
    """The review's concerns, or ValueError naming the first rule it breaks. Any number of concerns
    is accepted, including none. Nothing is repaired or truncated."""
    try:
        answer = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except RecursionError as error:
        raise ValueError("JSON is nested too deeply") from error
    if not isinstance(answer, dict) or set(answer) != {"concerns"}:
        raise ValueError('the answer is not an object with exactly one key, "concerns"')
    concerns = answer["concerns"]
    if not isinstance(concerns, list):
        raise ValueError("concerns is not a list")
    for index, concern in enumerate(concerns, 1):
        if not isinstance(concern, dict) or set(concern) != set(LIMITS):
            raise ValueError(f"concern {index} is not an object with exactly a title and an explanation")
        for field in LIMITS:
            try:
                check_text(field, concern[field])
            except ValueError as error:
                raise ValueError(f"concern {index}: {error}") from error
    return [Concern(**concern) for concern in concerns]


def render(concerns: list[Concern]) -> str:
    """The review as the grader reads it: numbered concerns, text unchanged."""
    return "\n\n".join(
        f"Concern {index}: {concern.title}\n\n{concern.explanation}" for index, concern in enumerate(concerns, 1)
    )
