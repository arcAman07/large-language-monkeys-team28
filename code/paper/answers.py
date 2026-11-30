"""Extract numeric GSM8K answers and normalize Minerva-format MATH answers."""

from fractions import Fraction
from functools import lru_cache
import re

from common import final_answer

MINERVA = re.compile(r"Final Answer: The final answer is\s*(.*?)(?:\.\s*I hope it is correct\.|$|[\r\n])")
FRAC = re.compile(r"(-?)\\[dt]?frac\{(-?\d+)\}\{(-?\d+)\}")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?")
THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
UNITS = re.compile(r"(?i)\s*(?:square )?(dollars?|ways?|units?|inches?|meters?|feet|degrees?|minutes?|hours?|cm|mph)\.?\s*$")


def boxed(text: str) -> str | None:
    start = max(text.rfind(r"\boxed{"), text.rfind(r"\fbox{"))
    if start < 0:
        return None
    opening = text.index("{", start)
    depth = 1
    for i in range(opening + 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1:i]
    return None


@lru_cache(maxsize=65_536)
def normalize_math(answer: str) -> str | None:
    answer = answer.strip().rstrip(".").strip()
    content = boxed(answer)
    if content is not None:
        answer = content
    answer = answer.rsplit("=", 1)[-1]
    answer = re.sub(r"\\(?:text|textbf|mathrm)\{([^{}]*)\}", r"\1", answer)
    answer = UNITS.sub("", answer)
    for fragment in (r"\left", r"\right", r"\,", r"\!", r"\;", r"\(", r"\)", r"\[", r"\]", "$"):
        answer = answer.replace(fragment, "")
    answer = re.sub(r"\s+", "", answer)
    answer = re.sub(r"\\[dt]?frac(\d)(\d)", r"\\frac{\1}{\2}", answer)
    if THOUSANDS.fullmatch(answer):
        answer = answer.replace(",", "")
    fraction = FRAC.fullmatch(answer)
    try:
        if fraction:
            sign = -1 if fraction[1] == "-" else 1
            return str(sign * Fraction(int(fraction[2]), int(fraction[3])))
        if NUMBER.fullmatch(answer):
            return str(Fraction(answer))
    except (ValueError, ZeroDivisionError):
        return None
    return answer or None


def extract_answer(task: str, solution: str) -> str | None:
    if task == "GSM8K":
        return final_answer(solution)
    if task != "MATH":
        raise ValueError(f"Math answer selection does not support {task}")
    match = MINERVA.search(solution)
    return normalize_math(match[1]) if match else None
