from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .code_runner import deterministic_repair, test_candidate


@dataclass(frozen=True)
class Validation:
    ok: bool
    answer: str
    reason: str = ""


REFUSAL = re.compile(r"\b(I (?:cannot|can't|won't)|unable to assist|as an AI)\b", re.I)
FENCE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.I | re.S)
ENTITY = re.compile(
    r"\s*(.+?)\s+\((PERSON|ORG|ORGANIZATION|LOCATION|LOC|DATE)\)\s*(?:,|$)",
    re.I,
)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
EXPLICIT_DATE = re.compile(
    rf"\b(?:{MONTHS})\s+\d{{1,2}}(?:,\s*|\s+)\d{{4}}\b|"
    rf"\b(?:{MONTHS})\s+\d{{4}}\b|\b(?:19|20)\d{{2}}\b",
    re.I,
)
PROJECT_PATTERNS = (
    re.compile(r"\b(?:Project|Programme|Program|Mission|Initiative)\s+[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\b"),
    re.compile(r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\s+(?:programme|program|project|mission|initiative)\b"),
)


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
    return text.strip()


def _normalize_final_marker(answer: str, label: str) -> str:
    """Normalize common Markdown headings while preserving the model's content."""
    pattern = re.compile(
        rf"(?mi)^\s*(?:\#{{1,6}}\s*)?(?:\*\*|__)?{re.escape(label)}\s*:\s*"
        rf"(?:\*\*|__)?\s*(?P<value>.*)$"
    )
    match = pattern.search(answer)
    if not match:
        return answer
    value = match.group("value").strip()
    if not value:
        following = answer[match.end():].lstrip()
        next_line = following.splitlines()[0].strip() if following else ""
        if next_line:
            value = next_line
    if not value:
        return answer
    normalized = f"{label}: {value}"
    return answer[:match.start()] + normalized + answer[match.end():]


def _requested_function(prompt: str) -> str | None:
    patterns = (
        r"\bdef\s+([A-Za-z_]\w*)\s*\(",
        r"\bsignature\s+`?([A-Za-z_]\w*)\s*\(",
        r"\bfunction\s+(?:named|called)\s+`?([A-Za-z_]\w*)",
    )
    for pattern in patterns:
        match = re.search(pattern, prompt, re.I)
        if match:
            return match.group(1)
    return None


def _requested_language(prompt: str, fence_language: str = "") -> str:
    aliases = {
        "py": "python", "python": "python", "js": "javascript", "javascript": "javascript",
        "ts": "typescript", "typescript": "typescript", "java": "java", "c++": "c++",
        "cpp": "c++", "c#": "c#", "csharp": "c#", "go": "go", "golang": "go",
        "rust": "rust", "ruby": "ruby",
    }
    explicit = re.search(r"\b(Python|JavaScript|TypeScript|Java|C\+\+|C#|Go|Golang|Rust|Ruby)\b", prompt, re.I)
    value = explicit.group(1).lower() if explicit else fence_language.lower()
    return aliases.get(value, value or "python")


def _balanced_delimiters(code: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    quote = ""
    escaped = False
    for char in code:
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {'"', "'", "`"}:
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack and not quote


def _validate_code(prompt: str, answer: str) -> Validation:
    matches = list(FENCE.finditer(answer))
    if len(matches) != 1:
        return Validation(False, answer, "expected exactly one complete code block")
    match = matches[0]
    if answer[:match.start()].strip() or answer[match.end():].strip():
        return Validation(False, answer, "unexpected prose outside the code block")
    fence_language, code = match.group(1), match.group(2).strip()
    language = _requested_language(prompt, fence_language)
    required = _requested_function(prompt)
    if language != "python":
        if not code or not _balanced_delimiters(code):
            return Validation(False, answer, f"incomplete or structurally invalid {language} code")
        if required and not re.search(rf"\b{re.escape(required)}\b", code):
            return Validation(False, answer, f"missing requested function {required}")
        return Validation(True, f"```{fence_language or language}\n{code}\n```")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return Validation(False, answer, f"invalid Python syntax: {exc.msg}")
    functions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if required and required not in functions:
        return Validation(False, answer, f"missing requested function {required}")
    if not functions:
        return Validation(False, answer, "no top-level function found")
    selected = required or next(iter(functions))
    semantic = test_candidate(prompt, selected, answer)
    if semantic is not None and not semantic[0]:
        repaired = deterministic_repair(prompt)
        if repaired is not None:
            repaired_semantic = test_candidate(prompt, selected, repaired)
            if repaired_semantic is not None and repaired_semantic[0]:
                return Validation(True, repaired)
        return Validation(False, f"```python\n{code}\n```", "semantic tests failed: " + semantic[1])
    return Validation(True, f"```python\n{code}\n```")


def _validate_ner(prompt: str, answer: str) -> Validation:
    pieces = re.split(r"\bfrom:\s*", prompt, maxsplit=1, flags=re.I)
    source = pieces[-1]
    entries: list[tuple[int, str, str]] = []
    position = 0
    while position < len(answer):
        match = ENTITY.match(answer, position)
        if not match:
            return Validation(False, answer, "invalid NER entry or additional prose")
        surface = match.group(1).strip(" \n\t,")
        label = match.group(2).upper()
        label = {"ORG": "ORGANIZATION", "LOC": "LOCATION"}.get(label, label)
        index = source.find(surface)
        if index < 0:
            return Validation(False, answer, f"entity is not an exact source span: {surface}")
        if label == "DATE" and re.fullmatch(r"\d{4}", surface):
            expanded = re.search(
                rf"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+{re.escape(surface)}\b",
                source,
                re.I,
            )
            if expanded and expanded.start() <= index:
                surface = expanded.group(0)
                index = expanded.start()
        if re.search(r"\b(programme|program|project|mission|initiative)\b", surface, re.I):
            label = "ORGANIZATION"
        entries.append((index, surface, label))
        position = match.end()
    if not entries:
        return Validation(False, answer, "no entities found")
    for date_match in EXPLICIT_DATE.finditer(source):
        if not any(index <= date_match.start() < index + len(surface) for index, surface, label in entries if label == "DATE"):
            entries.append((date_match.start(), date_match.group(0), "DATE"))
    for pattern in PROJECT_PATTERNS:
        for project_match in pattern.finditer(source):
            if not any(
                index == project_match.start() and surface.lower() == project_match.group(0).lower()
                for index, surface, _ in entries
            ):
                entries.append((project_match.start(), project_match.group(0), "ORGANIZATION"))
    entries.sort(key=lambda item: item[0])
    normalized = ", ".join(f"{surface} ({label})" for _, surface, label in entries)
    return Validation(True, normalized)


def _bullet_requirement(prompt: str) -> int | None:
    match = re.search(r"\b(\d+)\s+bullet", prompt, re.I)
    if match:
        return int(match.group(1))
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    match = re.search(r"\b(one|two|three|four|five)\s+bullet", prompt, re.I)
    return words[match.group(1).lower()] if match else None


def _allowed_sentiment_labels(prompt: str) -> set[str]:
    """Extract the explicit label list, excluding later explanatory prose."""
    label = r"positive|negative|mixed|neutral"
    match = re.search(
        rf"\b(?:as|using)\s+((?:{label})(?:\s*,\s*(?:{label}))*(?:\s*,?\s*or\s+(?:{label}))?)"
        rf"(?=\s+and\s+(?:give|provide|explain|justify)|\s*[:.]|$)",
        prompt,
        re.I,
    )
    if not match:
        return set()
    return set(re.findall(rf"\b(?:{label})\b", match.group(1), re.I))


def _validate_summary(prompt: str, answer: str) -> Validation:
    required_bullets = _bullet_requirement(prompt)
    per_bullet_limit: int | None = None
    if required_bullets is not None:
        lines = [line for line in answer.splitlines() if line.strip()]
        bullets = [line for line in lines if re.match(r"^\s*[-*•]\s+", line)]
        if len(bullets) != required_bullets or len(lines) != required_bullets:
            return Validation(False, answer, f"expected exactly {required_bullets} bullet points")
        per_bullet_match = re.search(
            r"\beach\s+(?:no longer than|(?:at )?most|maximum|max)\s+(\d+)\s+words?\b",
            prompt,
            re.I,
        )
        if per_bullet_match:
            limit = int(per_bullet_match.group(1))
            per_bullet_limit = limit
            compacted: list[str] = []
            for bullet in bullets:
                body = re.sub(r"^\s*[-*•]\s+", "", bullet).strip()
                words = body.split()
                if len(words) > limit + 2:
                    return Validation(False, answer, f"a bullet exceeds {limit} words")
                if len(words) > limit:
                    body = " ".join(words[:limit]).rstrip(".,;:") + "."
                compacted.append("- " + body)
            answer = "\n".join(compacted)
    sentence_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    sentence_match = re.search(
        r"\bexactly\s+(one|two|three|four|five|\d+)\s+sentences?\b",
        prompt,
        re.I,
    )
    if not sentence_match:
        sentence_match = re.search(
            r"\bin\s+(one|two|three|four|five|\d+)\s+sentences?\b",
            prompt,
            re.I,
        )
    if sentence_match:
        value = sentence_match.group(1).lower()
        required_sentences = sentence_words.get(value, int(value) if value.isdigit() else 0)
        terminal_marks = re.findall(r"[.!?]+(?:[\"')\]]+)?(?=\s|$)", answer.strip())
        actual_sentences = len(terminal_marks) or 1
        if actual_sentences != required_sentences:
            return Validation(False, answer, f"expected exactly {required_sentences} sentences")
    word_match = re.search(r"\b(?:at most|maximum|max)\s+(\d+)\s+words?\b", prompt, re.I)
    if word_match and per_bullet_limit is None and len(answer.split()) > int(word_match.group(1)):
        return Validation(False, answer, f"exceeds {word_match.group(1)} words")
    return Validation(True, answer.strip())


def validate(category: str, prompt: str, raw_answer: str) -> Validation:
    answer = _strip_thinking(raw_answer)
    if not answer:
        return Validation(False, "", "empty response")
    if REFUSAL.search(answer):
        return Validation(False, answer, "response looks like a refusal")
    if category in {"code_debug", "code_generation"}:
        return _validate_code(prompt, answer)
    if category == "sentiment":
        label_match = re.search(r"\b(positive|negative|mixed|neutral)\b", answer, re.I)
        if not label_match:
            return Validation(False, answer, "expected a sentiment label and reason")
        label = label_match.group(1).lower()
        allowed = {item.lower() for item in _allowed_sentiment_labels(prompt)}
        if allowed and label not in allowed:
            if label == "mixed" and "neutral" in allowed:
                label = "neutral"
            else:
                return Validation(False, answer, f"label {label} was not offered by the task")
        reason_match = re.search(r"(?:justification|reason)\s*:\s*(.+)", answer, re.I | re.S)
        if reason_match:
            reason = reason_match.group(1).strip()
        elif " - " in answer:
            reason = answer.split(" - ", 1)[1].strip()
        else:
            reason = answer[label_match.end() :].strip(" \n:-")
        reason = re.split(r"(?<=[.!?])\s+", reason, maxsplit=1)[0].strip()
        if not reason:
            return Validation(False, answer, "sentiment reason is missing")
        return Validation(True, f"{label} - {reason}")
    if category == "ner":
        return _validate_ner(prompt, answer)
    if category == "summary":
        return _validate_summary(prompt, answer)
    if category == "math":
        answer = _normalize_final_marker(answer, "Final answer")
        if re.search(r"\b(wait\s*[—-]?|contradiction|recalculate|let(?:'s| us) recalculate)\b", answer, re.I):
            return Validation(False, answer, "response contradicts or reopens its stated final answer")
        match = re.search(r"(?mi)^Final answer:[ \t]*\S.*$", answer)
        if not match:
            return Validation(False, answer, "missing complete same-line Final answer")
        if re.search(r"\bend(?:ing)?\s+with\b.{0,50}\bFinal answer\b", prompt, re.I | re.S):
            return Validation(True, answer)
        lines = answer.splitlines()
        final_index = next(index for index, line in enumerate(lines) if re.match(r"^Final answer:[ \t]*\S", line, re.I))
        final_line = lines.pop(final_index).strip()
        rest = "\n".join(lines).strip()
        return Validation(True, final_line + ("\n\n" + rest if rest else ""))
    if category == "logic":
        answer = _normalize_final_marker(answer, "Final solution")
        match = re.search(r"(?mi)^Final solution:[ \t]*\S.*$", answer)
        if not match:
            return Validation(False, answer, "missing complete Final solution line")
        if re.search(r"\bend(?:ing)?\s+with\b.{0,50}\bFinal solution\b", prompt, re.I | re.S):
            return Validation(True, answer)
        lines = answer.splitlines()
        final_index = next(index for index, line in enumerate(lines) if re.match(r"^Final solution:[ \t]*\S", line, re.I))
        final_line = lines.pop(final_index).strip()
        rest = "\n".join(lines).strip()
        return Validation(True, final_line + ("\n" + rest if rest else ""))
    return Validation(True, answer)
