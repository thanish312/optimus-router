from __future__ import annotations

import ast
import itertools
import json
import math
import re
from dataclasses import dataclass
from typing import Any


MATH_EXPRESSION_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "expression": {"type": "string"},
                    "unit": {"type": "string"},
                },
                "required": ["name", "expression", "unit"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}

MOTION_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {"type": "number"},
        },
        "b": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {"type": "number"},
        },
    },
    "required": ["a", "b"],
    "additionalProperties": False,
}

REVENUE_SCHEMA = {
    "type": "object",
    "properties": {
        "periods": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "value": {"type": "number"},
                },
                "required": ["label", "value"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["periods"],
    "additionalProperties": False,
}

NER_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["PERSON", "ORGANIZATION", "LOCATION", "DATE"],
                    },
                },
                "required": ["text", "type"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}

LOGIC_SCHEMA = {
    "type": "object",
    "properties": {
        "subjects": {"type": "array", "items": {"type": "string"}},
        "values": {"type": "array", "items": {"type": "string"}},
        "all_different": {"type": "boolean"},
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "operator": {"type": "string", "enum": ["eq", "neq"]},
                    "value": {"type": "string"},
                },
                "required": ["subject", "operator", "value"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["subjects", "values", "all_different", "constraints"],
    "additionalProperties": False,
}


EXPRESSION_BASE = (
    "Translate the task into one independently executable arithmetic expression per requested numeric "
    "quantity; do not calculate values yourself. Expressions may contain only numeric literals, +, -, "
    "*, /, **, parentheses, and round/min/max/abs. Use no variables, currency symbols, commas, prose, or "
    "units inside expressions. Use descriptive snake_case names and put display units separately. "
    "Percent results must be percentage points, so 12 means 12%. Clock times must be minutes after "
    "midnight. Include every and only requested quantity. Never copy numbers from the example. "
)

EXPRESSION_EXAMPLES = {
    "stock": (
        "Analogous structure only: start 1000, sell 20%, add 50, ship 100 -> "
        "1000*(1-20/100)+50-100. Apply the new task's operation order and numbers."
    ),
    "ratio_cost": (
        "Analogous structure only: 3/4 cup serves 12, need 18, price 2 per cup -> amount "
        "(3/4)*(18/12), cost (3/4)*(18/12)*2. Use the new task's numbers."
    ),
    "discount_tax": (
        "Analogous structure only: price 200, discount 10%, then tax 5% -> "
        "200*(1-10/100)*(1+5/100). Respect the new task's operation order."
    ),
    "simple_interest": (
        "Use simple interest principal*rate/100*time and total principal+interest with task values."
    ),
    "fraction_capacity": (
        "If fraction f of capacity equals a, capacity is a/f and amount needed is a/f-a."
    ),
    "unit_conversion": (
        "Convert each quantity to the requested unit inside its expression before adding."
    ),
    "generic": "Build the shortest literal expressions that preserve the stated operation order.",
}

MOTION_SYSTEM = (
    "Extract two numeric arrays only; do no meeting arithmetic. Each array is exactly "
    "[start_hour, start_minute, start_position_km, signed_speed_kmh]. Array a is the first traveler "
    "mentioned and b is the second. For following on the same route, both positions are 0 and speeds "
    "are positive. For opposite ends, put a's departure point at 0, b at the stated separation, make "
    "motion from a toward b positive, and the opposite direction negative. Preserve both clocks."
)

REVENUE_SYSTEM = (
    "Extract only the chronological revenue period labels and literal numeric revenue values. Remove "
    "currency symbols and thousands separators. Do not calculate averages, changes, or forecasts."
)

NER_SYSTEM = (
    "Extract every explicit named entity using its exact complete source span and source order. Include "
    "every date and deadline year. Do not include leading prepositions. Use only PERSON, ORGANIZATION, "
    "LOCATION, DATE. Named programmes, projects, missions, initiatives, universities, companies, and "
    "agencies are ORGANIZATION. Do not shorten names. Return structured entities only."
)

LOGIC_SYSTEM = (
    "Translate the one-to-one assignment puzzle into complete declared subjects, complete declared "
    "values, all_different, and every direct eq/neq clue. Do not solve, infer, repair, or omit conflicts. "
    "Retain every value from the declaration even if clues repeat one value. Convert owner wording to the "
    "equivalent subject constraint. Return structured data only."
)


@dataclass(frozen=True)
class StructuredRequest:
    kind: str
    system: str
    schema: dict[str, Any]
    max_tokens: int


def math_kind(prompt: str) -> str:
    text = prompt.lower()
    if re.search(r"\b(catch(?:es|ing)?|overtake|meets?|head start|same route|opposite ends?)\b", text) and re.search(
        r"\b(?:km/h|mph|kilometres? per hour|miles? per hour)\b", text
    ):
        return "motion"
    if re.search(r"\b(revenue|month-over-month|quarter-over-quarter|growth rates?|forecast|project)\b", text):
        return "revenue"
    if re.search(r"\b(recipe|bakery|flour|loaves?|pancakes?|cookies?|muffins?|bars?|servings?)\b", text) and re.search(
        r"\b(cup|kilogram|kg|cost|price|per)\b", text
    ):
        return "ratio_cost"
    if re.search(r"\bsimple interest\b", text):
        return "simple_interest"
    if re.search(r"\b(discount|sales tax|tip)\b", text):
        return "discount_tax"
    if re.search(r"\b(stock|warehouse|depot|inventory|restock|units?)\b", text):
        return "stock"
    if re.search(r"\b(full|capacity)\b", text) and re.search(r"\b(tank|litres?|gallons?)\b", text):
        return "fraction_capacity"
    if re.search(r"\b(convert|kilomet|metres?|miles?|feet|inches)\b", text):
        return "unit_conversion"
    return "generic"


def structured_request(category: str, prompt: str) -> StructuredRequest | None:
    if category == "math":
        kind = math_kind(prompt)
        if kind == "motion":
            return StructuredRequest(kind, MOTION_SYSTEM, MOTION_SCHEMA, 128)
        if kind == "revenue":
            return StructuredRequest(kind, REVENUE_SYSTEM, REVENUE_SCHEMA, 256)
        return StructuredRequest(kind, EXPRESSION_BASE + EXPRESSION_EXAMPLES[kind], MATH_EXPRESSION_SCHEMA, 224)
    if category == "ner":
        return StructuredRequest("ner", NER_SYSTEM, NER_SCHEMA, 224)
    if category == "logic":
        return StructuredRequest("logic", LOGIC_SYSTEM, LOGIC_SCHEMA, 224)
    return None


def _stock_answer(prompt: str) -> str | None:
    start = re.search(
        r"\b(?:starts?|begins?)\s+with\s+([\d,]+(?:\.\d+)?)\s+([A-Za-z][A-Za-z -]{0,35}?)(?=[.,])",
        prompt,
        re.I,
    )
    if not start:
        return None
    value = float(start.group(1).replace(",", ""))
    unit = start.group(2).strip()
    operation = re.compile(
        r"(?P<dec>\b(?:sells?|sold|discards?|discarded|ships?|shipped|loses?|lost|removes?)\s+(?P<decv>\d+(?:\.\d+)?)\s*(?:%|percent))|"
        r"(?P<inc>\b(?:receives?|received)(?:\s+a)?(?:\s+shipment\s+of)?\s+(?P<incv>[\d,]+(?:\.\d+)?))|"
        r"(?P<add>\b(?:adds?|added|restocks?|restocked)(?:\s+by|\s+with)?\s+(?P<addv>[\d,]+(?:\.\d+)?))|"
        r"(?P<sub>\b(?:sells?|sold|ships?|shipped|discards?|discarded|removes?)\s+(?P<subv>[\d,]+(?:\.\d+)?)\s+(?!percent))",
        re.I,
    )
    count = 0
    for match in operation.finditer(prompt, start.end()):
        if match.group("dec"):
            value *= 1 - float(match.group("decv")) / 100
        elif match.group("inc"):
            value += float(match.group("incv").replace(",", ""))
        elif match.group("add"):
            value += float(match.group("addv").replace(",", ""))
        elif match.group("sub"):
            value -= float(match.group("subv").replace(",", ""))
        count += 1
    if count < 2:
        return None
    shown = _number(value)
    if abs(value - round(value)) < 1e-9:
        shown = f"{int(round(value)):,}"
    return f"Final answer: {shown} {unit} remain."


def _ratio_cost_answer(prompt: str) -> str | None:
    setup = re.search(
        r"\buses?\s+(\d+\s*/\s*\d+|\d+(?:\.\d+)?)\s+"
        r"(kilograms?|kg|cups?|liters?|litres?)\s+(?:of\s+([A-Za-z]+)\s+)?"
        r"(?:to make|for)\s+(\d+)\s+([A-Za-z]+)",
        prompt,
        re.I,
    )
    if not setup:
        return None

    def parsed(value: str) -> float:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            return float(numerator.strip()) / float(denominator.strip())
        return float(value)

    base_amount = parsed(setup.group(1))
    unit = setup.group(2)
    ingredient = setup.group(3) or "amount"
    base_count = float(setup.group(4))
    item = setup.group(5)
    targets = re.findall(rf"\b(?:for|make|required for)\s+(\d+)\s+{re.escape(item)}\b", prompt, re.I)
    price = re.search(
        rf"\b{re.escape(ingredient)}\s+costs?\s+\$?([\d,]+(?:\.\d+)?)\s+per\s+"
        rf"(?:{re.escape(unit)}|kilogram|kg|cup|liter|litre)\b",
        prompt,
        re.I,
    )
    if not targets or not price or base_count <= 0:
        return None
    target_count = float(targets[-1])
    required = base_amount * target_count / base_count
    cost = required * float(price.group(1).replace(",", ""))
    return (
        f"Final answer: {ingredient} required: {_number(required)} {unit}; "
        f"total {ingredient} cost: ${cost:,.2f}."
    )


def _positional_answer(prompt: str) -> str | None:
    declaration = re.search(
        r"\b(?:books?|items?)\s+((?:[A-Z]\s*,\s*)+[A-Z](?:\s*,?\s*and\s*[A-Z])?)\s+are arranged",
        prompt,
    )
    if not declaration:
        return None
    items = list(dict.fromkeys(re.findall(r"\b[A-Z]\b", declaration.group(1))))
    if not 2 <= len(items) <= 8:
        return None

    def valid(order: tuple[str, ...]) -> bool:
        positions = {item: index for index, item in enumerate(order)}
        for left, right in re.findall(r"\b([A-Z])\s+is immediately left of\s+([A-Z])\b", prompt):
            if positions[right] - positions[left] != 1:
                return False
        for right, left in re.findall(r"\b([A-Z])\s+is immediately right of\s+([A-Z])\b", prompt):
            if positions[right] - positions[left] != 1:
                return False
        for left, right in re.findall(r"\b([A-Z])\s+is (?:somewhere )?left of\s+([A-Z])\b", prompt):
            if positions[left] >= positions[right]:
                return False
        for right, left in re.findall(r"\b([A-Z])\s+is (?:somewhere )?right of\s+([A-Z])\b", prompt):
            if positions[right] <= positions[left]:
                return False
        for item in re.findall(r"\b([A-Z])\s+is at the right end\b", prompt):
            if order[-1] != item:
                return False
        for item in re.findall(r"\b([A-Z])\s+is at the left end\b", prompt):
            if order[0] != item:
                return False
        return True

    solutions = [order for order in itertools.permutations(items) if valid(order)]
    if not solutions:
        return "Final solution: inconsistent - no ordering satisfies every clue."
    rendered = [", ".join(order) for order in solutions]
    if len(solutions) == 1:
        return f"Final solution: {rendered[0]}. This ordering is unique."
    return "Final solution: underdetermined - valid orderings: " + " | ".join(rendered) + "."


def deterministic_answer(category: str, prompt: str) -> str | None:
    if category == "math":
        kind = math_kind(prompt)
        if kind == "stock":
            return _stock_answer(prompt)
        if kind == "ratio_cost":
            return _ratio_cost_answer(prompt)
    if category == "logic":
        return _positional_answer(prompt)
    return None


ALLOWED_EXPR_NODES = (
    ast.Expression,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.USub,
    ast.UAdd,
    ast.Call,
    ast.Name,
    ast.Load,
)
SAFE_EXPR_FUNCTIONS = {"round": round, "min": min, "max": max, "abs": abs}


def evaluate_expression(expression: str) -> float:
    expression = expression.replace("$", "").replace(",", "").strip()
    if not expression or len(expression) > 600:
        raise ValueError("invalid expression length")
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_EXPR_NODES):
            raise ValueError(f"disallowed expression node: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in SAFE_EXPR_FUNCTIONS:
            raise ValueError(f"unknown expression name: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_EXPR_FUNCTIONS:
                raise ValueError("disallowed expression call")
    value = float(eval(compile(tree, "<math-expression>", "eval"), {"__builtins__": {}}, SAFE_EXPR_FUNCTIONS))
    if not math.isfinite(value) or abs(value) > 1e15:
        raise ValueError("non-finite or extreme expression result")
    return value


def _number(value: float, decimals: int = 10) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".")


def _clock(total_minutes: float) -> str:
    total_seconds = int(round(total_minutes * 60)) % (24 * 3600)
    hour24, remainder = divmod(total_seconds, 3600)
    minute, second = divmod(remainder, 60)
    suffix = "AM" if hour24 < 12 else "PM"
    hour12 = hour24 % 12 or 12
    if second:
        return f"{hour12}:{minute:02d}:{second:02d} {suffix}"
    return f"{hour12}:{minute:02d} {suffix}"


def _render_value(value: float, unit: str) -> str:
    lower = unit.lower().strip()
    if "minutes_after_midnight" in lower or "minutes after midnight" in lower:
        return _clock(value)
    if lower in {"usd", "dollar", "dollars", "$"}:
        return f"${value:,.2f}"
    if lower in {"percent", "percentage", "%"}:
        return f"{_number(value, 3)}%"
    shown = _number(value)
    return shown + (f" {unit}" if unit else "")


def render_expressions(raw: str) -> str:
    data = json.loads(raw)
    entries = data.get("results")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 10:
        raise ValueError("expected 1-10 math results")
    names: set[str] = set()
    parts: list[str] = []
    for entry in entries:
        name = str(entry["name"]).strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ -]{0,63}", name) or name.lower() in names:
            raise ValueError("invalid or duplicate math result name")
        names.add(name.lower())
        value = evaluate_expression(str(entry["expression"]))
        unit = str(entry.get("unit", "")).strip()
        parts.append(f"{name.replace('_', ' ')}: {_render_value(value, unit)}")
    return "Final answer: " + "; ".join(parts)


def render_motion(raw: str) -> str:
    data = json.loads(raw)
    travelers = [data["a"], data["b"]]
    parsed: list[tuple[float, float, float]] = []
    for values in travelers:
        if not isinstance(values, list) or len(values) != 4:
            raise ValueError("each traveler requires four numeric slots")
        hour, minute, position, speed = (float(value) for value in values)
        if not (0 <= hour < 24 and 0 <= minute < 60):
            raise ValueError("invalid start clock")
        parsed.append((hour * 60 + minute, position, speed))
    (start_a, position_a, speed_a), (start_b, position_b, speed_b) = parsed
    denominator = speed_a - speed_b
    if abs(denominator) < 1e-12:
        raise ValueError("travelers do not meet")
    meeting = ((position_b - position_a) * 60 + speed_a * start_a - speed_b * start_b) / denominator
    if meeting + 1e-7 < max(start_a, start_b):
        raise ValueError("meeting occurs before a departure")
    position = position_a + speed_a * ((meeting - start_a) / 60)
    distance = position - position_a
    return f"Final answer: meeting time {_clock(meeting)}; distance from the first starting point {_number(distance)} km."


def render_revenue(raw: str, prompt: str) -> str:
    data = json.loads(raw)
    periods = data.get("periods")
    if not isinstance(periods, list) or not 2 <= len(periods) <= 24:
        raise ValueError("expected 2-24 revenue periods")
    labels = [str(item["label"]).strip() for item in periods]
    values = [float(item["value"]) for item in periods]
    if len(set(labels)) != len(labels) or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("invalid revenue series")
    growth = [(values[index] - values[index - 1]) / values[index - 1] for index in range(1, len(values))]
    parts: list[str] = []
    lower = prompt.lower()
    if "average" in lower or "mean revenue" in lower:
        parts.append(f"average revenue ${sum(values) / len(values):,.2f}")
    if re.search(r"growth|month-over-month|quarter-over-quarter|percentage change", lower):
        rendered = ", ".join(f"{labels[index]} {_number(rate * 100, 2)}%" for index, rate in enumerate(growth, 1))
        parts.append("growth rates " + rendered)
    if re.search(r"declin|decreas|fell|fall", lower):
        declined = [labels[index] for index, rate in enumerate(growth, 1) if rate < 0]
        parts.append("declining periods " + (", ".join(declined) if declined else "none"))
    if re.search(r"project|forecast|estimate", lower):
        if re.search(r"last|latest|most recent", lower) and "growth" in lower:
            projected_rate = growth[-1]
        else:
            projected_rate = sum(growth) / len(growth)
        projection = values[-1] * (1 + projected_rate)
        target = "next period"
        match = re.search(r"(?:project|forecast|estimate)(?:ed)?\s+(?:the\s+)?([A-Z][a-z]+|Q\d+)", prompt)
        if match:
            target = match.group(1)
        parts.append(f"projected {target} revenue ${projection:,.2f}")
    if not parts:
        raise ValueError("revenue request was not recognized")
    return "Final answer: " + "; ".join(parts) + "."


MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_PATTERN = re.compile(
    rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+(?:19|20)\d{{2}}\b|"
    rf"\b(?:{MONTHS})\s+\d{{1,2}}(?:,\s*|\s+)(?:19|20)\d{{2}}\b|"
    rf"\b(?:{MONTHS})\s+(?:19|20)\d{{2}}\b|\b(?:19|20)\d{{2}}\b",
    re.I,
)
LEADING_PREP = re.compile(r"^(?:on|in|at|by|before|after|during|since|until)\s+", re.I)
ORG_SUFFIX = re.compile(r"\s+(programme|program|project|mission|initiative)\b", re.I)
PROJECT_PATTERNS = (
    re.compile(r"\b(?:Project|Programme|Program|Mission|Initiative)\s+[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\b"),
    re.compile(r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\s+(?:programme|program|project|mission|initiative)\b"),
)


def _find_ci(source: str, text: str) -> tuple[int, str] | None:
    match = re.search(re.escape(text), source, re.I)
    return (match.start(), match.group(0)) if match else None


def render_ner(raw: str, prompt: str) -> str:
    data = json.loads(raw)
    entries: list[tuple[int, str, str]] = []
    for item in data.get("entities", []):
        label = str(item.get("type", "")).upper()
        if label not in {"PERSON", "ORGANIZATION", "LOCATION", "DATE"}:
            continue
        text = str(item.get("text", "")).strip(" \t\n,.;:'\"")
        if label == "DATE":
            match = DATE_PATTERN.search(text)
            if match:
                text = match.group(0)
        stripped = LEADING_PREP.sub("", text).strip()
        found = _find_ci(prompt, stripped) or _find_ci(prompt, text)
        if not found:
            continue
        index, surface = found
        if label == "ORGANIZATION":
            suffix = ORG_SUFFIX.match(prompt[index + len(surface) :])
            if suffix:
                surface += suffix.group(0)
        entries.append((index, surface, label))
    for match in DATE_PATTERN.finditer(prompt):
        if not any(label == "DATE" and index <= match.start() < index + len(surface) for index, surface, label in entries):
            entries.append((match.start(), match.group(0), "DATE"))
    for pattern in PROJECT_PATTERNS:
        for match in pattern.finditer(prompt):
            entries.append((match.start(), match.group(0), "ORGANIZATION"))
    unique: dict[tuple[int, str, str], tuple[int, str, str]] = {}
    for entry in entries:
        unique[(entry[0], entry[1].lower(), entry[2])] = entry
    ordered = sorted(unique.values(), key=lambda item: (item[0], -len(item[1]), item[2]))
    final: list[tuple[int, str, str]] = []
    for entry in ordered:
        if any(entry[0] == old[0] and entry[2] == old[2] and entry[1].lower() in old[1].lower() for old in final):
            continue
        final.append(entry)
    if not final:
        raise ValueError("no entities extracted")
    return ", ".join(f"{surface} ({label})" for _, surface, label in final)


def _filter_logic_constraints(prompt: str, data: dict[str, Any]) -> dict[str, Any]:
    sentences = [
        re.sub(r"^\s*\d+[.)]\s*", "", text).strip()
        for text in re.split(r"(?<=[.!?;])\s+|\n+", prompt)
        if text.strip()
    ]
    kept = []
    for constraint in data.get("constraints", []):
        subject = str(constraint.get("subject", "")).lower()
        value = str(constraint.get("value", "")).lower()
        for sentence in sentences:
            lower = sentence.lower()
            declaration = bool(re.search(r"\beach\b.*\bdifferent\b", lower)) or "no further clues" in lower
            if not declaration and subject in lower and value in lower:
                kept.append(constraint)
                break
    result = dict(data)
    result["constraints"] = kept
    if re.search(r"\beach\b.{0,160}\bdifferent\b", prompt, re.I | re.S):
        result["all_different"] = True
    return result


def render_logic(raw: str, prompt: str) -> str:
    data = _filter_logic_constraints(prompt, json.loads(raw))
    subjects = [str(value).strip() for value in data["subjects"]]
    values = [str(value).strip() for value in data["values"]]
    if data.get("all_different") is not True:
        raise ValueError("puzzle is not a supported all-different assignment")
    if not 1 <= len(subjects) <= 8 or len(subjects) != len(values):
        raise ValueError("invalid logic domains")
    if len(set(subjects)) != len(subjects) or len(set(values)) != len(values):
        raise ValueError("duplicate logic domains")
    solutions: list[dict[str, str]] = []
    for permutation in itertools.permutations(values):
        assignment = dict(zip(subjects, permutation))
        valid = True
        for constraint in data["constraints"]:
            subject = str(constraint["subject"]).strip()
            value = str(constraint["value"]).strip()
            if subject not in assignment or value not in values:
                raise ValueError("constraint references an unknown domain value")
            if constraint["operator"] == "eq" and assignment[subject] != value:
                valid = False
            elif constraint["operator"] == "neq" and assignment[subject] == value:
                valid = False
        if valid:
            solutions.append(assignment)
    if not solutions:
        return "Final solution: inconsistent - no assignment satisfies every clue."
    rendered = ["; ".join(f"{subject} → {solution[subject]}" for subject in subjects) for solution in solutions]
    if len(solutions) == 1:
        return f"Final solution: {rendered[0]}. This solution is unique."
    return "Final solution: underdetermined - valid assignments: " + " | ".join(rendered) + "."


def render_structured(kind: str, raw: str, prompt: str) -> str:
    if kind == "motion":
        return render_motion(raw)
    if kind == "revenue":
        return render_revenue(raw, prompt)
    if kind == "ner":
        return render_ner(raw, prompt)
    if kind == "logic":
        return render_logic(raw, prompt)
    return render_expressions(raw)


def category_prompt(category: str, prompt: str, base: str) -> str:
    if category == "code_debug" and re.search(r"duplicate", prompt, re.I) and re.search(r"once|distinct", prompt, re.I):
        return base + (
            " Maintain this invariant: seen records prior occurrences; emitted records duplicate values "
            "already appended. Append only when a value is in seen but not emitted."
        )
    if category == "code_generation" and re.search(r"merge.*interval", prompt, re.I | re.S) and re.search(
        r"not modify|without modifying|preserve", prompt, re.I
    ):
        return base + (
            " The original outer list and every nested interval must remain equal before and after the "
            "call, including endpoint updates. Sort independent copies or construct independent records."
        )
    return base
