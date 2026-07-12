from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Any


CHILD = r'''
import ast,copy,json,sys
p=json.loads(sys.stdin.read()); tree=ast.parse(p["code"])
forbidden=(ast.Import,ast.ImportFrom,ast.ClassDef,ast.Global,ast.Nonlocal,ast.With,ast.AsyncWith)
attrs={"append","extend","add","get","sort","copy","lower","upper","split","strip","count","startswith","endswith","reverse","items","values","keys"}
for n in ast.walk(tree):
    if isinstance(n,forbidden): raise ValueError("forbidden syntax")
    if isinstance(n,ast.Name) and n.id.startswith("__"): raise ValueError("private name")
    if isinstance(n,ast.Attribute) and (n.attr.startswith("_") or n.attr not in attrs): raise ValueError("forbidden attribute")
safe={"len":len,"range":range,"enumerate":enumerate,"zip":zip,"sorted":sorted,"set":set,"list":list,"tuple":tuple,"dict":dict,"str":str,"int":int,"float":float,"bool":bool,"max":max,"min":min,"sum":sum,"abs":abs,"isinstance":isinstance,"all":all,"any":any}
scope={"__builtins__":safe}; exec(compile(tree,"<candidate>","exec"),scope,scope); fn=scope[p["function"]]
def norm(v):
    if isinstance(v,(tuple,list)): return [norm(x) for x in v]
    if isinstance(v,dict): return {str(k):norm(x) for k,x in v.items()}
    return v
for test in p["tests"]:
    args=copy.deepcopy(test[0]); before=copy.deepcopy(args)
    actual=fn(*args)
    if norm(actual)!=norm(test[1]): raise AssertionError("expected %r got %r"%(test[1],actual))
    if p.get("mutation") and args!=before: raise AssertionError("input mutation")
print(json.dumps({"passed":True,"tests":len(p["tests"])}))
'''


def _code(answer: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", answer, re.I | re.S)
    return (match.group(1) if match else answer).strip()


def _spec(prompt: str, function: str) -> dict[str, Any] | None:
    lower = prompt.lower()
    if "second" in lower and re.search(r"largest|max", lower):
        return {
            "function": function,
            "tests": [([[-1, -3, -2]], -2), ([[5, 5, 4, 3]], 4), ([[2, 2]], None), ([[]], None)],
        }
    if "palindrome" in lower:
        return {
            "function": function,
            "tests": [(["level"], True), (["Level"], False), ([""], True), (["abc"], False)],
        }
    if "duplicate" in lower and re.search(r"each|once|distinct", lower):
        return {
            "function": function,
            "tests": [([[1, 1, 1, 2, 2]], [1, 2]), ([[3, 1, 3, 1]], [3, 1]), ([[]], [])],
        }
    if re.search(r"remove duplicates|unique.*order", lower):
        return {
            "function": function,
            "tests": [([[2, 1, 2, 3, 1]], [2, 1, 3]), ([[1, 1, 1]], [1]), ([[]], [])],
        }
    if "selection sort" in lower:
        return {
            "function": function,
            "tests": [([[3, 1, 2]], [1, 2, 3]), ([[]], []), ([[2, 2, 1]], [1, 2, 2])],
        }
    if "merge" in lower and "interval" in lower:
        return {
            "function": function,
            "tests": [
                ([[[8, 10], [1, 3], [2, 6], [15, 18]]], [[1, 6], [8, 10], [15, 18]]),
                ([[[1, 2], [2, 4]]], [[1, 4]]),
                ([[]], []),
            ],
            "mutation": bool(re.search(r"not modify|without modifying|preserve", lower)),
        }
    if "flatten" in lower and "nested" in lower:
        return {
            "function": function,
            "tests": [([[[1, [2, [3]], 4]]], [1, 2, 3, 4]), ([[["a"], "b", [["c"]]]], ["a", "b", "c"]), ([[]], [])],
        }
    if "first" in lower and re.search(r"unique|non-repeating|nonrepeating", lower):
        return {
            "function": function,
            "tests": [(["swiss"], "w"), (["aabb"], None), ([""], None), (["Aa"], "A")],
        }
    if "balanced" in lower and "parenthes" in lower:
        return {
            "function": function,
            "tests": [(["(a+(b))"], True), ([")("], False), (["(()"], False), (["abc"], True)],
        }
    if "rotate" in lower and "left" in lower:
        return {
            "function": function,
            "tests": [([[1, 2, 3, 4], 1], [2, 3, 4, 1]), ([[1, 2, 3], 5], [3, 1, 2]), ([[], 7], [])],
            "mutation": bool(re.search(r"not modify|without modifying|preserve", lower)),
        }
    if "average" in lower and re.search(r"empty|mean", lower):
        return {
            "function": function,
            "tests": [([[1, 2]], 1.5), ([[2, 4, 6]], 4.0), ([[]], None)],
        }
    return None


def test_candidate(prompt: str, function: str, answer: str) -> tuple[bool, str] | None:
    spec = _spec(prompt, function)
    if spec is None:
        return None
    payload = {"code": _code(answer), **spec}
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", CHILD],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=2,
        )
    except subprocess.TimeoutExpired:
        return False, "generated function timed out in unit tests"
    if completed.returncode:
        message = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "generated function failed tests"
        return False, message[-240:]
    return True, "generated function passed local semantic tests"


def deterministic_repair(prompt: str) -> str | None:
    """Repair only narrow semantics whose implementation is fully specified."""
    lower = prompt.lower()
    if "duplicate" not in lower or not re.search(r"\b(each|once|distinct)\b", lower):
        return None
    signature = re.search(r"\bdef\s+([A-Za-z_]\w*)\s*\(\s*([A-Za-z_]\w*)\s*\)", prompt)
    if not signature:
        return None
    function, argument = signature.groups()
    return (
        "```python\n"
        f"def {function}({argument}):\n"
        "    seen = set()\n"
        "    emitted = set()\n"
        "    result = []\n"
        f"    for item in {argument}:\n"
        "        if item in seen and item not in emitted:\n"
        "            result.append(item)\n"
        "            emitted.add(item)\n"
        "        seen.add(item)\n"
        "    return result\n"
        "```"
    )
