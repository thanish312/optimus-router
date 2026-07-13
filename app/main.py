from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeout, as_completed
from dataclasses import dataclass
from pathlib import Path

from .clients import (
    chat_completion,
    resolve_model,
    run_classifier,
    start_llama,
    stop_process,
    wait_for_llama,
)
from .config import Settings
from .helpers import category_prompt, deterministic_answer, render_structured, structured_request
from .routing import (
    CATEGORY_ORDER,
    PROMPTS,
    REMOTE_PROMPTS,
    Classification,
    combine_classification,
    exceeds_local_context,
    is_compound_math,
    max_tokens_for,
    remote_max_tokens,
    repair_system,
)
from .validators import Validation, validate


@dataclass(frozen=True)
class Task:
    index: int
    task_id: object
    prompt: str
    classification: Classification


@dataclass
class Candidate:
    task: Task
    answer: str = ""
    valid: bool = False
    failure: str = "not attempted"
    source: str = ""


def log(message: str) -> None:
    print(f"[optimus] {message}", file=sys.stderr, flush=True)


def elapsed(start: float) -> float:
    return time.monotonic() - start


def load_input(path: Path) -> list[tuple[object, str]]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise ValueError("tasks.json root must be an array")
    seen: set[str] = set()
    tasks: list[tuple[object, str]] = []
    for index, item in enumerate(values):
        if not isinstance(item, dict) or "task_id" not in item:
            raise ValueError(f"task {index} is missing task_id")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"task {index} has an empty or invalid prompt")
        identity = json.dumps(item["task_id"], sort_keys=True)
        if identity in seen:
            raise ValueError(f"duplicate task_id at index {index}")
        seen.add(identity)
        tasks.append((item["task_id"], prompt.strip()))
    return tasks


def atomic_write(
    path: Path,
    task_ids: list[object],
    answers: dict[int, str],
    *,
    durable: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"task_id": task_id, "answer": answers.get(index, "")}
        for index, task_id in enumerate(task_ids)
    ]
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())
    os.replace(temp_path, path)


def apply_validation(candidate: Candidate, raw: str, source: str, finish: str = "") -> Validation:
    result = validate(candidate.task.classification.category, candidate.task.prompt, raw)
    candidate.answer = result.answer or raw.strip()
    length_sensitive = candidate.task.classification.category in {"math", "logic"}
    if result.ok and finish == "length" and length_sensitive:
        candidate.valid = False
        candidate.failure = "response hit the output limit"
        result = Validation(False, candidate.answer, candidate.failure)
    else:
        candidate.valid = result.ok
        candidate.failure = result.reason
    candidate.source = source
    return result


def local_generate(
    settings: Settings,
    task: Task,
    *,
    repair: str = "",
    previous: str = "",
    timeout_limit: float | None = None,
) -> tuple[str, str]:
    category = task.classification.category
    exact = deterministic_answer(category, task.prompt) if not repair else None
    if exact is not None:
        return exact, "deterministic"
    request = None if repair else structured_request(category, task.prompt)
    system = repair_system(category, repair, task.prompt) if repair else PROMPTS[category]
    schema = None
    if request is not None:
        system = request.system
        schema = request.schema
    else:
        system = category_prompt(category, task.prompt, system)
    user = task.prompt
    if repair:
        user = f"Original task:\n{task.prompt}\n\nPrevious response:\n{previous[:1800]}"
    cap = request.max_tokens if request is not None else max_tokens_for(category, task.prompt)
    if repair and category == "math":
        cap = 224 if is_compound_math(task.prompt, category) else 128
    timeout = 60.0 if timeout_limit is None else max(1.0, min(60.0, timeout_limit))
    raw, finish = chat_completion(
        settings.llama_url,
        system,
        user,
        cap,
        temperature=0.0,
        timeout=timeout,
        local_options=True,
        json_schema=schema,
    )
    if request is not None and finish != "length":
        try:
            return render_structured(request.kind, raw, task.prompt), finish
        except Exception as exc:
            preview = raw.replace("\n", " ")[:500]
            log(
                f"task={task.task_id!r} helper={request.kind} failed: "
                f"{type(exc).__name__}: {exc}; raw={preview!r}"
            )
            # Returning the raw structured attempt intentionally makes normal
            # validation fail, which activates local repair and then remote
            # fallback without discarding the diagnostic output.
            return raw, "helper_error"
    return raw, finish


def remote_generate(
    settings: Settings,
    task: Task,
    timeout_limit: float = 40.0,
) -> tuple[str, str, str]:
    category = task.classification.category
    model = resolve_model(settings.allowed_models, category)
    raw, finish = chat_completion(
        settings.fireworks_base_url,
        REMOTE_PROMPTS[category],
        task.prompt,
        remote_max_tokens(category, task.prompt),
        model=model,
        api_key=settings.fireworks_api_key,
        temperature=0.1,
        timeout=max(1.0, min(40.0, timeout_limit)),
        local_options=False,
    )
    return raw, finish, model


def main() -> int:
    settings = Settings.from_env()
    start = time.monotonic()
    process = None
    executor: ThreadPoolExecutor | None = None
    raw_tasks = load_input(settings.input_path)
    task_ids = [task_id for task_id, _ in raw_tasks]
    answers: dict[int, str] = {}
    atomic_write(settings.output_path, task_ids, answers)
    log(
        f"loaded {len(raw_tasks)} tasks; remote_budget={settings.remote_budget} "
        f"mode={'local-only' if settings.remote_budget == 0 else 'local-first'}"
    )

    with tempfile.TemporaryDirectory(prefix="optimus-") as work:
        predictions = run_classifier(settings, [prompt for _, prompt in raw_tasks], Path(work))
        tasks = [
            Task(
                index=index,
                task_id=task_id,
                prompt=prompt,
                classification=combine_classification(prompt, predictions[index]),
            )
            for index, (task_id, prompt) in enumerate(raw_tasks)
        ]

    for task in tasks:
        cls = task.classification
        log(
            f"task={task.task_id!r} category={cls.category} source={cls.source} "
            f"confidence={cls.confidence:.3f}"
        )

    candidates = {task.index: Candidate(task=task) for task in tasks}
    remote_futures: dict[Future, Task] = {}
    remote_started = 0

    try:
        if settings.fireworks_available:
            executor = ThreadPoolExecutor(max_workers=min(2, settings.remote_budget))
            direct = sorted(
                (
                    task
                    for task in tasks
                    if exceeds_local_context(
                        task.classification.category,
                        task.prompt,
                        settings.context_size,
                    )
                ),
                key=lambda task: task.index,
            )[: settings.remote_budget]
            for task in direct:
                remote_futures[executor.submit(remote_generate, settings, task)] = task
                remote_started += 1
                log(f"task={task.task_id!r} started direct local-context fallback")

        process = start_llama(settings)
        wait_for_llama(settings, process)
        log(f"local model ready at {elapsed(start):.1f}s")

        direct_indexes = {task.index for task in remote_futures.values()}
        local_queue = sorted(
            (task for task in tasks if task.index not in direct_indexes),
            key=lambda item: (CATEGORY_ORDER.get(item.classification.category, 99), item.index),
        )

        for task in local_queue:
            if elapsed(start) >= settings.local_deadline:
                log("local generation deadline reached")
                break
            request_time_left = settings.finalize_deadline - elapsed(start) - 8.0
            if request_time_left <= 1.0:
                log("finalization reserve reached")
                break
            candidate = candidates[task.index]
            try:
                raw, finish = local_generate(
                    settings,
                    task,
                    timeout_limit=request_time_left,
                )
                result = apply_validation(candidate, raw, "local", finish)
                log(
                    f"task={task.task_id!r} local finish={finish} valid={result.ok} "
                    f"elapsed={elapsed(start):.1f}s"
                )
                if (
                    not result.ok
                    and finish != "length"
                    and elapsed(start) < settings.repair_deadline
                ):
                    repair_time_left = settings.finalize_deadline - elapsed(start) - 8.0
                    if repair_time_left > 1.0:
                        repaired, repair_finish = local_generate(
                            settings,
                            task,
                            repair=result.reason,
                            previous=raw,
                            timeout_limit=repair_time_left,
                        )
                        repair_result = apply_validation(candidate, repaired, "local_repair", repair_finish)
                        log(
                            f"task={task.task_id!r} repair finish={repair_finish} "
                            f"valid={repair_result.ok} elapsed={elapsed(start):.1f}s"
                        )
            except Exception as exc:
                candidate.failure = f"local generation error: {exc}"
                log(f"task={task.task_id!r} local error: {exc}")
            if candidate.answer:
                answers[task.index] = candidate.answer
                atomic_write(settings.output_path, task_ids, answers)

        # Collect remote requests that overlapped model loading/local inference.
        for future, task in list(remote_futures.items()):
            candidate = candidates[task.index]
            try:
                raw, finish, model = future.result(timeout=max(1.0, 45.0))
                result = apply_validation(candidate, raw, f"remote:{model}", finish)
                log(f"task={task.task_id!r} remote finish={finish} valid={result.ok}")
            except Exception as exc:
                candidate.failure = f"remote generation error: {exc}"
                log(f"task={task.task_id!r} remote error: {exc}")
            if candidate.answer:
                answers[task.index] = candidate.answer
                atomic_write(settings.output_path, task_ids, answers)

        # If a direct remote call failed, obtain a local fallback while time remains.
        for task in tasks:
            candidate = candidates[task.index]
            if task.index not in direct_indexes or candidate.valid:
                continue
            if elapsed(start) >= settings.local_deadline:
                break
            try:
                raw, finish = local_generate(settings, task)
                result = apply_validation(candidate, raw, "local_after_remote", finish)
                log(f"task={task.task_id!r} local fallback finish={finish} valid={result.ok}")
                if candidate.answer:
                    answers[task.index] = candidate.answer
                    atomic_write(settings.output_path, task_ids, answers)
            except Exception as exc:
                log(f"task={task.task_id!r} local fallback error: {exc}")

        # Spend any remaining API budget only on invalid or unfinished local answers.
        remaining = settings.remote_budget - remote_started
        if (
            remaining > 0
            and settings.fireworks_available
            and elapsed(start) < settings.remote_deadline
        ):
            invalid = sorted(
                (candidate for candidate in candidates.values() if not candidate.valid),
                key=lambda item: (
                    0 if not item.answer else 1,
                    0 if item.task.classification.category in {"math", "logic", "code_generation"} else 1,
                    item.task.index,
                ),
            )[:remaining]
            remote_started += len(invalid)
            remote_time_left = settings.finalize_deadline - elapsed(start) - 8.0
            fallback_futures = {
                executor.submit(
                    remote_generate,
                    settings,
                    candidate.task,
                    remote_time_left,
                ): candidate
                for candidate in invalid
            }
            try:
                collection_timeout = max(1.0, min(48.0, remote_time_left))
                for future in as_completed(fallback_futures, timeout=collection_timeout):
                    candidate = fallback_futures[future]
                    try:
                        raw, finish, model = future.result()
                        result = apply_validation(candidate, raw, f"remote:{model}", finish)
                        log(
                            f"task={candidate.task.task_id!r} remote fallback finish={finish} "
                            f"valid={result.ok}"
                        )
                    except Exception as exc:
                        log(f"task={candidate.task.task_id!r} remote fallback error: {exc}")
                    if candidate.answer:
                        answers[candidate.task.index] = candidate.answer
                        atomic_write(settings.output_path, task_ids, answers)
            except FuturesTimeout:
                log("remote fallback collection deadline reached")

        # Every task should retain its best non-empty attempt even when validation failed.
        for index, candidate in candidates.items():
            if index not in answers and candidate.answer:
                answers[index] = candidate.answer
            if index not in answers:
                answers[index] = "Unable to complete the requested task."
        atomic_write(settings.output_path, task_ids, answers, durable=True)
        valid_count = sum(candidate.valid for candidate in candidates.values())
        log(
            f"finished {len(tasks)} tasks; structurally_valid={valid_count}/{len(tasks)} "
            f"remote_requests={remote_started} elapsed={elapsed(start):.1f}s"
        )
        return 0
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        stop_process(process)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"fatal error: {exc}")
        raise
