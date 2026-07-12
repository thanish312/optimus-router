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
from .routing import (
    CATEGORY_ORDER,
    QWEN_PROMPTS,
    REMOTE_PROMPTS,
    Classification,
    combine_classification,
    deepseek_user_prompt,
    exceeds_local_context,
    max_tokens_for,
    model_role,
    qwen_max_tokens,
    remote_max_tokens,
    task_contract,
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
        # Intermediate checkpoints only need atomic visibility. Forcing the
        # container overlay to disk after every task is surprisingly costly;
        # reserve fsync for the final result.
        if durable:
            os.fsync(handle.fileno())
    os.replace(temp_path, path)


def trace_attempt(
    settings: Settings,
    candidate: Candidate,
    raw: str,
    finish: str,
    source: str,
    result: Validation,
) -> None:
    if settings.attempts_path is None:
        return
    settings.attempts_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "task_id": candidate.task.task_id,
        "category": candidate.task.classification.category,
        "source": source,
        "finish": finish,
        "valid": result.ok,
        "failure": result.reason,
        "raw": raw,
        "answer": candidate.answer,
    }
    with settings.attempts_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_diagnostics(settings: Settings, candidates: dict[int, Candidate]) -> None:
    if settings.attempts_path is None:
        return
    path = settings.attempts_path.with_name("diagnostics.json")
    payload = [
        {
            "task_id": candidate.task.task_id,
            "category": candidate.task.classification.category,
            "valid": candidate.valid,
            "source": candidate.source or "none",
            "failure": candidate.failure,
            "best_answer": candidate.answer,
        }
        for candidate in sorted(candidates.values(), key=lambda item: item.task.index)
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def apply_validation(candidate: Candidate, raw: str, source: str, finish: str = "") -> Validation:
    result = validate(candidate.task.classification.category, candidate.task.prompt, raw)
    candidate.answer = result.answer or raw.strip()
    if finish == "length" and not result.ok:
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
    role: str,
    *,
    repair: str = "",
    previous: str = "",
    timeout_limit: float | None = None,
) -> tuple[str, str]:
    category = task.classification.category
    if role == "deepseek":
        system = ""
        user = deepseek_user_prompt(category, task.prompt, repair=repair, previous=previous)
        cap = max_tokens_for(category, task.prompt, "deepseek")
        model = "local"
        # Distilled R1 is used for closed-form math and constraint solving here,
        # not creative generation.  A narrower distribution makes repeated runs
        # more stable and avoids spending tokens exploring weak branches.
        temperature = 0.25
        top_p = 0.90
        timeout = 125.0
        enable_thinking = None
    else:
        system = QWEN_PROMPTS.get(category, QWEN_PROMPTS["generic"])
        contract = task_contract(category, task.prompt)
        if contract:
            system += " Task contract: " + contract
        user = task.prompt
        if repair:
            system += (
                f" The previous response failed validation: {repair}. Produce a corrected, complete "
                "response now without discussing the correction."
            )
            user = f"Original task:\n{task.prompt}\n\nPrevious response:\n{previous[:2400]}"
        cap = qwen_max_tokens(category, task.prompt)
        model = "local"
        temperature = 0.0
        top_p = 1.0
        timeout = 90.0
        enable_thinking = False
    if timeout_limit is not None:
        timeout = max(1.0, min(timeout, timeout_limit))
    return chat_completion(
        settings.llama_url,
        system,
        user,
        cap,
        model=model,
        temperature=temperature,
        top_p=top_p,
        timeout=timeout,
        local_options=True,
        enable_thinking=enable_thinking,
    )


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


def run_local_phase(
    settings: Settings,
    role: str,
    queue: list[Task],
    candidates: dict[int, Candidate],
    answers: dict[int, str],
    task_ids: list[object],
    start: float,
    deadline: float,
    *,
    allow_repair: bool,
) -> None:
    if not queue or elapsed(start) >= deadline:
        return
    if role == "deepseek":
        model_path = settings.deepseek_model_path
        context_size = settings.deepseek_context_size
    else:
        model_path = settings.qwen_model_path
        context_size = settings.qwen_context_size

    process = start_llama(settings, model_path, context_size, role)
    try:
        model_started = time.monotonic()
        wait_for_llama(settings, process)
        log(
            f"{role} ready at {elapsed(start):.1f}s; load={time.monotonic() - model_started:.2f}s "
            f"queued={len(queue)} batch={settings.batch_size}/{settings.ubatch_size} "
            f"kv={settings.kv_cache_type}"
        )
        for task in queue:
            if elapsed(start) >= deadline:
                log(f"{role} phase deadline reached")
                break
            # Leave time to checkpoint and validate the complete results file.
            # This caps the in-flight HTTP request too; checking only before a
            # request could otherwise let a 90-second generation cross 10 min.
            request_time_left = settings.finalize_deadline - elapsed(start) - 8.0
            if request_time_left <= 1.0:
                log(f"{role} finalization reserve reached")
                break
            candidate = candidates[task.index]
            source = role if not candidate.answer else f"{role}_fallback"
            try:
                generation_started = time.monotonic()
                raw, finish = local_generate(
                    settings,
                    task,
                    role,
                    timeout_limit=request_time_left,
                )
                result = apply_validation(candidate, raw, source, finish)
                trace_attempt(settings, candidate, raw, finish, source, result)
                log(
                    f"task={task.task_id!r} {role} finish={finish} valid={result.ok} "
                    f"generation={time.monotonic() - generation_started:.2f}s "
                    f"elapsed={elapsed(start):.1f}s"
                )
                repair_cutoff = min(settings.repair_deadline, deadline - 45.0)
                if not result.ok and allow_repair and elapsed(start) < repair_cutoff:
                    repair_time_left = settings.finalize_deadline - elapsed(start) - 8.0
                    if repair_time_left > 1.0:
                        repaired, repair_finish = local_generate(
                            settings,
                            task,
                            role,
                            repair=result.reason,
                            previous=raw,
                            timeout_limit=repair_time_left,
                        )
                        repair_source = f"{role}_repair"
                        repair_result = apply_validation(
                            candidate,
                            repaired,
                            repair_source,
                            repair_finish,
                        )
                        trace_attempt(
                            settings,
                            candidate,
                            repaired,
                            repair_finish,
                            repair_source,
                            repair_result,
                        )
                        log(
                            f"task={task.task_id!r} {role} repair finish={repair_finish} "
                            f"valid={repair_result.ok} elapsed={elapsed(start):.1f}s"
                        )
            except Exception as exc:
                candidate.failure = f"{role} generation error: {exc}"
                log(f"task={task.task_id!r} {role} error: {exc}")
            if candidate.answer:
                answers[task.index] = candidate.answer
                atomic_write(settings.output_path, task_ids, answers)
    finally:
        stop_process(process)
        log(f"{role} stopped at {elapsed(start):.1f}s")


def main() -> int:
    settings = Settings.from_env()
    start = time.monotonic()
    executor: ThreadPoolExecutor | None = None
    raw_tasks = load_input(settings.input_path)
    task_ids = [task_id for task_id, _ in raw_tasks]
    answers: dict[int, str] = {}
    if settings.attempts_path is not None:
        settings.attempts_path.parent.mkdir(parents=True, exist_ok=True)
        settings.attempts_path.write_text("", encoding="utf-8")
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
            f"task={task.task_id!r} category={cls.category} "
            f"model={model_role(cls.category, settings.deepseek_categories)} "
            f"source={cls.source} confidence={cls.confidence:.3f}"
        )

    candidates = {task.index: Candidate(task=task) for task in tasks}
    remote_futures: dict[Future, Task] = {}
    remote_started = 0

    try:
        if settings.fireworks_available:
            executor = ThreadPoolExecutor(max_workers=min(2, settings.remote_budget))
            oversized = []
            for task in tasks:
                role = model_role(task.classification.category, settings.deepseek_categories)
                context = (
                    settings.deepseek_context_size
                    if role == "deepseek"
                    else settings.qwen_context_size
                )
                if exceeds_local_context(task.classification.category, task.prompt, context, role):
                    oversized.append(task)
            for task in sorted(oversized, key=lambda item: item.index)[: settings.remote_budget]:
                remote_futures[executor.submit(remote_generate, settings, task)] = task
                remote_started += 1
                log(f"task={task.task_id!r} started direct context fallback")

        direct_indexes = {task.index for task in remote_futures.values()}
        deepseek_queue = sorted(
            (
                task
                for task in tasks
                if task.index not in direct_indexes
                and model_role(task.classification.category, settings.deepseek_categories) == "deepseek"
            ),
            key=lambda item: (CATEGORY_ORDER.get(item.classification.category, 99), item.index),
        )
        try:
            run_local_phase(
                settings,
                "deepseek",
                deepseek_queue,
                candidates,
                answers,
                task_ids,
                start,
                settings.deepseek_phase_deadline,
                # A bounded local repair costs no challenge output tokens and
                # can prevent a later paid fallback for truncated formatting.
                allow_repair=True,
            )
        except Exception as exc:
            log(f"deepseek phase failed: {exc}")

        # Remote context calls overlap classifier work and the entire first model phase.
        for future, task in list(remote_futures.items()):
            candidate = candidates[task.index]
            try:
                raw, finish, model = future.result(timeout=45.0)
                result = apply_validation(candidate, raw, f"remote:{model}", finish)
                log(f"task={task.task_id!r} remote finish={finish} valid={result.ok}")
            except Exception as exc:
                candidate.failure = f"remote generation error: {exc}"
                log(f"task={task.task_id!r} remote error: {exc}")
            if candidate.answer:
                answers[task.index] = candidate.answer
                atomic_write(settings.output_path, task_ids, answers)

        # Qwen handles its native categories first, then every unfinished or
        # structurally invalid DeepSeek/direct-remote task as a bounded fallback.
        qwen_queue = sorted(
            (task for task in tasks if not candidates[task.index].valid),
            key=lambda item: (
                0 if model_role(item.classification.category, settings.deepseek_categories) == "qwen" else 1,
                CATEGORY_ORDER.get(item.classification.category, 99),
                item.index,
            ),
        )
        try:
            run_local_phase(
                settings,
                "qwen",
                qwen_queue,
                candidates,
                answers,
                task_ids,
                start,
                settings.local_deadline,
                allow_repair=True,
            )
        except Exception as exc:
            log(f"qwen phase failed: {exc}")

        remaining = settings.remote_budget - remote_started
        if remaining > 0 and settings.fireworks_available and elapsed(start) < settings.remote_deadline:
            invalid = sorted(
                (candidate for candidate in candidates.values() if not candidate.valid),
                key=lambda item: (0 if not item.answer else 1, item.task.index),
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

        for index, candidate in candidates.items():
            if index not in answers and candidate.answer:
                answers[index] = candidate.answer
            if index not in answers:
                answers[index] = "Unable to complete the requested task."
        atomic_write(settings.output_path, task_ids, answers, durable=True)
        write_diagnostics(settings, candidates)
        valid_count = sum(candidate.valid for candidate in candidates.values())
        by_source: dict[str, int] = {}
        for candidate in candidates.values():
            by_source[candidate.source or "none"] = by_source.get(candidate.source or "none", 0) + 1
        log(
            f"finished {len(tasks)} tasks; structurally_valid={valid_count}/{len(tasks)} "
            f"sources={by_source} remote_requests={remote_started} elapsed={elapsed(start):.1f}s"
        )
        return 0
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"fatal error: {exc}")
        raise
