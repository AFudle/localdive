"""Keep one line per finished task, so that a later task knows what came before.

Off unless task_history is set. The file stays on this machine, and its lines reach only a
language model that runs here.
"""

import json
import os
import sys
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from platformdirs import user_data_dir

from localdive.events import EventBus
from localdive.report import TextFilter

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

RECENT = 3
_CLIP = 160
"""Characters of a past goal or summary. Small models lose the new request in a long record."""
_TAIL = 64 * 1024
UNFINISHED = frozenset(
    {"limit", "model_error", "not_found", "unverified", "needs_user", "error", "interrupted"}
)
"""Endings to continue from. declined and stopped are not among them: the user ended those."""
_INTERRUPTED_SUMMARY = "localdive was cut off before the task ended"
_LEFT_OUT = ("[text omitted]", "***")
"""What TextFilter puts in place of typed text and API keys."""


def history_path() -> Path:
    return Path(user_data_dir("localdive")) / "history.jsonl"


def pending_path(path: Path | None = None) -> Path:
    target = path or history_path()
    return target.with_name(f"{target.stem}-running.json")


def visible_to(model: object, past: str) -> str:
    """past when the model says that it runs on this machine. A model that cannot say gets none."""
    if not past or model is None:
        return ""
    runs_here = getattr(model, "runs_here", None)
    return past if callable(runs_here) and runs_here() else ""


class Task:
    """One running task. result is what became of it, set by the caller before the task ends."""

    def __init__(self) -> None:
        self.result: dict[str, Any] | None = None


def _try_lock(handle: IO[bytes]) -> bool:
    try:
        if sys.platform == "win32":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle: IO[bytes]) -> None:
    with suppress(OSError):
        if sys.platform == "win32":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _start_pending(path: Path, record: dict[str, Any]) -> IO[bytes] | None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+b")
    except OSError:
        return None
    if not _try_lock(handle):
        handle.close()
        return None
    try:
        handle.seek(0)
        handle.truncate(0)
        handle.write(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        handle.flush()
        with suppress(OSError):
            os.fsync(handle.fileno())
    except OSError:
        _finish_pending(handle, path)
        return None
    return handle


def _finish_pending(handle: IO[bytes], path: Path) -> None:
    with suppress(OSError):
        handle.seek(0)
        handle.truncate(0)
        handle.flush()
    _unlock(handle)
    handle.close()
    with suppress(OSError):
        path.unlink()


def _recover_pending(target: Path) -> None:
    """Move a leftover running-task file into target when its owner is gone."""
    path = pending_path(target)
    try:
        handle = path.open("r+b")
    except OSError:
        return
    if not _try_lock(handle):
        handle.close()
        return
    try:
        handle.seek(0)
        raw = handle.read()
    except OSError:
        _unlock(handle)
        handle.close()
        return
    try:
        record = json.loads(raw)
    except ValueError:
        record = None
    if isinstance(record, dict) and isinstance(record.get("goal"), str) and record["goal"]:
        _append(
            target,
            {
                "time": str(
                    record.get("time") or datetime.now(timezone.utc).isoformat(timespec="seconds")
                ),
                "mode": str(record.get("mode") or "do"),
                "goal": record["goal"],
                "app": str(record.get("app") or ""),
                "ok": False,
                "code": "interrupted",
                "summary": _INTERRUPTED_SUMMARY,
            },
        )
    _finish_pending(handle, path)


@contextmanager
def recorded_task(
    bus: EventBus, goal: str, mode: str, config: dict[str, Any], app: str = ""
) -> Iterator[Task]:
    """Write the task as one line when the block ends.

    It waits until then because typed text is known only by then, and it must not be written.
    While it runs, a locked pending file keeps the cleaned request so a cut-off task is not lost.
    app is the app the task was kept in, empty when it had no such limit.
    """
    task = Task()
    if not config.get("task_history") or config.get("dry_run"):
        yield task
        return
    target = history_path()
    _recover_pending(target)
    text = TextFilter(goal, config)
    end = text.attach(bus)
    pending = pending_path(target)
    held = _start_pending(
        pending,
        {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "goal": text.clean(goal),
            "app": text.clean(app),
        },
    )
    try:
        yield task
    finally:
        end()
        if task.result is not None:
            _append(
                target,
                {
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "mode": mode,
                    "goal": text.clean(goal),
                    "app": text.clean(app),
                    "ok": bool(task.result.get("ok")),
                    "code": str(task.result.get("code") or ""),
                    "steps": int(task.result.get("steps") or 0),
                    "summary": text.clean(str(task.result.get("summary") or "")),
                },
            )
        if held is not None:
            _finish_pending(held, pending)


def _append(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass  # A read-only home must not stop the task.


def read_tasks(limit: int, path: Path | None = None) -> list[dict[str, Any]]:
    """The last tasks, oldest first. A missing file or a damaged line is skipped."""
    target = path or history_path()
    _recover_pending(target)
    try:
        with target.open("rb") as handle:
            start = max(0, handle.seek(0, 2) - _TAIL)
            handle.seek(start)
            lines = handle.read().split(b"\n")
    except OSError:
        return []
    if start:
        lines = lines[1:]  # The first one is cut in two.
    tasks: list[dict[str, Any]] = []
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("goal"):
            tasks.append(record)
            if len(tasks) == limit:
                break
    return tasks[::-1]


def describe(task: dict[str, Any]) -> str:
    """One past task as one line."""
    when = str(task.get("time", ""))[:16].replace("T", " ")
    outcome = "done" if task.get("ok") else f"not done ({task.get('code') or 'failed'})"
    if task.get("mode") == "show":
        outcome = f"only shown, {outcome}"
    line = f"{when} UTC: \"{_clip(task.get('goal', ''))}\" -> {outcome}"
    summary = _clip(task.get("summary", ""))
    return f"{line}: {summary}" if summary else line


def last_unfinished() -> dict[str, Any] | None:
    """The newest task that did not finish and was not done or ended by the user later."""
    ended: set[str] = set()
    for task in read_tasks(_TAIL)[::-1]:  # All that read_tasks reaches: a line has a byte.
        goal = task["goal"]
        if task.get("mode") == "show" or not isinstance(goal, str):
            continue
        # Match composed and decomposed accents. Case folding can undo normalization.
        folded = unicodedata.normalize("NFD", goal).casefold()
        same = " ".join(unicodedata.normalize("NFD", folded).split())
        if task.get("ok") or task.get("code") not in UNFINISHED:
            ended.add(same)  # localdive run counts here too: it may have done the task since.
        elif task.get("mode") == "do" and same not in ended:
            return task
    return None


def can_repeat(task: dict[str, Any]) -> bool:
    """Whether the kept line still has the whole request."""
    return not any(mark in f"{task['goal']} {task.get('app')}" for mark in _LEFT_OUT)


def as_question(task: dict[str, Any]) -> list[str]:
    """What the user has to know before the task runs again, one line each.

    The file can be edited, so the goal is shown whole and control characters are made visible.
    """
    when = str(task.get("time", ""))[:16].replace("T", " ")
    lines = [f"Last unfinished task ({_visible(when)} UTC):", f"  {_visible(task['goal'])}"]
    app = task.get("app")
    if not isinstance(app, str):
        lines.append("It is not known whether it was kept in one app. It would run in all apps.")
    elif app.strip():
        lines.append(f"It stays in the windows of {_visible(app)}.")
    steps = task.get("steps")
    after = f" after {steps} step{'' if steps == 1 else 's'}" if isinstance(steps, int) else ""
    summary = _clip(task.get("summary") or task.get("code") or "").rstrip(".")
    lines.append(f"It ended{after} with: {_visible(summary)}")
    if task.get("code") == "unverified":
        lines.append("It may have worked: localdive could not confirm the result.")
    lines.append("It starts from the beginning, so steps that were already done may happen twice.")
    return lines


def _visible(text: str) -> str:
    return "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode() for char in text
    )


def recent_text(config: dict[str, Any]) -> str:
    """The last tasks for a model, oldest first. Empty while task history is off."""
    if not config.get("task_history"):
        return ""
    return "\n".join(describe(task) for task in read_tasks(RECENT))


def clear() -> bool:
    """Delete the history. Returns whether there was one."""
    removed = False
    try:
        history_path().unlink()
        removed = True
    except FileNotFoundError:
        pass
    pending = pending_path()
    try:
        handle = pending.open("r+b")
    except OSError:
        return removed
    if not _try_lock(handle):
        handle.close()
        return removed
    _finish_pending(handle, pending)
    return True


def _clip(value: object) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= _CLIP else text[: _CLIP - 3].rstrip() + "..."
