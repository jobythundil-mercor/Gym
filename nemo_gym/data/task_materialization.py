# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrap flat dataset rows with environment-neutral task identity."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import JsonValue

from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    TASKSET_STAMP_KEY_NAME,
)
from nemo_gym.core.episode_types import TaskId, is_materialized_task_row


# Row fields that hold a task's own id, in precedence order.
TASK_ID_FIELDS = ("task_id", "problem_id", "instance_id")
# Hex digits kept of the SHA-256 that names a task without an ID of its own. 64 bits: two tasks of a taskset of
# millions are unlikely to share one, and collation reports any that do.
DERIVED_TASK_ID_LENGTH = 16
# Top-level row fields that route a row or count its rollouts, not part of the task.
ROUTING_FIELDS = (AGENT_REF_KEY_NAME, TASK_SOURCE_KEY_NAME, SKILLS_REF_KEY_NAME, "_rowidx")


def require_row_in_taskset(row: Mapping[str, JsonValue], taskset: str) -> None:
    """Refuse an already materialized row that names another taskset than the one its dataset declares."""
    named = row["task_id"].get("taskset")
    if named != taskset:
        raise ValueError(f"task_id.taskset {named!r} differs from the dataset taskset {taskset!r}")


def _canonical_json(value: JsonValue) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _derived_task_id(value: JsonValue) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()[:DERIVED_TASK_ID_LENGTH]


def _task_input(row: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A flat row's task fields: everything but routing and Gym's ``_ng_*`` bookkeeping."""
    return {key: value for key, value in row.items() if key not in ROUTING_FIELDS and not key.startswith("_ng_")}


def prompt_task_id(row: Mapping[str, JsonValue]) -> str | None:
    """The task ID derived from a flat row's prompt, or None when its ``responses_create_params.input`` is empty.

    It is the first 16 hex digits of the SHA-256 of the prompt as canonical JSON (sorted keys, no whitespace, UTF-8).
    Only the prompt is hashed, so the ID stays the same when other datasets, their order or the selected subset
    change, and when the answer key or another verifier field is fixed; editing the prompt changes it.
    """
    params = row.get("responses_create_params")
    if not isinstance(params, Mapping) or not params.get("input"):
        return None
    return _derived_task_id(params["input"])


def flat_row_task_id(row: Mapping[str, JsonValue], *, task_index: int | None = None) -> str:
    """The task ID of a flat row: its first of ``TASK_ID_FIELDS``, else one Gym derives.

    A row outside a taskset keeps its position, its ``_ng_task_index`` or ``task_index``: nothing checks its prompt,
    and in many datasets tasks share one prompt and differ in a seed or scenario field. Any other row (one collation
    stamped with ``_ng_taskset``, or one with no position yet, as at collation) is named by ``prompt_task_id``; with
    no prompt, such as a custom Environment Server's task input, by the same hash of all its task fields (the row
    without routing and ``_ng_*`` bookkeeping). Collation checks that these IDs name one task each within a taskset.
    Collation, rollout collection and the trajectory all name a flat row's task with this rule, so they agree.

    Raises:
        ValueError: The row has no ID of its own, no position, no prompt and no task fields to name it by.
    """
    task_id = next((str(row[key]) for key in TASK_ID_FIELDS if row.get(key) is not None), None)
    if task_id:
        return task_id
    position = row.get(TASK_INDEX_KEY_NAME, task_index)
    if TASKSET_STAMP_KEY_NAME not in row and position is not None:
        return str(position)
    if (task_id := prompt_task_id(row)) is not None:
        return task_id
    if task := _task_input(row):
        return _derived_task_id(task)
    raise ValueError(f"A flat row without a task ID needs {TASK_INDEX_KEY_NAME}, a prompt or task fields to name it")


def materialize_task(
    row: Mapping[str, JsonValue], *, taskset: str, task_index: int | None = None
) -> dict[str, JsonValue]:
    """Preserve legacy task identity and task fields without embedding runtime routing.

    The task ID is ``flat_row_task_id``. Collation passes no ``task_index``, so a dataset's row without an ID of its
    own is named by its prompt, not its position. Prepared source files are never modified by this conversion.
    """
    if "task_input" in row or isinstance(row.get("task_id"), Mapping):
        raise ValueError("Expected a flat dataset row, not an already materialized task")
    return {
        "task_id": TaskId(taskset=taskset, task_id=flat_row_task_id(row, task_index=task_index)).model_dump(
            mode="json"
        ),
        "task_input": _task_input(row),
    }


@dataclass
class TaskIdCheck:
    """Checks that each task ID of a taskset names one task.

    Copies of one row, such as a prepared benchmark's repeats, share their ID. Two different rows that share one
    (two tasks with the same prompt and no ID of their own, say) are reported, as is a materialized row without an
    ID. Rows are compared by their task fields, without routing and ``_ng_*`` bookkeeping; a materialized row by its
    task input.
    """

    # (taskset, task ID) -> digest of the task's fields and the (source, line) of its first row.
    _first_rows: dict[tuple[str, str], tuple[bytes, tuple[str, int]]] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def add(self, row: Mapping[str, JsonValue], *, taskset: str, source: str, line: int) -> None:
        """Record one row of ``taskset``, read from line ``line`` (1-based) of ``source``."""
        if is_materialized_task_row(row):
            task_id, task = row["task_id"].get("task_id"), row["task_input"]
        else:
            task_id, task = flat_row_task_id(row), _task_input(row)
        if not isinstance(task_id, str) or not task_id:
            self.missing.append(
                f"taskset {taskset!r}: {source} line {line} is an episode request without task_id.task_id"
            )
            return
        digest = hashlib.sha256(_canonical_json(task)).digest()
        first_digest, (first_source, first_line) = self._first_rows.setdefault(
            (taskset, task_id), (digest, (source, line))
        )
        if first_digest != digest:
            self.conflicts.append(
                f"taskset {taskset!r}: task ID {task_id!r} names different rows, "
                f"{first_source} line {first_line} and {source} line {line}"
            )

    def report(self, *, limit: int = 10) -> str | None:
        """What the check found, at most ``limit`` cases of each kind, or None when every task ID names one task."""
        if not self.conflicts and not self.missing:
            return None
        lines = []
        if self.conflicts:
            lines.append(
                f"{len(self.conflicts)} task ID(s) name more than one task. A row without an ID of its own is "
                "named by a hash of its prompt, so two tasks with one prompt share an ID: give them a task_id, or "
                "drop the duplicate."
            )
            lines.extend(f"  {conflict}" for conflict in self.conflicts[:limit])
        if self.missing:
            lines.append(f"{len(self.missing)} episode request(s) have no task ID.")
            lines.extend(f"  {missing}" for missing in self.missing[:limit])
        return "\n".join(lines)
