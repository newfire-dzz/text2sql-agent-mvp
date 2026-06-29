"""步骤级审计：每一步都写入 SQLite，可回放。

讲稿 § 1.3 提到的 Agent OS 能力之一「Step-level audit」。

存储表：
- agent_tasks: 一次 task 的元信息（id, goal, status, created_at）
- agent_steps: 每一步的详细信息（task_id, index, thought, tool, args, observation, elapsed, tokens）
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Step, TaskResult

logger = logging.getLogger(__name__)


class StepAudit:
    """线程安全的 SQLite 审计器。"""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    task_id      TEXT PRIMARY KEY,
                    goal         TEXT NOT NULL,
                    domain_id    TEXT,
                    user_id      TEXT,
                    status       TEXT,
                    final_answer TEXT,
                    created_at   TEXT NOT NULL,
                    elapsed_ms   INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS agent_steps (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id       TEXT NOT NULL,
                    step_index    INTEGER NOT NULL,
                    thought       TEXT,
                    tool_name     TEXT,
                    tool_args     TEXT,
                    observation   TEXT,
                    elapsed_ms    INTEGER DEFAULT 0,
                    tokens_used   INTEGER DEFAULT 0,
                    error         TEXT,
                    recorded_at   TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES agent_tasks(task_id)
                );

                CREATE INDEX IF NOT EXISTS idx_agent_steps_task
                    ON agent_steps(task_id, step_index);
                """
            )

    # —— 写入 ——

    def begin_task(
        self,
        task_id: str,
        goal: str,
        domain_id: str | None,
        user_id: str | None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_tasks
                    (task_id, goal, domain_id, user_id, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    goal,
                    domain_id,
                    user_id,
                    "running",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def record_step(self, task_id: str, step: Step) -> None:
        with self._lock, self._connect() as conn:
            decision = step.decision
            tool_call = decision.tool_call
            conn.execute(
                """
                INSERT INTO agent_steps
                    (task_id, step_index, thought, tool_name, tool_args,
                     observation, elapsed_ms, tokens_used, error, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    step.index,
                    decision.thought,
                    tool_call.name if tool_call else None,
                    json.dumps(tool_call.arguments, ensure_ascii=False)
                    if tool_call
                    else None,
                    step.observation,
                    step.elapsed_ms,
                    step.tokens_used,
                    step.error,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def finish_task(self, result: TaskResult) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE agent_tasks
                SET status = ?, final_answer = ?, elapsed_ms = ?, total_tokens = ?
                WHERE task_id = ?
                """,
                (
                    result.status,
                    result.final_answer,
                    result.elapsed_ms,
                    result.total_tokens,
                    result.task_id,
                ),
            )

    # —— 读取 ——

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_steps(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_steps
                WHERE task_id = ?
                ORDER BY step_index ASC
                """,
                (task_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_tasks
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]


def default_audit_path() -> str:
    return os.getenv("AGENT_AUDIT_DB_PATH", "./audit/agent_audit.sqlite3")