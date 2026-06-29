"""测试 StepAudit 的 SQLite 持久化。"""
import os
import tempfile

from agent_core.audit import StepAudit
from agent_core.models import PlannerDecision, Step, ToolCall


def _tmp_audit() -> StepAudit:
    tmp = tempfile.mkdtemp()
    return StepAudit(os.path.join(tmp, "test_audit.sqlite3"))


def test_begin_and_finish_task():
    audit = _tmp_audit()
    audit.begin_task("task-1", goal="测试", domain_id="demo", user_id="u1")
    audit.finish_task(
        type("R", (), {
            "task_id": "task-1",
            "status": "ok",
            "final_answer": "完成",
            "elapsed_ms": 100,
            "total_tokens": 200,
        })()
    )
    task = audit.get_task("task-1")
    assert task is not None
    assert task["status"] == "ok"
    assert task["final_answer"] == "完成"


def test_record_step():
    audit = _tmp_audit()
    audit.begin_task("task-1", goal="g", domain_id="d", user_id="u")
    step = Step(
        index=0,
        decision=PlannerDecision(
            thought="调一下",
            tool_call=ToolCall(name="echo", arguments={"x": 1}),
        ),
        observation="echo: 1",
        elapsed_ms=50,
        tokens_used=100,
    )
    audit.record_step("task-1", step)

    steps = audit.get_steps("task-1")
    assert len(steps) == 1
    assert steps[0]["tool_name"] == "echo"
    assert steps[0]["thought"] == "调一下"
    assert steps[0]["observation"] == "echo: 1"


def test_list_tasks():
    audit = _tmp_audit()
    for i in range(3):
        audit.begin_task(f"task-{i}", goal=f"g{i}", domain_id="d", user_id=None)
    tasks = audit.list_tasks(limit=2)
    assert len(tasks) == 2