"""测试 Harness 的预算控制。"""
import pytest

from agent_core.harness import BudgetExceeded, Harness, HarnessPolicy


def test_default_policy_allows_all_tools():
    p = HarnessPolicy()
    h = Harness(p)
    assert h.allow_tool("anything")
    assert h.allow_tool("query")


def test_whitelist_blocks_unknown_tool():
    p = HarnessPolicy(allowed_tools=frozenset({"query", "estimate"}))
    h = Harness(p)
    assert h.allow_tool("query")
    assert h.allow_tool("estimate")
    assert not h.allow_tool("delete_everything")


def test_max_steps_enforced():
    p = HarnessPolicy(max_steps=3)
    h = Harness(p)
    h.check_step()
    h.check_step()
    h.check_step()
    with pytest.raises(BudgetExceeded):
        h.check_step()


def test_max_tokens_enforced():
    p = HarnessPolicy(max_tokens=100)
    h = Harness(p)
    h.add_tokens(60)
    h.add_tokens(30)
    with pytest.raises(BudgetExceeded):
        h.add_tokens(20)


def test_require_domain_id():
    p = HarnessPolicy(require_domain_id=True)
    h = Harness(p)
    with pytest.raises(BudgetExceeded):
        h.require_domain(None)
    # 有 domain_id 不抛
    h.require_domain("demo-tenant-1")