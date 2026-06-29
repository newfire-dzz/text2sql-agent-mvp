"""Harness：策略 + 预算。约束 Agent 在受控范围内运行。

讲稿 § 1.3 提到的 Agent OS 能力之一「Policy / Harness」。
对应实现：
- max_steps: 步数预算
- max_tokens: token 预算
- allowed_tools: 工具白名单
- require_domain_id: 是否强制要求传租户 ID
"""
from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    """步数或 token 超限时抛出的异常。loop 会捕获并优雅终止。"""


@dataclass(frozen=True)
class HarnessPolicy:
    """只读策略对象。运行时通过 env 构造一次。"""

    max_steps: int = 10
    max_tokens: int = 8000
    # 留空表示允许所有工具；非空则只允许名单内的
    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    require_domain_id: bool = True

    @classmethod
    def from_env(cls) -> "HarnessPolicy":
        import os

        max_steps = int(os.getenv("AGENT_MAX_STEPS", "10"))
        max_tokens = int(os.getenv("AGENT_MAX_TOKENS", "8000"))
        allowed_str = os.getenv("AGENT_ALLOWED_TOOLS", "").strip()
        allowed = (
            frozenset(t.strip() for t in allowed_str.split(",") if t.strip())
            if allowed_str
            else frozenset()
        )
        return cls(
            max_steps=max_steps,
            max_tokens=max_tokens,
            allowed_tools=allowed,
            require_domain_id=True,
        )


class Harness:
    """运行时状态：步数 + 累计 tokens。"""

    def __init__(self, policy: HarnessPolicy) -> None:
        self.policy = policy
        self.steps_used = 0
        self.tokens_used = 0

    def allow_tool(self, name: str) -> bool:
        if not self.policy.allowed_tools:
            return True
        return name in self.policy.allowed_tools

    def check_step(self) -> None:
        self.steps_used += 1
        if self.steps_used > self.policy.max_steps:
            raise BudgetExceeded(
                f"步数超限（{self.steps_used}/{self.policy.max_steps}）"
            )

    def add_tokens(self, n: int) -> None:
        self.tokens_used += n
        if self.tokens_used > self.policy.max_tokens:
            raise BudgetExceeded(
                f"Token 超限（{self.tokens_used}/{self.policy.max_tokens}）"
            )

    def require_domain(self, domain_id: str | None) -> None:
        if self.policy.require_domain_id and not domain_id:
            raise BudgetExceeded("Harness 要求传入 domain_id（租户 ID），未提供")