"""测试 MCP 客户端的路径探测 + 优雅降级。

这些测试不启动真实子进程，只验证：
- _discover_python_paths 正确探测 text2sql-mvp 的 src 目录
- 当子进程启动失败时，调用方能捕获异常并降级
"""
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_core.tools.mcp_client import Text2SqlMcpTool


def test_discover_python_paths_for_real_text2sql_repo():
    """假设 text2sql-mvp 仓库存在（我们在它旁边开发），应能探测到 src 路径。"""
    # 向上找，直到找到同时含 text2sql-agent-mvp 和 text2sql-mvp 的目录
    cur = Path(__file__).resolve().parent
    project_root = None
    for _ in range(6):
        if (cur / "text2sql-mvp").exists() and (cur / "text2sql-agent-mvp").exists():
            project_root = cur / "text2sql-mvp"
            break
        cur = cur.parent
    if project_root is None:
        pytest.skip("text2sql-mvp not found in any parent")

    tool = Text2SqlMcpTool(project_root=str(project_root))
    paths = [Path(p) for p in tool._discover_python_paths()]

    def has_suffix(suffix: str) -> bool:
        return any(str(p).replace("\\", "/").endswith(suffix) for p in paths)

    assert has_suffix("apps/mcp/src"), f"应探测到 apps/mcp/src，实际: {paths}"
    assert has_suffix("apps/api/src"), f"应探测到 apps/api/src，实际: {paths}"
    assert has_suffix("packages/text2sql_runtime/src"), f"应探测到 runtime src，实际: {paths}"


def test_discover_python_paths_for_empty_project():
    """空目录应返回空列表（不报错）。"""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tool = Text2SqlMcpTool(project_root=tmp)
        paths = tool._discover_python_paths()
        assert paths == []


def test_mcp_tool_constructor_requires_project_root():
    """未设置 project_root 应报错。"""
    import os
    saved = os.environ.pop("TEXT2SQL_PROJECT_ROOT", None)
    try:
        with pytest.raises(ValueError, match="TEXT2SQL_PROJECT_ROOT"):
            Text2SqlMcpTool(project_root="")
    finally:
        if saved is not None:
            os.environ["TEXT2SQL_PROJECT_ROOT"] = saved


@pytest.mark.asyncio
async def test_discover_tools_propagates_subprocess_error():
    """当 MCP 子进程启动失败（找不到模块），异常应向上传播。"""
    tool = Text2SqlMcpTool(project_root="/nonexistent/path")
    with pytest.raises(Exception):
        await tool.discover_tools()


@pytest.mark.asyncio
async def test_load_text2sql_tools_handles_init_failure_gracefully():
    """load_text2sql_tools 应该把子进程错误传出来，让上层做降级处理。"""
    from agent_core.tools.mcp_client import load_text2sql_tools
    tool = Text2SqlMcpTool(project_root="/nonexistent/path")
    with pytest.raises(Exception):
        await load_text2sql_tools(tool)