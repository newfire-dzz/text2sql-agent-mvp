"""测试 Memory 的事实 / 子目标 / 摘要累积。"""
from agent_core.memory import MemoryStore, summarize_tool_result
from agent_core.models import ToolCall


def test_set_and_read_fact():
    m = MemoryStore()
    m.set_fact("merchant_count", 128)
    m.set_fact("top_channel", "wechat")
    assert m.memory.facts["merchant_count"] == 128
    assert m.memory.facts["top_channel"] == "wechat"


def test_add_sub_goal_no_duplicates():
    m = MemoryStore()
    m.add_sub_goal("获取总数")
    m.add_sub_goal("按渠道分组")
    m.add_sub_goal("获取总数")     # 重复不加
    assert m.memory.sub_goals == ["获取总数", "按渠道分组"]


def test_record_tool_result_summary():
    m = MemoryStore()
    m.record_tool_result(
        ToolCall(name="query", arguments={"question": "总数"}),
        "查询结果为 1234",
    )
    assert len(m.memory.tool_result_summaries) == 1
    assert "query" in m.memory.tool_result_summaries[0]
    assert "1234" in m.memory.tool_result_summaries[0]


def test_record_tool_result_truncates_to_20():
    m = MemoryStore()
    for i in range(25):
        m.record_tool_result(
            ToolCall(name="echo", arguments={"i": i}),
            f"result {i}",
        )
    assert len(m.memory.tool_result_summaries) == 20


def test_to_prompt_section_empty():
    m = MemoryStore()
    assert m.to_prompt_section() == "（暂无）"


def test_to_prompt_section_with_data():
    m = MemoryStore()
    m.set_fact("merchant_count", 128)
    m.add_sub_goal("统计总数")
    m.record_tool_result(
        ToolCall(name="query", arguments={"q": "总数"}),
        "128",
    )
    text = m.to_prompt_section()
    assert "merchant_count" in text
    assert "128" in text
    assert "统计总数" in text
    assert "query" in text