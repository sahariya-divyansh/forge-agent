import sys

from forge.evals import EvalTask, report_markdown, run_eval
from forge.llm import ScriptedProvider, call, say
from forge.mcp import MCPClient
from forge.tools import ToolRegistry


def test_mcp_client_server_roundtrip(tmp_path):
    (tmp_path / "x.txt").write_text("from mcp")
    client = MCPClient([sys.executable, "-m", "forge.cli", "-w", str(tmp_path), "mcp-serve"])
    try:
        names = [t["name"] for t in client.list_tools()]
        assert "read_file" in names and "run_shell" not in names
        text, err = client.call_tool("read_file", {"path": "x.txt"})
        assert not err and "from mcp" in text
        reg = ToolRegistry()
        client.register_into(reg, prefix="remote__")
        out, err = reg.call("remote__read_file", {"path": "x.txt"})
        assert not err and "from mcp" in out
        assert reg.get("remote__read_file").dangerous
        out, err = reg.call("remote__read_file", {"path": "missing.txt"})
        assert err
    finally:
        client.close()


def test_eval_runner_scores_tasks():
    tasks = [
        EvalTask("make-file", "create a.txt", [{"type": "file_contains", "path": "a.txt", "text": "hi"}]),
        EvalTask("answer", "what is 6*7", [{"type": "answer_contains", "text": "42"}]),
    ]
    scripts = iter([
        [call("write_file", path="a.txt", content="hi"), say("done")],
        [say("It is 41")],
    ])
    results = run_eval(tasks, lambda: ScriptedProvider(next(scripts)), model_name="fake")
    assert [r.passed for r in results] == [True, False]
    md = report_markdown(results)
    assert "1/2 (50%)" in md and "answer" in md
