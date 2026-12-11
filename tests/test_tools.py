import pytest

from forge.builtin_tools import build_tools
from forge.tools import Tool, ToolRegistry


def test_schema_from_function():
    def add(a: int, b: int = 2, tags: list[str] | None = None) -> int:
        """Add two numbers.

        Args:
            a: First number.
            b: Second number.
        """
        return a + b

    t = Tool.from_function(add)
    p = t.parameters
    assert t.description == "Add two numbers."
    assert p["required"] == ["a"]
    assert p["properties"]["a"] == {"type": "integer", "description": "First number."}
    assert p["properties"]["b"]["default"] == 2
    assert p["properties"]["tags"]["type"] == "array"


def test_registry_errors_are_returned_not_raised():
    reg = ToolRegistry(max_output_chars=10)

    @reg.register
    def boom() -> str:
        """Fail."""
        raise ValueError("nope")

    @reg.register
    def long() -> str:
        """Long."""
        return "x" * 50

    assert reg.call("boom", {}) == ("Error: ValueError: nope", True)
    assert reg.call("missing", {})[1] is True
    assert reg.call("boom", {"extra": 1})[1] is True
    out, err = reg.call("long", {})
    assert not err and "truncated 40" in out


def test_file_tools_and_sandbox(tmp_path):
    reg = build_tools(tmp_path)
    assert not reg.call("write_file", {"path": "a/b.txt", "content": "hello\nworld\n"})[1]
    out, _ = reg.call("read_file", {"path": "a/b.txt"})
    assert "1  hello" in out and "2  world" in out
    assert not reg.call("edit_file", {"path": "a/b.txt", "old_text": "world", "new_text": "forge"})[1]
    assert "forge" in (tmp_path / "a/b.txt").read_text()
    assert "a/b.txt:2" in reg.call("grep", {"pattern": "forg"})[0]
    out, err = reg.call("read_file", {"path": "../../etc/passwd"})
    assert err and "outside the workspace" in out
    assert reg.get("run_shell").dangerous


def test_edit_requires_unique_match(tmp_path):
    (tmp_path / "f.txt").write_text("x x")
    out, err = build_tools(tmp_path).call("edit_file", {"path": "f.txt", "old_text": "x", "new_text": "y"})
    assert err and "2 times" in out
