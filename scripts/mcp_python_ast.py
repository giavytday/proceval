#!/usr/bin/env python3
"""Minimal MCP stdio server exposing Python AST analysis tools.

Speaks newline-delimited JSON-RPC 2.0 (the MCP stdio transport) and offers:

* ``outline``      -- classes/functions of a module with line numbers
* ``imports``      -- the import graph of a module
* ``stats``        -- LOC / blank / docstring / def counts

Intentionally dependency-free so the harness works in any environment.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "proceval-python-ast", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "outline",
        "description": "List classes, functions, and methods of a Python file with line numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to a .py file"}},
            "required": ["path"],
        },
    },
    {
        "name": "imports",
        "description": "List the import statements of a Python file.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to a .py file"}},
            "required": ["path"],
        },
    },
    {
        "name": "stats",
        "description": "Compute LOC / blank / docstring / definition counts for a Python file.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to a .py file"}},
            "required": ["path"],
        },
    },
]


def _load_module(path: str) -> ast.Module:
    source = Path(path).read_text(encoding="utf-8")
    return ast.parse(source, filename=path)


def _node_entry(node: ast.AST) -> dict[str, Any]:
    name = getattr(node, "name", "<anonymous>")
    kind = type(node).__name__.removesuffix("Def").lower()
    entry: dict[str, Any] = {"kind": kind, "name": name, "line": node.lineno}
    end = getattr(node, "end_lineno", None)
    if end is not None:
        entry["end_line"] = end
    return entry


def tool_outline(args: dict[str, Any]) -> dict[str, Any]:
    tree = _load_module(str(args["path"]))
    entries: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            entries.append(_node_entry(node))
    entries.sort(key=lambda item: item["line"])
    return {"path": args["path"], "definitions": entries, "count": len(entries)}


def tool_imports(args: dict[str, Any]) -> dict[str, Any]:
    tree = _load_module(str(args["path"]))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            modules.extend(f"{base}.{alias.name}" if base else alias.name for alias in node.names)
    return {"path": args["path"], "imports": modules, "count": len(modules)}


def _max_ast_depth(node: ast.AST, depth: int = 0) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return depth
    return max(_max_ast_depth(child, depth + 1) for child in children)


def tool_stats(args: dict[str, Any]) -> dict[str, Any]:
    source = Path(str(args["path"])).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(args["path"]))
    lines = source.splitlines()
    docstring = ast.get_docstring(tree) or ""
    return {
        "path": args["path"],
        "lines_total": len(lines),
        "lines_blank": sum(1 for line in lines if not line.strip()),
        "docstring_lines": len(docstring.splitlines()),
        "functions": sum(
            isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) for n in ast.walk(tree)
        ),
        "classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
        "max_ast_depth": _max_ast_depth(tree),
    }


TOOL_HANDLERS = {
    "outline": tool_outline,
    "imports": tool_imports,
    "stats": tool_stats,
}


def dispatch(request: dict[str, Any]) -> dict[str, Any] | None:
    method = request.get("method", "")
    request_id = request.get("id")
    params = request.get("params", {}) or {}

    def result(payload: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": payload}

    def error(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return result(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        )
    if method.startswith("notifications/"):
        return None
    if method == "ping":
        return result({})
    if method == "tools/list":
        return result({"tools": TOOLS})
    if method == "tools/call":
        name = str(params.get("name", ""))
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return error(-32602, f"unknown tool: {name!r}")
        try:
            payload = handler(params.get("arguments", {}) or {})
        except (OSError, SyntaxError, ValueError) as exc:
            payload = {"error": f"{type(exc).__name__}: {exc}"}
        return result({"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]})
    if request_id is None:
        return None
    return error(-32601, f"method not found: {method!r}")


def serve(stream_in: Any = sys.stdin, stream_out: Any = sys.stdout) -> None:
    """Serve MCP requests, one JSON-RPC message per input line."""
    for line in stream_in:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }
        else:
            response = dispatch(request)
        if response is not None:
            stream_out.write(json.dumps(response) + "\n")
            stream_out.flush()


if __name__ == "__main__":
    serve()
