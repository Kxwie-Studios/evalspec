import hashlib
import json
import os
import subprocess
import threading
import time
from typing import Any


def canonical_tool_key(tool_name: str, arguments: dict[str, Any]) -> str:
    payload = {"tool": tool_name, "arguments": arguments}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class McpStdioClient:
    def __init__(
        self,
        cmd: list[str],
        *,
        name: str = "mcp",
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            raise ValueError("mcp_servers entry requires non-empty string list 'cmd'")
        self.cmd = list(cmd)
        self.name = name
        self.cwd = cwd
        self.env = env
        self.timeout_s = max(0.5, float(timeout_s))
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._lock = threading.Lock()
        self._tools: list[dict[str, Any]] = []

    def start(self) -> list[dict[str, Any]]:
        if self._proc is not None:
            return list(self._tools)
        proc_env = None
        if self.env:
            proc_env = dict(os.environ)
            proc_env.update({str(k): str(v) for k, v in self.env.items()})
        self._proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=self.cwd,
            env=proc_env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "evalspec", "version": "2.3.0"},
            },
        )
        self._notify("notifications/initialized", {})
        listed = self._request("tools/list", {})
        raw_tools = listed.get("tools") if isinstance(listed, dict) else []
        self._tools = []
        if isinstance(raw_tools, list):
            for t in raw_tools:
                if not isinstance(t, dict) or not t.get("name"):
                    continue
                schema = t.get("inputSchema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}
                self._tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(t["name"]),
                            "description": str(t.get("description") or ""),
                            "parameters": schema,
                        },
                    }
                )
        return list(self._tools)

    @property
    def tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    @property
    def tool_names(self) -> set[str]:
        return {str(t["function"]["name"]) for t in self._tools}

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"MCP server '{self.name}' is not running")
        line = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}, separators=(",", ":"))
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _readline_timeout(self) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        out: list[str] = []
        err: list[Exception] = []

        def _reader() -> None:
            try:
                assert self._proc is not None and self._proc.stdout is not None
                out.append(self._proc.stdout.readline())
            except Exception as exc:
                err.append(exc)

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(self.timeout_s)
        if th.is_alive():
            raise TimeoutError(f"MCP server '{self.name}' timed out after {self.timeout_s:.1f}s")
        if err:
            raise err[0]
        return out[0] if out else ""

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError(f"MCP server '{self.name}' is not running")
            self._req_id += 1
            rid = self._req_id
            payload = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()

            deadline = time.monotonic() + self.timeout_s
            while time.monotonic() < deadline:
                raw = self._readline_timeout()
                if not raw:
                    code = self._proc.poll()
                    raise RuntimeError(f"MCP server '{self.name}' closed stdout unexpectedly (exit={code})")
                raw_s = raw.strip()
                if not raw_s:
                    continue
                try:
                    msg = json.loads(raw_s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("id") != rid:
                    continue
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"MCP error from '{self.name}': {msg['error']}")
                return msg.get("result")
            raise TimeoutError(f"MCP server '{self.name}' did not respond to {method} in time")

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        res = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        if isinstance(res, dict):
            content = res.get("content")
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                    elif isinstance(item, dict):
                        parts.append(json.dumps(item))
                if parts:
                    return "\n".join(parts)
            return json.dumps(res)
        return str(res)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass


def run_command_tool(spec: dict[str, Any], arguments: dict[str, Any]) -> str:
    cmd_template = spec.get("cmd")
    if not isinstance(cmd_template, list) or not cmd_template or not all(isinstance(x, str) for x in cmd_template):
        return json.dumps({"error": "command tool requires non-empty string list 'cmd'"})
    timeout_s = max(0.1, float(spec.get("timeout_s", 10.0)))
    cwd = spec.get("cwd")
    stdin_json = bool(spec.get("stdin_json", True))

    argv: list[str] = []
    for token in cmd_template:
        rendered = token
        for k, v in arguments.items():
            placeholder = "{{" + str(k) + "}}"
            if placeholder in rendered:
                rendered = rendered.replace(placeholder, str(v))
        argv.append(rendered)

    stdin_data = json.dumps(arguments) if stdin_json else None
    try:
        proc = subprocess.run(
            argv,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=cwd,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return json.dumps({"error": f"command tool timed out after {timeout_s:.1f}s"})
    except OSError as err:
        return json.dumps({"error": f"command tool failed to start: {err}"})

    if proc.returncode != 0:
        return json.dumps(
            {
                "error": f"command tool exited with code {proc.returncode}",
                "stderr": (proc.stderr or "").strip()[:500],
                "stdout": (proc.stdout or "").strip()[:500],
            }
        )
    return (proc.stdout or "").strip()


class LiveToolRuntime:
    def __init__(
        self,
        mcp_specs: list[dict[str, Any]] | None = None,
        command_tools: dict[str, Any] | None = None,
        cassette_store: Any = None,
        replay_only: bool = False,
    ) -> None:
        self._mcp_specs = list(mcp_specs or [])
        self._command_tools = dict(command_tools or {})
        self._cassette = cassette_store
        self._replay_only = replay_only
        self._clients: list[McpStdioClient] = []
        self._tool_to_client: dict[str, McpStdioClient] = {}
        self._discovered_tools: list[dict[str, Any]] = []

    def __enter__(self) -> "LiveToolRuntime":
        if self._replay_only:
            if self._cassette is not None and hasattr(self._cassette, "replay_discovered_tools"):
                self._discovered_tools = list(self._cassette.replay_discovered_tools())
        else:
            for idx, spec in enumerate(self._mcp_specs):
                if not isinstance(spec, dict) or not spec.get("cmd"):
                    continue
                client = McpStdioClient(
                    cmd=list(spec["cmd"]),
                    name=str(spec.get("name") or f"mcp_{idx}"),
                    cwd=spec.get("cwd"),
                    env=spec.get("env") if isinstance(spec.get("env"), dict) else None,
                    timeout_s=float(spec.get("timeout_s", 15.0)),
                )
                tools = client.start()
                self._clients.append(client)
                for t in tools:
                    tname = str(t["function"]["name"])
                    self._tool_to_client[tname] = client
                    self._discovered_tools.append(t)
            if self._discovered_tools and self._cassette is not None and hasattr(self._cassette, "record_discovered_tools"):
                self._cassette.record_discovered_tools(self._discovered_tools)
        return self

    def __exit__(self, *_exc: Any) -> None:
        for client in self._clients:
            client.close()
        self._clients.clear()
        self._tool_to_client.clear()

    @property
    def discovered_tools(self) -> list[dict[str, Any]]:
        return list(self._discovered_tools)

    def can_handle(self, tool_name: str) -> bool:
        if tool_name in self._tool_to_client or tool_name in self._command_tools:
            return True
        if self._replay_only and self._cassette is not None:
            return True
        return False

    def call(self, tool_name: str, arguments: dict[str, Any]) -> str | None:
        tkey = canonical_tool_key(tool_name, arguments)
        if self._replay_only and self._cassette is not None:
            hit = self._cassette.replay_tool(tkey)
            if hit is not None:
                return hit
            return None

        output: str | None = None
        if tool_name in self._tool_to_client:
            try:
                output = self._tool_to_client[tool_name].call_tool(tool_name, arguments)
            except Exception as err:
                output = json.dumps({"error": str(err)})
        elif tool_name in self._command_tools:
            spec = self._command_tools[tool_name]
            if isinstance(spec, dict):
                output = run_command_tool(spec, arguments)

        if output is not None and self._cassette is not None and not self._replay_only:
            self._cassette.record_tool(tkey, {"tool": tool_name, "arguments": arguments}, output)
        return output
