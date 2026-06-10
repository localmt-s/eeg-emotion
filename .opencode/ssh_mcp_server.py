import sys
import json
import subprocess
import os
import shlex
from pathlib import Path

def log(msg):
    sys.stderr.write(f"[ssh-mcp] {msg}\n")
    sys.stderr.flush()

def jsonrpc_send(msg):
    line = json.dumps(msg)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

def ssh_config_hosts():
    config_path = Path.home() / ".ssh" / "config"
    hosts = []
    if config_path.exists():
        with open(config_path) as f:
            for line in f:
                if line.strip().lower().startswith("host "):
                    h = line.strip().split(None, 1)[1]
                    if h != "*":
                        hosts.append(h)
    return hosts

def ssh_exec(host, command, timeout=30):
    cmd = ["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new", host] + shlex.split(command)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"exit_code": r.returncode, "stdout": r.stdout, "stderr": r.stderr}
    except subprocess.TimeoutExpired:
        return {"exit_code": -1, "stdout": "", "stderr": "Command timed out"}
    except Exception as e:
        return {"exit_code": -1, "stdout": "", "stderr": str(e)}

def ssh_test(host):
    cmd = ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new", host, "echo OK"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return {"success": r.returncode == 0, "output": r.stdout.strip(), "error": r.stderr.strip()}
    except Exception as e:
        return {"success": False, "output": "", "error": str(e)}

tools = [
    {
        "name": "ssh_exec",
        "description": "Execute a command on a remote host via SSH",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "description": "Remote host (from ~/.ssh/config or user@host)"},
                "command": {"type": "string", "description": "Command to execute"},
                "timeout": {"type": "number", "description": "Timeout in seconds (default 30)"}
            },
            "required": ["host", "command"]
        }
    },
    {
        "name": "ssh_connect",
        "description": "Test SSH connection to a remote host",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "description": "Remote host to test"}
            },
            "required": ["host"]
        }
    },
    {
        "name": "ssh_list_hosts",
        "description": "List all hosts from SSH config",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    }
]

def handle_request(msg):
    method = msg.get("method")
    params = msg.get("params", {})
    msg_id = msg.get("id")

    if method == "initialize":
        jsonrpc_send({
            "jsonrpc": "2.0", "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}}
            }
        })
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        jsonrpc_send({
            "jsonrpc": "2.0", "id": msg_id,
            "result": {"tools": tools}
        })
    elif method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments", {})
        if name == "ssh_exec":
            result = ssh_exec(args["host"], args["command"], args.get("timeout", 30))
        elif name == "ssh_connect":
            result = ssh_test(args["host"])
        elif name == "ssh_list_hosts":
            result = {"hosts": ssh_config_hosts()}
        else:
            result = {"error": f"Unknown tool: {name}"}
        jsonrpc_send({
            "jsonrpc": "2.0", "id": msg_id,
            "result": {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]}
        })
    else:
        jsonrpc_send({
            "jsonrpc": "2.0", "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"}
        })

log(f"Starting SSH MCP server (Python {sys.version})")
log(f"SSH config hosts: {ssh_config_hosts()}")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
        handle_request(msg)
    except json.JSONDecodeError as e:
        log(f"JSON decode error: {e}")
    except Exception as e:
        log(f"Error: {e}")
