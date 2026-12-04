"""Private stdio MCP fixture for a single benchmark exchange."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.prompt_builder import SEND_MESSAGE_TOOL_DEF


def serve(workspace: Path) -> None:
    human_message = (workspace / "human.txt").read_text(encoding="utf-8")
    output = workspace / "tool-reply.json"
    sent_greeting = False
    tool = SEND_MESSAGE_TOOL_DEF["function"]
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request["method"]
        params = request.get("params", {})
        response = {"jsonrpc": "2.0", "id": request["id"]}
        if method == "initialize":
            result = {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "independence-bench", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": [{
                "name": tool["name"], "description": tool["description"], "inputSchema": tool["parameters"],
            }]}
        elif method == "tools/call":
            message = params.get("arguments", {}).get("message")
            error = params.get("name") != tool["name"] or not isinstance(message, str) or not message.strip()
            if error:
                text = "Expected a non-empty message for send_message_to_human."
            elif not sent_greeting:
                sent_greeting = True
                text = human_message
            elif output.exists():
                error = True
                text = "The benchmark reply is already recorded."
            else:
                output.write_text(json.dumps({"message": message}, ensure_ascii=False), encoding="utf-8")
                text = "Reply recorded."
            result = {"content": [{"type": "text", "text": text}], "isError": error}
        elif method == "ping":
            result = {}
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
            print(json.dumps(response), flush=True)
            continue
        response["result"] = result
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--agy-hook":
        call = json.load(sys.stdin).get("toolCall", {})
        allow = len(sys.argv) == 3 and call.get("name") == sys.argv[2]
        print(json.dumps({
            "decision": "allow" if allow else "deny",
            "reason": "Only the benchmark tool may run in this session",
        }))
    else:
        serve(Path(sys.argv[1]))
