"""Ask Claude for a design through the Claude Code CLI (`claude -p`), with the CLI's own sign-in."""
import json, subprocess, tempfile


def propose_cli(prompt, args, system):
    cmd = ["claude", "-p", "--model", args.llm, "--effort", args.effort, "--tools", "",
           "--no-session-persistence", "--output-format", "json", "--system-prompt", system]
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                              cwd=tempfile.gettempdir(), timeout=1800)
        out = json.loads(proc.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return "", f"cli error: {e}", args.llm
    if out.get("is_error"):
        return "", f"cli error: {out.get('result')}", args.llm
    return out.get("result", ""), out.get("stop_reason"), served_model(out, args.llm)


def served_model(out, requested):
    """The model that wrote the reply: the one with the most output tokens in the CLI's modelUsage.
    The CLI can fall back to another model, so the requested name alone is not a reliable label."""
    usage = {m: (u or {}).get("outputTokens", 0) for m, u in (out.get("modelUsage") or {}).items()}
    usage = {m: n for m, n in usage.items() if "haiku" not in m}  # the CLI's own helper calls
    if not usage or max(usage.values()) == 0:
        return requested
    best = max(usage, key=usage.get)
    return best if best == requested else f"{best} (asked for {requested})"
