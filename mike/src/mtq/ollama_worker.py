"""Isolated HTTP request so the caller can enforce a total time budget."""

import json
import sys

import requests


def _separate_thinking(content):
    content = content.lstrip()
    scratch, marker, final = content.partition("[/THINK]")
    if marker:
        return final.lstrip(), bool(scratch.removeprefix("[THINK]").strip())
    if content.startswith("[THINK]"):
        return "", bool(content.removeprefix("[THINK]").strip())
    return content, False


def _read_stream(response, request):
    content = ""
    thinking_chunks = answer_chunks = nonspace_chars = 0
    thinking_seen = False
    required = request.get("format", {}).get("required", [])
    with response:
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError("Ollama returned a streaming error")
            if event.get("thinking"):
                thinking_seen = True
                thinking_chunks += 1
            text = event.get("response", "")
            content += text
            final, inline_thinking = (content, False) if thinking_seen else _separate_thinking(content)
            # A chunk in Ollama's response field may still be inline scratch text.
            if text:
                answer_chunks += 1
                nonspace_chars += sum(not char.isspace() for char in text)
            candidate = final.strip()
            progress = {"thinking_chunks": thinking_chunks, "response_chunks": answer_chunks,
                        "inline_thinking_present": inline_thinking,
                        "response_nonspace_chars": nonspace_chars,
                        "response_json_started": candidate.startswith(("{", "```json"))}
            print(json.dumps({"progress": progress}), flush=True)
            result = {"response": final, "thinking_present": thinking_seen or inline_thinking,
                      **progress}
            if event.get("done"):
                return {**result, **{key: event[key] for key in ("done_reason", "eval_count") if key in event}}
            if candidate.startswith("```json\n") and candidate.endswith("\n```"):
                candidate = candidate.removeprefix("```json\n").removesuffix("\n```")
            if required and candidate.endswith("}"):
                try:
                    verdict = json.loads(candidate)
                except ValueError:
                    continue
                if isinstance(verdict, dict) and all(key in verdict for key in required):
                    return {**result, "done_reason": "complete_answer"}
    raise RuntimeError("Ollama closed its stream before returning a final response")


def main():
    request = json.load(sys.stdin)
    stream = request.get("stream", False)
    payload = {"model": request["model"], "stream": stream}
    payload.update({key: request[key] for key in ("prompt", "think", "format", "keep_alive")
                    if key in request})
    if stream and request.get("allow_default_thinking"):
        # A GGUF import may not switch the JSON grammar on after the thinking phase.
        # Keep the schema for local validation and let the checkpoint emit its own delimiters.
        payload.pop("format", None)
        payload["system"] = (
            "Think briefly before answering. If you need scratch work, use [THINK] and [/THINK] "
            "and keep it short. Then return exactly one JSON object as requested, without Markdown."
        )
    options = {key: request[key] for key in ("num_predict", "num_ctx", "temperature", "seed")
               if key in request}
    if options:
        payload["options"] = options
    url = f'{request["base_url"]}/api/generate'
    transport = {"stream": True} if stream else {}
    response = requests.post(url, json=payload, timeout=120, **transport)
    used_default_thinking = False
    if (request.get("allow_default_thinking") and response.status_code == 400
            and "does not support thinking" in response.text.lower()):
        # Some imported reasoning GGUFs reject the flag but think with their own template.
        default_payload = {key: value for key, value in payload.items() if key not in ("think", "format")}
        response.close()
        response = requests.post(url, json=default_payload, timeout=120, **transport)
        used_default_thinking = True
    response.raise_for_status()
    if stream:
        result = _read_stream(response, request)
        if used_default_thinking:
            result["used_default_thinking"] = True
        print(json.dumps(result))
        return
    generated = response.json()
    result = {key: generated[key] for key in ("response", "done_reason", "eval_count")
              if key in generated}
    if "thinking" in generated:
        result["thinking_present"] = bool(generated["thinking"])
    if request.get("think") and not result.get("thinking_present") and isinstance(result.get("response"), str):
        final, inline_thinking = _separate_thinking(result["response"])
        if inline_thinking:
            result["response"] = final
            result["thinking_present"] = True
    if used_default_thinking:
        result["used_default_thinking"] = True
    print(json.dumps(result))


if __name__ == "__main__":
    main()
