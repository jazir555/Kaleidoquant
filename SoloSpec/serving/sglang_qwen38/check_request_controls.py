# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check request controls on an idle SoloSpec or ordinary SGLang HTTP server."""
import argparse
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def call(url, route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url.rstrip("/") + route, data, {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=120) as reply:
            if reply.headers.get_content_type() == "text/event-stream":
                chunks = [json.loads(line[6:]) for line in reply if line.startswith(b"data: {")]
                return reply.status, chunks
            if reply.headers.get_content_type() == "application/x-ndjson":
                return reply.status, [json.loads(line) for line in reply if line.strip()]
            return reply.status, json.load(reply)
    except HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def solospec_rejection(reply, name, *, anthropic=False):
    if not isinstance(reply, str):
        return False
    try:
        payload = json.loads(reply)
        error = payload.get("error", payload)
        message = error if isinstance(error, str) else error["message"]
        if anthropic and (payload.get("type") != "error" or not isinstance(error, dict)
                          or error.get("type") != "invalid_request_error"):
            return False
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    if name == "sampling_seed":
        return message.startswith("sampling_seed must be a signed 64-bit integer")
    return message.startswith("SoloSpec does not support ") and name in message


def ollama_text(reply):
    return reply["response"] if "response" in reply else reply["message"]["content"]


def check(url, ordinary=False, expected_context_length=None, expected_bos_token_id=None, qwen_two_pass=False):
    records = {}
    failures = []
    prompt = "Complete the sequence: one, two, three,"
    greedy = {"temperature": 0, "max_new_tokens": 8}

    def record(name, route, payload, status, accepts):
        actual, reply = call(url, route, payload)
        data = {"status": actual}
        try:
            passed = actual == status and accepts(reply)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            data["unexpected_response"] = str(exc)
            passed = False
        data["passed"] = passed
        if isinstance(reply, dict):
            if "output_ids" in reply:
                data["ids"] = reply["output_ids"]
                data["finish"] = reply.get("meta_info", {}).get("finish_reason")
            elif "tokens" in reply:
                data.update(count=reply.get("count"), max_model_len=reply.get("max_model_len"))
        elif isinstance(reply, str):
            data["error"] = reply
        if not passed:
            failures.append(name)
        records[name] = data
        return reply

    def native(params):
        return {"text": prompt, "sampling_params": params}

    plain = record("plain", "/generate", native(greedy), 200,
                   lambda r: len(r.get("output_ids", [])) == 8)
    if "plain" in failures:
        return {"checks": records, "failed": failures}
    ids = plain["output_ids"]
    stop = ids[1]
    stop_at = ids.index(stop) + 1
    record("stop", "/generate", native({**greedy, "stop_token_ids": [stop]}), 200,
           lambda r: r["output_ids"] == ids[:stop_at] and r["meta_info"]["finish_reason"]["type"] == "stop")
    neutral = {"logit_bias": {}, "min_new_tokens": 0, "presence_penalty": 0,
               "frequency_penalty": 0, "repetition_penalty": 1, "regex": None,
               "ebnf": None, "json_schema": None, "structural_tag": None}
    record("neutral", "/generate", native({**greedy, **neutral}), 200,
           lambda r: r["output_ids"] == plain["output_ids"])

    if qwen_two_pass:
        sampled = {"temperature": 1, "sampling_seed": 1, "ignore_eos": True, "max_new_tokens": 8}
        for label, fields in (
            ("top_k_64", {"top_k": 64, "top_p": 0.95, "min_p": 0}),
            ("full_top_k", {"top_k": -1}), ("default_top_k", {}), ("null_top_k", {"top_k": None}),
            ("vocabulary_top_k", {"top_k": 248320}), ("greedy_wide_top_k", {"temperature": 0, "top_k": 65}),
            ("signed_seed_min", {"top_k": 20, "sampling_seed": -(2**63)}),
            ("signed_seed_max", {"top_k": 20, "sampling_seed": 2**63 - 1}),
        ):
            record(label, "/generate", native({**sampled, **fields}), 200, lambda r: len(r["output_ids"]) == 8)
        for stream in (False, True):
            for name, value in (("top_k", 65), ("min_p", 0.5), ("sampling_seed", 2**63)):
                rejected = {**sampled, name: value}
                for single, body in (
                    ("single", native(rejected)),
                    ("batch", {"text": [prompt, prompt], "sampling_params": [greedy, rejected]}),
                ):
                    record(f"native_{single}_{name}_stream_{stream}", "/generate", {**body, "stream": stream}, 400,
                           lambda r, name=name: solospec_rejection(r, name))

    for name, extra in (("greedy_bias", {}), ("sampled_bias", {"temperature": 1, "top_k": 20, "top_p": 0.95})):
        params = {**greedy, **extra, "logit_bias": {"1000": 100}}
        record(name, "/generate", native(params), 200 if ordinary else 400,
               (lambda r: r["output_ids"] == [1000] * 8) if ordinary else (lambda r: solospec_rejection(r, "logit_bias")))
    minimum = {**greedy, "min_new_tokens": 7, "stop_token_ids": [stop]}
    record("minimum", "/generate", native(minimum), 200 if ordinary else 400,
           (lambda r: len(r["output_ids"]) >= 7) if ordinary else (lambda r: solospec_rejection(r, "min_new_tokens")))

    penalties = {"presence_penalty": 2, "frequency_penalty": 2, "repetition_penalty": 2}
    penalty_prompts = {"presence_penalty": ("Once upon a time", 9),
                       "frequency_penalty": ("Repeat ha repeatedly without any other words: ha ha ha ha ha ha", 6)}
    penalty_prompts["repetition_penalty"] = penalty_prompts["frequency_penalty"]
    references = {}
    for name, value in penalties.items():
        text, cap = penalty_prompts[name]
        params = {"temperature": 0, "max_new_tokens": cap}
        if ordinary and text not in references:
            baseline = record(name + "_reference", "/generate", {"text": text, "sampling_params": params},
                              200, lambda r: bool(r["output_ids"]))
            references[text] = baseline.get("output_ids") if isinstance(baseline, dict) else None
        record(name, "/generate", {"text": text, "sampling_params": {**params, name: value}}, 200 if ordinary else 400,
               (lambda r: bool(r["output_ids"]) and r["output_ids"] != references[text]) if ordinary
               else (lambda r, key=name: solospec_rejection(r, key)))

    regex = "Z{1,3}"
    record("regex", "/generate", native({**greedy, "regex": regex}), 200 if ordinary else 400,
           (lambda r: re.fullmatch(regex, r["text"]) is not None) if ordinary else (lambda r: solospec_rejection(r, "regex")))

    if not ordinary:
        record("mixed_batch", "/generate", {"text": [prompt, prompt], "sampling_params": [greedy, minimum]}, 400,
               lambda r: solospec_rejection(r, "min_new_tokens"))
        record("native_stream", "/generate", {**native(minimum), "stream": True}, 400,
               lambda r: solospec_rejection(r, "min_new_tokens"))
        json_schema = {"type": "object", "properties": {}}
        tag = {"type": "structural_tag", "structures": [{"begin": "<x>", "schema": json_schema, "end": "</x>"}],
               "triggers": ["<x>"]}
        grammar = {"regex": regex, "ebnf": 'root ::= "Z"', "json_schema": json.dumps(json_schema),
                   "structural_tag": json.dumps(tag)}
        for name, value in grammar.items():
            record("native_stream_" + name, "/generate", {**native({**greedy, name: value}), "stream": True}, 400,
                   lambda r, key=name: solospec_rejection(r, key))
        _, models = call(url, "/v1/models")
        model = models["data"][0]["id"]
        for route, body in (("/v1/completions", {"prompt": prompt}),
                            ("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}]})):
            openai = {"model": model, **body, "max_tokens": 8}
            record(route + "_unconstrained", route, {**openai, "max_tokens": 2, "response_format": {"type": "text"}},
                   200, lambda r: bool(r.get("choices")))
            controls = [(key, {key: value}) for key, value in {"min_tokens": 7, "logit_bias": {"1000": 100},
                                                              **penalties, "regex": regex, "ebnf": grammar["ebnf"]}.items()]
            if qwen_two_pass:
                controls.extend([("top_k", {"top_k": 65, "temperature": 1}), ("min_p", {"min_p": 0.5}),
                                 ("sampling_seed", {"seed": 2**63})])
            controls.extend([
                ("json_schema", {"response_format": {"type": "json_object"}}),
                ("json_schema", {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": json_schema}}}),
                ("structural_tag", {"response_format": tag}),
            ])
            if route == "/v1/chat/completions":
                tool = {"type": "function", "function": {"name": "answer", "parameters": json_schema}}
                record("unconstrained_tool_choice", route, {**openai, "max_tokens": 2, "tool_choice": "none", "tools": [tool]},
                       200, lambda r: bool(r.get("choices")))
                controls.append(("json_schema", {"tool_choice": "required", "tools": [tool]}))
            for stream in (False, True):
                for name, field in controls:
                    key = next(iter(field))
                    if key == "response_format":
                        key += "_" + field[key]["type"]
                    label = route + ("_stream_" if stream else "_nonstream_") + key
                    record(label, route, {**openai, "stream": stream, **field}, 400,
                           lambda r, name=name: solospec_rejection(r, name))

        if qwen_two_pass:
            body = {"model": model, "input": prompt, "temperature": 1, "max_output_tokens": 8}
            for mode, extra in (("nonstream", {}), ("stream", {"stream": True}), ("background", {"background": True})):
                for name, value in (("top_k", 65), ("min_p", 0.5)):
                    record(f"/v1/responses_{mode}_{name}", "/v1/responses", {**body, **extra, name: value}, 400,
                           lambda r, name=name: solospec_rejection(r, name))

            chat = {"model": model, "messages": [{"role": "user", "content": prompt}]}
            ollama_references = {}
            for stream in (False, True):
                messages = {**chat, "temperature": 1, "max_tokens": 8, "stream": stream}
                record(f"/v1/messages_{stream}_top_k", "/v1/messages", {**messages, "top_k": 65}, 400,
                       lambda r: solospec_rejection(r, "top_k", anthropic=True))
                record(f"/v1/messages_{stream}_valid", "/v1/messages", {**messages, "top_k": 64}, 200,
                       (lambda chunks: any(c.get("type") == "message_stop" for c in chunks)) if stream
                       else (lambda r: r.get("type") == "message" and bool(r.get("content"))))
                for route, body in (("/api/chat", chat), ("/api/generate", {"model": model, "prompt": prompt})):
                    options = {"temperature": 1, "top_k": 64, "seed": 1, "num_predict": 8}
                    for name, field, value in (("top_k", "top_k", 65), ("min_p", "min_p", 0.5),
                                               ("sampling_seed", "seed", 2**63)):
                        record(f"{route}_{stream}_{field}", route, {**body, "stream": stream, "options": {**options, field: value}},
                               400, lambda r, name=name: solospec_rejection(r, name))
                    label = f"{route}_{stream}_valid"
                    payload = {**body, "stream": stream, "options": options}
                    if stream:
                        record(label, route, payload, 200, lambda chunks: bool(chunks) and chunks[-1].get("done") is True
                               and "".join(ollama_text(c) for c in chunks) == ollama_references.get(route))
                    else:
                        reply = record(label, route, payload, 200, lambda r: r.get("done") is True
                                       and r.get("eval_count", 0) > 0 and bool(ollama_text(r)))
                        if label not in failures:
                            ollama_references[route] = ollama_text(reply)

    if expected_context_length is not None or expected_bos_token_id is not None:
        tokenizations = {}
        for with_special in (False, True):
            tokenizations[with_special] = record(
                f"tokenize_special_{with_special}", "/v1/tokenize", {"prompt": prompt, "add_special_tokens": with_special},
                200, lambda r: r["count"] == len(r["tokens"]) > 0
                and (expected_context_length is None or r["max_model_len"] == expected_context_length),
            )
        if expected_bos_token_id is not None:
            plain_ids = tokenizations[False].get("tokens", []) if isinstance(tokenizations[False], dict) else []
            with_bos = tokenizations[True].get("tokens", []) if isinstance(tokenizations[True], dict) else []
            matched = bool(plain_ids) and expected_bos_token_id not in plain_ids and with_bos == [expected_bos_token_id, *plain_ids]
            records["tokenize_bos"] = {"passed": matched, "plain_ids": plain_ids, "with_bos": with_bos}
            if not matched:
                failures.append("tokenize_bos")
        record("tokenize_chat", "/v1/tokenize", {"messages": [{"role": "user", "content": prompt}]}, 200,
               lambda r: r["count"] == len(r["tokens"]) > len(tokenizations[False]["tokens"])
               and (expected_context_length is None or r["max_model_len"] == expected_context_length))
    record("healthy_after_controls", "/generate", native(greedy), 200, lambda r: r["output_ids"] == plain["output_ids"])
    record("healthy_stream", "/generate", {**native({"temperature": 0, "max_new_tokens": 2}), "stream": True},
           200, lambda chunks: bool(chunks) and all("output_ids" in chunk for chunk in chunks))
    return {"checks": records, "failed": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ordinary", action="store_true", help="Check ordinary autoregressive generation.")
    mode.add_argument("--qwen-two-pass", action="store_true", help="Also check the Qwen3.8-27B two-pass sampling limits.")
    parser.add_argument("--expected-context-length", type=int, help="Also check /v1/tokenize against this server limit.")
    parser.add_argument("--expected-bos-token-id", type=int, help="Check that tokenization prepends this BOS ID exactly once.")
    args = parser.parse_args()
    result = check(args.url, args.ordinary, args.expected_context_length, args.expected_bos_token_id, args.qwen_two_pass)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["failed"]))


if __name__ == "__main__":
    main()
