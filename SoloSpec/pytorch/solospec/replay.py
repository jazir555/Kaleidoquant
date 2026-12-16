# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Read and write the token events embedded in a standalone HTML replay."""

from html.parser import HTMLParser
import json
from pathlib import Path


FIBONACCI_PROMPT = "Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring."


def save_replay(run, destination):
    template = Path(__file__).with_name("trace.html").read_text(encoding="utf-8")
    data = json.dumps(run, ensure_ascii=True).replace("<", "\\u003c")
    destination.write_text(template.replace("SOLOSPEC_TRACE_JSON", data), encoding="utf-8")


class TraceReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.recording = False

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.recording = dict(attrs).get("id") == "run" and dict(attrs).get("type") == "application/json"

    def handle_endtag(self, tag):
        if tag == "script":
            self.recording = False

    def handle_data(self, data):
        if self.recording:
            self.parts.append(data)
