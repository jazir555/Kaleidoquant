# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Training prompts: a weighted mix of chat datasets, rendered with the chat template, thinking on for a share.

SoloSpec trains on the frozen model's own greedy continuations, so a dataset only supplies prompts: each row's
`messages` list without its final assistant turn. A source path is a local `save_to_disk` directory or .jsonl /
.parquet files, local or on the Hugging Face hub as hf://datasets/<repo>/<glob> (only the matching files are
downloaded). Rows need a `messages` field.
"""
import os
import random

from datasets import load_dataset, load_from_disk


def load_source(path):
    if os.path.isdir(path):
        return load_from_disk(path)
    return load_dataset('json' if path.endswith('.jsonl') else 'parquet', data_files=path, split='train')


class PromptStream:
    """Endless stream of prompt token ids, sampled with replacement: source by weight, then a uniform row."""

    def __init__(self, sources, tokenizer, family, max_prompt_len, think_prob, seed):
        self.datasets = [load_source(s['path']) for s in sources]
        self.weights = [float(s['weight']) for s in sources]
        self.tokenizer, self.family = tokenizer, family
        self.max_prompt_len, self.think_prob = max_prompt_len, think_prob
        self.rng = random.Random(seed)

    def next(self):
        """Draw until a prompt renders to 8 .. max_prompt_len tokens; longer prompts are skipped, not truncated."""
        while True:
            dataset = self.rng.choices(self.datasets, weights=self.weights)[0]
            messages = list(dataset[self.rng.randrange(len(dataset))]['messages'])
            if messages and messages[-1]['role'] == 'assistant':
                messages = messages[:-1]
            thinking = self.rng.random() < self.think_prob
            ids = self.family.render_prompt(self.tokenizer, messages, thinking)
            if 8 <= len(ids) <= self.max_prompt_len:
                return ids
