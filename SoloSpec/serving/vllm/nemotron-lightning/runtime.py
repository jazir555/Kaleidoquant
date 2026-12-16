# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Compose the public vLLM tree and shared-routing revisions, then attach the pinned GPU wheel."""

import argparse
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

# Each pin identifies a Git commit and the SHA-256 of the extracted vllm/ files.
PINS = {
    "common": ("272c94a30c62cfcc9ba6a2ec23a3f283853cebf8", "d6e1eaa8164a2949c59322c7bf22a1af1aebbd944aa43a984fe1104a7a2f0c20"),
    "tree": ("40bf9672f46dc485bb08519dd16d1e6876934500", "fb0d9d587b5a555dd2196a1ceb52104b907a74c8d93aecf7bb0045c977a0c213"),
    "routing": ("f49c23c6d0d1f20a8776bbb2f7e09f2a7fecb5d8", "8814519120ace28639226b34c5678ffbef3642399ba092d6ec6441c7dbe54b0b"),
}
WHEEL_VERSION = "0.35.0rc1.dev376+g899943466"
SOURCE_DIGEST = "bfa69fc124d42706a0dd8180fa13fec640fd68c264753761eaaaa4425710cfe0"

# These files have independent additions at the same locations: type imports, model
# capability checks, and the adapter settings for trees and expert routing.
UNION_FILES = {
    "vllm/models/nemotron_h/common/model.py",
    "vllm/v1/worker/gpu/spec_decode/solospec/config.py",
}


def extract_package(archive, role, commit, expected):
    package = {}
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            parts = PurePosixPath(member.name).parts
            if parts[:2] != (f"vllm-{commit}", "vllm") or not member.isfile():
                continue
            name = "/".join(parts[1:])
            if ".." in parts or name in package:
                raise ValueError(f"Unexpected archive path {member.name}.")
            with source.extractfile(member) as contents:
                package[name] = contents.read()
    actual = package_hash(package.items())
    if actual != expected:
        raise ValueError(f"The {role} vllm/ source tree has SHA-256 {actual}. Expected {expected}.")
    return package


def read_package(cache, role):
    commit, expected = PINS[role]
    archive = cache / f"vllm-{commit}.tar.gz"
    if archive.is_file():
        return extract_package(archive, role, commit, expected)
    url = f"https://codeload.github.com/vllm-project/vllm/tar.gz/{commit}"
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        download = Path(tmp) / "source.tar.gz"
        with urlopen(url, timeout=90) as response, download.open("wb") as output:
            shutil.copyfileobj(response, output)
        package = extract_package(download, role, commit, expected)
        os.replace(download, archive)
    return package

def merge_file(name, common, tree, routing, tmp):
    if routing == common or routing == tree:
        return tree
    if tree == common:
        return routing
    if any(value is None for value in (common, tree, routing)):
        raise ValueError(f"Conflicting file addition or deletion at {name}.")
    paths = [tmp / role for role in ("tree", "common", "routing")]
    for path, contents in zip(paths, (tree, common, routing)):
        path.write_bytes(contents)
    args = ["git", "merge-file", "-p"]
    if name in UNION_FILES:
        args.append("--union")
    return subprocess.run([*args, *paths], check=True, stdout=subprocess.PIPE).stdout


def package_hash(files):
    digest = hashlib.sha256()
    for name, contents in sorted(files):
        digest.update(name.encode() + b"\0" + hashlib.sha256(contents).digest())
    return digest.hexdigest()


def compose(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    common, tree, routing = (read_package(cache, role) for role in PINS)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        tmp = Path(temporary)
        staged = tmp / "source"
        merged = {}
        for name in common.keys() | tree.keys() | routing.keys():
            contents = merge_file(name, common.get(name), tree.get(name), routing.get(name), tmp)
            if contents is not None:
                merged[name] = contents
                dest = staged / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(contents)
        actual = package_hash(merged.items())
        if actual != SOURCE_DIGEST:
            raise ValueError(f"Combined vLLM sources have SHA-256 {actual}. Expected {SOURCE_DIGEST}.")
        os.rename(staged, output)


def install(source, output):
    wheel = find_spec("vllm")
    if wheel is None or wheel.origin is None or version("vllm") != WHEEL_VERSION:
        raise RuntimeError(f"Run inside the documented image with vLLM {WHEEL_VERSION}.")
    files = sorted(p for p in (source / "vllm").rglob("*") if p.is_file())
    if package_hash((p.relative_to(source).as_posix(), p.read_bytes()) for p in files) != SOURCE_DIGEST:
        raise ValueError("The combined source tree has changed. Run the compose command again.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "runtime"
        shutil.copytree(Path(wheel.origin).resolve().parent, staged / "vllm", copy_function=os.symlink,
                        ignore=shutil.ignore_patterns("__pycache__"))
        for path in files:
            dest = staged / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.unlink(missing_ok=True)
            shutil.copyfile(path, dest)
        os.rename(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("compose", help="Download and combine the two public PRs on the host. Requires Git.")
    build.add_argument("--cache", type=Path, required=True)
    attach = commands.add_parser("install", help="Combine the checked sources with the GPU libraries inside the image.")
    attach.add_argument("--source", type=Path, required=True)
    for command in (build, attach):
        command.add_argument("--output", type=Path, required=True, help="New directory.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "compose":
        compose(args.cache, args.output)
    else:
        install(args.source, args.output)
