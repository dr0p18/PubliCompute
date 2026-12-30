#!/usr/bin/env python3
"""Zero-dependency HTML tree-map generator: Parent Docs -> Child Source Files."""

from __future__ import annotations

import argparse
import fnmatch
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = "tools/docmap/manifest.json"
DEFAULT_OUTPUT = "docs/codebase-map.html"

BINARY_EXTENSIONS = {
    ".bin",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".zst",
    ".tar",
    ".gz",
    ".gguf",
    ".pdf",
}

IGNORED_COMMENT_PREFIXES = (
    "syntax =",
    "package ",
    "option ",
    "spdx-",
    "set -e",
    "set -u",
    "encoding:",
    "-*-",
    "shellcheck",
    "eslint-",
    "prettier-",
    "ruff:",
    "noqa",
    "type:",
    "fmt:",
    "\"use strict\"",
    "'use strict'",
)


def repo_root_default() -> Path:
    return Path(__file__).resolve().parents[2]


def to_posix(rel: Path) -> str:
    return rel.as_posix()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object.")
    return data


def is_ignored_path(rel_posix: str, patterns: list[str]) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    for pattern in patterns:
        if any(fnmatch.fnmatch(part, pattern) for part in parts):
            return True
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_posix, pattern):
            return True
    return False


def infer_layer(rel_posix: str, default_layer: str) -> str:
    if rel_posix.endswith((".md", ".txt")):
        return "doc"
    if rel_posix.startswith("proto/"):
        return "config" if rel_posix.endswith("Cargo.toml") else "proto"
    if rel_posix.startswith("agent/"):
        return "config" if rel_posix.endswith("Cargo.toml") else "agent"
    if rel_posix.startswith("stage/"):
        return "config" if rel_posix.endswith("Cargo.toml") else "stage"
    if rel_posix.startswith("client/"):
        return "config" if rel_posix.endswith("Cargo.toml") else "client"
    if rel_posix.startswith("web/"):
        return "web"
    if rel_posix.startswith("engine/"):
        return "engine"
    if rel_posix.startswith("tools/") or rel_posix == "install.sh":
        return "tools"
    if rel_posix in ("Cargo.toml", "Cargo.lock"):
        return "config"
    return default_layer


def clean_summary_text(text: str, max_len: int = 190) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    # Strip markdown inline code links.
    collapsed = re.sub(r"\[`([^`]+)`\]", r"\1", collapsed)
    collapsed = collapsed.strip("-*# ")
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed.rfind(" ", 0, max_len - 1)
    if cut < max_len // 2:
        cut = max_len - 1
    return collapsed[:cut].rstrip(" ,;:") + "..."


def _usable_comment_line(line: str) -> bool:
    low = line.strip().lower()
    if not low or low.startswith(IGNORED_COMMENT_PREFIXES):
        return False
    if set(low) <= set("-=*/# "):
        return False
    return True


def _first_sentence(lines: list[str]) -> str:
    if not lines:
        return ""
    joined = " ".join(part.strip() for part in lines if part.strip())
    joined = re.sub(r"\s+", " ", joined).strip()
    match = re.match(r"^(.+?[.!?])(?:\s|$)", joined)
    if match and len(match.group(1)) >= 24:
        return clean_summary_text(match.group(1))
    return clean_summary_text(joined)


def extract_markdown_summary(text: str) -> tuple[str, str]:
    title = ""
    paragraph: list[str] = []
    in_fence = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not title and line.startswith("# "):
            title = line[2:].strip()
            continue
        if not line:
            if paragraph:
                break
            continue
        if line.startswith(("#", "|", "![", ">", "---", "- ", "* ")):
            if paragraph:
                break
            continue
        paragraph.append(line)
    return title, _first_sentence(paragraph)


def extract_header_summary(path: Path, text: str) -> str:
    suffix = path.suffix.lower()
    name = path.name

    if suffix == ".md":
        _, summary = extract_markdown_summary(text)
        return summary

    lines = text.splitlines()[:45]

    if suffix == ".rs":
        inner: list[str] = []
        for raw in lines:
            stripped = raw.strip()
            if stripped.startswith("//!"):
                content = stripped[3:].strip()
                if not content:
                    if inner:
                        break
                    continue
                if _usable_comment_line(content):
                    inner.append(content)
            elif inner:
                break
            elif stripped and not stripped.startswith("//"):
                break
        if inner:
            return _first_sentence(inner)

    if suffix == ".proto":
        comments: list[str] = []
        for raw in lines:
            stripped = raw.strip()
            if stripped.startswith("//"):
                content = stripped[2:].strip()
                if _usable_comment_line(content):
                    comments.append(content)
            elif comments or stripped.startswith("syntax"):
                break
        if comments:
            return _first_sentence(comments)

    if suffix == ".py":
        doc_lines: list[str] = []
        in_doc = False
        quote = ""
        for raw in lines:
            stripped = raw.strip()
            if not in_doc:
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith(('"""', "'''")):
                    quote = stripped[:3]
                    rest = stripped[3:]
                    if rest.endswith(quote) and len(rest) >= 3:
                        content = rest[:-3].strip()
                        if content:
                            return _first_sentence([content])
                        break
                    if rest.strip():
                        doc_lines.append(rest.strip())
                    in_doc = True
                    continue
                break
            else:
                if quote in stripped:
                    before = stripped.split(quote, 1)[0].strip()
                    if before:
                        doc_lines.append(before)
                    break
                if not stripped:
                    if doc_lines:
                        break
                    continue
                doc_lines.append(stripped)
        if doc_lines:
            return _first_sentence(doc_lines)

    if suffix == ".ps1":
        in_syn = False
        syn_lines: list[str] = []
        for raw in lines:
            stripped = raw.strip()
            if stripped.upper() == ".SYNOPSIS":
                in_syn = True
                continue
            if in_syn:
                if stripped.startswith(".") or stripped.startswith("#>"):
                    break
                if stripped:
                    syn_lines.append(stripped)
        if syn_lines:
            return _first_sentence(syn_lines)

    if suffix in (".sh", ".service", ".toml", ".yaml", ".yml") or name in ("Dockerfile", "Containerfile"):
        comments = []
        for raw in lines:
            stripped = raw.strip()
            if stripped.startswith("#!"):
                continue
            if stripped.startswith("#"):
                content = stripped.lstrip("#").strip()
                if not content:
                    if comments:
                        break
                    continue
                if _usable_comment_line(content):
                    comments.append(content)
            elif comments or stripped:
                break
        if comments:
            return _first_sentence(comments)

    if suffix in (".js", ".css", ".h"):
        comments = []
        in_block = False
        for raw in lines:
            stripped = raw.strip()
            if in_block:
                if "*/" in stripped:
                    before = stripped.split("*/", 1)[0].lstrip("* ").strip()
                    if before and _usable_comment_line(before):
                        comments.append(before)
                    break
                content = stripped.lstrip("* ").strip()
                if content and _usable_comment_line(content):
                    comments.append(content)
                continue
            if not stripped:
                if comments:
                    break
                continue
            if stripped.startswith("//"):
                content = stripped[2:].strip()
                if _usable_comment_line(content):
                    comments.append(content)
            elif stripped.startswith("/*"):
                rest = stripped[2:]
                if "*/" in rest:
                    content = rest.split("*/", 1)[0].strip("* ")
                    if content and _usable_comment_line(content):
                        comments.append(content)
                    break
                content = rest.lstrip("* ").strip()
                if content and _usable_comment_line(content):
                    comments.append(content)
                in_block = True
            else:
                break
        if comments:
            return _first_sentence(comments)

    return ""


def read_file_meta(repo_root: Path, rel_posix: str) -> dict[str, Any]:
    full = repo_root / rel_posix
    if not full.is_file():
        return {"exists": False, "loc": 0, "bytes": 0, "binary": False, "header": "", "doc_title": ""}

    size_bytes = full.stat().st_size
    if full.suffix.lower() in BINARY_EXTENSIONS:
        return {"exists": True, "loc": 0, "bytes": size_bytes, "binary": True, "header": "", "doc_title": ""}

    raw = full.read_bytes()
    if b"\x00" in raw[:4096]:
        return {"exists": True, "loc": 0, "bytes": size_bytes, "binary": True, "header": "", "doc_title": ""}

    text = raw.decode("utf-8", errors="replace")
    loc = text.count("\n")
    if text and not text.endswith("\n"):
        loc += 1

    doc_title = ""
    if full.suffix.lower() == ".md":
        doc_title, header = extract_markdown_summary(text)
    else:
        header = extract_header_summary(full, text)

    return {
        "exists": True,
        "loc": loc,
        "bytes": size_bytes,
        "binary": False,
        "header": header,
        "doc_title": doc_title,
    }


def validate_manifest(repo_root: Path, manifest: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []

    if manifest.get("schema_version") != 1:
        errors.append(f"Unsupported schema_version: {manifest.get('schema_version')!r}")

    layers = manifest.get("layers", [])
    valid_layer_ids = {item["id"] for item in layers if isinstance(item, dict) and "id" in item}
    if not valid_layer_ids:
        errors.append("Manifest must define at least one layer.")

    parent_docs = manifest.get("parent_docs", [])
    if not isinstance(parent_docs, list) or not parent_docs:
        errors.append("Manifest must define a non-empty parent_docs list.")
        return errors, {}

    seen_doc_ids: set[str] = set()
    seen_sub_ids: set[str] = set()
    mapped_files: set[str] = set()
    duplicate_files: list[str] = []
    missing_files: list[str] = []
    missing_docs: list[str] = []
    bad_cross_refs: list[str] = []

    doc_ids = {doc.get("id") for doc in parent_docs if isinstance(doc, dict) and doc.get("id")}

    for doc in parent_docs:
        doc_id = doc.get("id", "")
        doc_path = doc.get("path", "")
        if not doc_id or doc_id in seen_doc_ids:
            errors.append(f"Invalid or duplicate parent_doc id: {doc_id!r}")
        seen_doc_ids.add(doc_id)

        if not doc_path:
            errors.append(f"Parent doc {doc_id!r} missing path.")
        elif not doc.get("optional", False) and not (repo_root / doc_path).is_file():
            missing_docs.append(doc_path)

        doc_layer = doc.get("layer", "doc")
        if doc_layer not in valid_layer_ids:
            errors.append(f"Parent doc {doc_id!r} uses unknown layer {doc_layer!r}.")

        for ref in doc.get("cross_refs", []):
            if ref not in doc_ids:
                bad_cross_refs.append(f"parent_doc:{doc_id} -> {ref}")

        for sub in doc.get("subsystems", []):
            sub_id = sub.get("id", "")
            if not sub_id or sub_id in seen_sub_ids:
                errors.append(f"Invalid or duplicate subsystem id: {sub_id!r}")
            seen_sub_ids.add(sub_id)

            sub_layer = sub.get("layer", "")
            if sub_layer not in valid_layer_ids:
                errors.append(f"Subsystem {sub_id!r} uses unknown layer {sub_layer!r}.")

            for entry in sub.get("files", []):
                fpath = entry.get("path", "")
                if not fpath:
                    errors.append(f"Subsystem {sub_id!r} contains file entry without path.")
                    continue
                if fpath.startswith("/") or ".." in Path(fpath).parts:
                    errors.append(f"File path must be clean repo-relative POSIX: {fpath!r}")
                    continue
                if fpath in mapped_files:
                    duplicate_files.append(fpath)
                mapped_files.add(fpath)

                flayer = entry.get("layer", sub_layer)
                if flayer not in valid_layer_ids:
                    errors.append(f"File {fpath!r} uses unknown layer {flayer!r}.")

                if not (repo_root / fpath).is_file():
                    missing_files.append(fpath)

                for ref in entry.get("cross_refs", []):
                    if ref not in doc_ids:
                        bad_cross_refs.append(f"file:{fpath} -> {ref}")

    if duplicate_files:
        errors.append("Duplicate child files in manifest: " + ", ".join(sorted(duplicate_files)))
    if missing_docs:
        errors.append("Missing required parent docs: " + ", ".join(sorted(missing_docs)))
    if missing_files:
        errors.append("Missing child files: " + ", ".join(sorted(missing_files)))
    if bad_cross_refs:
        errors.append("Broken cross_refs: " + ", ".join(sorted(bad_cross_refs)))

    scan_roots = manifest.get("scan_roots", [])
    scan_ignore = manifest.get("scan_ignore", [])
    unmapped: list[str] = []
    for root_rel in scan_roots:
        root_dir = repo_root / root_rel
        if not root_dir.is_dir():
            continue
        for candidate in sorted(root_dir.rglob("*")):
            if not candidate.is_file():
                continue
            rel_posix = to_posix(candidate.relative_to(repo_root))
            if is_ignored_path(rel_posix, scan_ignore):
                continue
            if rel_posix not in mapped_files:
                unmapped.append(rel_posix)

    if unmapped:
        errors.append("Unmapped source files under scan_roots: " + ", ".join(sorted(unmapped)))

    stats = {
        "parent_docs": len(parent_docs),
        "subsystems": len(seen_sub_ids),
        "child_files": len(mapped_files),
    }
    return errors, stats


def build_tree_data(repo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    layer_labels = {item["id"]: item["label"] for item in manifest["layers"]}
    crate_loc: dict[str, int] = {}
    crate_files: dict[str, int] = {}
    layer_counts: dict[str, int] = {item["id"]: 0 for item in manifest["layers"]}

    total_files = 0
    total_loc = 0
    total_subsystems = 0
    doc_nodes: list[dict[str, Any]] = []

    for doc in manifest["parent_docs"]:
        doc_meta = read_file_meta(repo_root, doc["path"])
        doc_summary = doc.get("summary") or doc_meta["header"]
        doc_files = 0
        doc_loc = 0
        sub_nodes: list[dict[str, Any]] = []

        for sub in doc.get("subsystems", []):
            total_subsystems += 1
            sub_layer = sub["layer"]
            sub_files = 0
            sub_loc = 0
            file_nodes: list[dict[str, Any]] = []

            for entry in sub.get("files", []):
                fpath = entry["path"]
                meta = read_file_meta(repo_root, fpath)
                flayer = entry.get("layer") or infer_layer(fpath, sub_layer)
                role_summary = entry.get("summary", "").strip()
                header_summary = meta["header"].strip()
                display_summary = role_summary or header_summary or "Repository file."

                fnode = {
                    "path": fpath,
                    "name": fpath.rsplit("/", 1)[-1],
                    "dir": fpath.rsplit("/", 1)[0] if "/" in fpath else "",
                    "layer": flayer,
                    "layer_label": layer_labels.get(flayer, flayer),
                    "loc": meta["loc"],
                    "bytes": meta["bytes"],
                    "binary": meta["binary"],
                    "exists": meta["exists"],
                    "summary": display_summary,
                    "header": header_summary if header_summary and header_summary != display_summary else "",
                    "cross_refs": sorted(entry.get("cross_refs", [])),
                }
                file_nodes.append(fnode)

                sub_files += 1
                sub_loc += meta["loc"]
                total_files += 1
                total_loc += meta["loc"]
                layer_counts[flayer] = layer_counts.get(flayer, 0) + 1

                top = fpath.split("/", 1)[0] if "/" in fpath else "root"
                crate_loc[top] = crate_loc.get(top, 0) + meta["loc"]
                crate_files[top] = crate_files.get(top, 0) + 1

            sub_nodes.append(
                {
                    "id": sub["id"],
                    "title": sub["title"],
                    "layer": sub_layer,
                    "layer_label": layer_labels.get(sub_layer, sub_layer),
                    "summary": sub.get("summary", ""),
                    "file_count": sub_files,
                    "loc": sub_loc,
                    "files": file_nodes,
                }
            )
            doc_files += sub_files
            doc_loc += sub_loc

        doc_nodes.append(
            {
                "id": doc["id"],
                "path": doc["path"],
                "title": doc["title"],
                "layer": doc["layer"],
                "layer_label": layer_labels.get(doc["layer"], doc["layer"]),
                "optional": bool(doc.get("optional", False)),
                "exists": doc_meta["exists"],
                "doc_loc": doc_meta["loc"],
                "summary": doc_summary,
                "header": doc_meta["header"] if doc_meta["header"] and doc_meta["header"] != doc_summary else "",
                "cross_refs": sorted(doc.get("cross_refs", [])),
                "file_count": doc_files,
                "loc": doc_loc,
                "subsystems": sub_nodes,
            }
        )

    areas = [
        {"name": name, "files": crate_files[name], "loc": crate_loc[name]}
        for name in sorted(crate_files, key=lambda key: (-crate_loc[key], key))
    ]

    return {
        "title": manifest["title"],
        "subtitle": manifest["subtitle"],
        "root_description": manifest["root_description"],
        "layers": manifest["layers"],
        "stats": {
            "parent_docs": len(doc_nodes),
            "subsystems": total_subsystems,
            "child_files": total_files,
            "total_loc": total_loc,
            "layer_counts": layer_counts,
            "areas": areas,
        },
        "parent_docs": doc_nodes,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
:root {
  color-scheme: light;
  --paper: #ffffff;
  --ink: #0e0f12;
  --panel: #f4f5f7;
  --rule: #c6cad1;
  --muted: #555960;
  --body: #2c3038;
  --signal: #c6ff3d;
  --term-bg: #0e0f12;
  --term-surface: #161920;
  --term-line: #3a3f4a;
  --term-text: #f4f5f7;
  --term-muted: #a1a8b5;
  --radius: 0;
  --scanline: repeating-linear-gradient(0deg, rgba(255,255,255,.028) 0 1px, transparent 1px 3px);
  --font-sans: "Helvetica Neue", "Segoe UI", system-ui, -apple-system, sans-serif;
  --font-mono: ui-monospace, "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;

  --bg: var(--paper);
  --surface: var(--paper);
  --surface-alt: var(--panel);
  --text: var(--ink);
  --text-body: var(--body);
  --text-muted: var(--muted);
  --border: var(--ink);
  --border-soft: var(--rule);
  --shadow-color: var(--ink);
  --grid-dot: #d0d5dd;
  --edge-color: #9ba3af;
  --edge-active: var(--ink);
  --svg-root-bg: var(--term-bg);
  --svg-root-fg: var(--term-text);
  --svg-root-muted: var(--term-muted);
  --svg-doc-bg: var(--ink);
  --svg-doc-fg: var(--paper);
  --svg-doc-muted: #b8bec8;
  --svg-sub-bg: var(--panel);
  --svg-sub-fg: var(--ink);
  --svg-sub-muted: var(--muted);
  --svg-file-bg: var(--paper);
  --svg-file-fg: var(--ink);
  --svg-file-muted: var(--muted);
  --svg-toggle-bg: var(--paper);
  --svg-toggle-fg: var(--ink);
}
html[data-theme="dark"] {
  color-scheme: dark;
  --bg: var(--term-bg);
  --surface: var(--term-surface);
  --surface-alt: #1d212a;
  --text: var(--term-text);
  --text-body: #d6dbe3;
  --text-muted: var(--term-muted);
  --border: var(--term-line);
  --border-soft: #2a2f3a;
  --shadow-color: #000000;
  --grid-dot: #262b36;
  --edge-color: #464d5c;
  --edge-active: var(--signal);
  --svg-root-bg: #161920;
  --svg-root-fg: var(--term-text);
  --svg-root-muted: var(--term-muted);
  --svg-doc-bg: #222733;
  --svg-doc-fg: var(--term-text);
  --svg-doc-muted: var(--term-muted);
  --svg-sub-bg: #181c24;
  --svg-sub-fg: var(--term-text);
  --svg-sub-muted: var(--term-muted);
  --svg-file-bg: #12151b;
  --svg-file-fg: var(--term-text);
  --svg-file-muted: var(--term-muted);
  --svg-toggle-bg: var(--term-bg);
  --svg-toggle-fg: var(--term-text);
}
* {
  box-sizing: border-box;
  border-radius: var(--radius);
}
html, body {
  margin: 0;
  padding: 0;
}
body {
  font-family: var(--font-sans);
  background: var(--bg);
  color: var(--text);
  line-height: 1.4;
  font-size: 13px;
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}
code, .mono {
  font-family: var(--font-mono);
}
button, input {
  font-family: inherit;
}
.hidden {
  display: none !important;
}

/* Terminal top status bar */
.topbar {
  background: var(--term-bg);
  background-image: var(--scanline);
  color: var(--term-text);
  border-bottom: 2px solid var(--ink);
  flex-shrink: 0;
}
html[data-theme="dark"] .topbar {
  border-bottom-color: var(--term-line);
}
.topbar-inner {
  padding: 10px 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 240px;
}
.brand-mark {
  width: 34px;
  height: 34px;
  border: 1px solid var(--term-line);
  flex-shrink: 0;
  display: block;
}
.brand-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
}
.live-dot {
  width: 7px;
  height: 7px;
  background: var(--signal);
  display: inline-block;
  flex-shrink: 0;
}
.brand h1 {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--term-text);
}
.brand p {
  margin: 2px 0 0;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--term-muted);
}
.stats-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.stat-card {
  background: var(--term-surface);
  border: 1px solid var(--term-line);
  padding: 4px 9px;
  display: flex;
  align-items: baseline;
  gap: 6px;
}
.stat-val {
  font-family: var(--font-mono);
  font-size: 13px;
  font-weight: 700;
  color: var(--signal);
  font-variant-numeric: tabular-nums;
}
.stat-lbl {
  font-family: var(--font-mono);
  font-size: 10px;
  color: var(--term-muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

/* Controls strip */
.controls {
  background: var(--bg);
  border-bottom: 1px solid var(--border-soft);
  padding: 9px 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  flex-shrink: 0;
}
.controls-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px;
}
.view-switch {
  display: inline-flex;
  align-items: stretch;
  margin-right: 4px;
}
.view-switch .btn + .btn {
  margin-left: -1px;
}
.btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 5px 10px;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  cursor: pointer;
  white-space: nowrap;
}
.btn:hover {
  background: var(--surface-alt);
}
.btn:focus-visible {
  outline: 2px solid var(--border);
  outline-offset: 2px;
}
.btn.active {
  background: var(--signal);
  color: var(--ink);
  border: 2px solid var(--ink);
  box-shadow: 3px 3px 0 var(--shadow-color);
  position: relative;
  z-index: 2;
}
.search-wrap {
  position: relative;
  flex: 1 1 240px;
  max-width: 420px;
}
.search-wrap input {
  width: 100%;
  padding: 5px 54px 5px 10px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  font-family: var(--font-mono);
  font-size: 12px;
  outline: none;
}
.search-wrap input::placeholder {
  color: var(--text-muted);
}
.search-wrap input:focus {
  border-width: 2px;
  padding: 4px 53px 4px 9px;
}
.search-hint {
  position: absolute;
  right: 7px;
  top: 50%;
  transform: translateY(-50%);
  font-family: var(--font-mono);
  font-size: 10px;
  color: var(--text-muted);
  border: 1px solid var(--border-soft);
  padding: 0 5px;
  pointer-events: none;
}
.toolbar-sep {
  width: 1px;
  height: 20px;
  background: var(--border-soft);
  margin: 0 2px;
}
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  align-items: center;
}
.chip {
  border: 1px solid var(--border-soft);
  background: var(--surface-alt);
  color: var(--text-body);
  padding: 3px 8px;
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.chip:hover {
  border-color: var(--border);
  color: var(--text);
}
.chip.active {
  background: var(--signal);
  border: 1.5px solid var(--ink);
  color: var(--ink);
  box-shadow: 3px 3px 0 var(--shadow-color);
}
.chip .cnt {
  opacity: 0.72;
  font-variant-numeric: tabular-nums;
}
.match-count {
  margin-left: auto;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-variant-numeric: tabular-nums;
}

/* Main workspace */
.layout {
  flex: 1 1 auto;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 368px;
  gap: 14px;
  padding: 12px 16px 16px;
  min-height: 0;
  align-items: stretch;
}
.stage-panel {
  border: 2px solid var(--border);
  background: var(--surface);
  box-shadow: 4px 4px 0 var(--shadow-color);
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 540px;
  height: calc(100vh - 168px);
}

/* Graph view */
.graph-hud {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  background: var(--surface-alt);
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
.graph-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  font-family: var(--font-mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--text);
}
.sw {
  width: 9px;
  height: 9px;
  border: 1px solid var(--border);
  display: inline-block;
}
.sw-root { background: var(--svg-root-bg); }
.sw-doc { background: var(--svg-doc-bg); }
.sw-sub { background: var(--svg-sub-bg); }
.sw-file { background: var(--svg-file-bg); }
.sw-sig { background: var(--signal); border-color: var(--ink); }
.graph-actions {
  display: flex;
  align-items: center;
  gap: 4px;
}
.zoom-readout {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  min-width: 44px;
  text-align: center;
  color: var(--text);
  font-variant-numeric: tabular-nums;
}
.hud-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 2px 8px;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  cursor: pointer;
  line-height: 1.4;
}
.hud-btn:hover {
  background: var(--signal);
  color: var(--ink);
  border-color: var(--ink);
}
.graph-canvas-wrap {
  position: relative;
  flex: 1 1 auto;
  min-height: 0;
  overflow: hidden;
  background: var(--bg);
}
#treeSvg {
  width: 100%;
  height: 100%;
  display: block;
  cursor: grab;
  user-select: none;
  touch-action: none;
}
#treeSvg.dragging {
  cursor: grabbing;
}
.svg-node {
  cursor: pointer;
}
.svg-node:hover .node-hover-stroke {
  stroke-width: 2.2;
}
.svg-toggle {
  cursor: pointer;
}
.svg-toggle:hover rect {
  fill: var(--signal);
  stroke: var(--ink);
}
.svg-toggle:hover text {
  fill: var(--ink);
}
.graph-empty {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  font-family: var(--font-mono);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-muted);
  pointer-events: none;
}
.graph-hint-bar {
  padding: 4px 10px;
  border-top: 1px solid var(--border-soft);
  background: var(--surface-alt);
  font-family: var(--font-mono);
  font-size: 10px;
  color: var(--text-muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  flex-shrink: 0;
  display: flex;
  justify-content: space-between;
  gap: 10px;
}

/* Outline view */
.outline-wrap {
  flex: 1 1 auto;
  overflow: auto;
  padding: 14px;
}
.root-card {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 2px solid var(--border);
  background: var(--term-bg);
  background-image: var(--scanline);
  color: var(--term-text);
  cursor: pointer;
  box-shadow: 3px 3px 0 var(--shadow-color);
}
.root-card.selected {
  background: var(--signal);
  background-image: none;
  color: var(--ink);
  border-color: var(--ink);
}
.root-card.selected .root-sub {
  color: var(--ink);
}
.root-title {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 13px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.root-sub {
  font-size: 12px;
  color: var(--term-muted);
  margin-top: 2px;
}
.tree-list {
  list-style: none;
  margin: 0;
  padding: 0 0 0 22px;
  position: relative;
}
.tree-list::before {
  content: "";
  position: absolute;
  left: 8px;
  top: 0;
  bottom: 12px;
  width: 1px;
  background: var(--border-soft);
}
.tree-item {
  position: relative;
  margin-top: 6px;
}
.tree-item::before {
  content: "";
  position: absolute;
  left: -14px;
  top: 17px;
  width: 14px;
  height: 1px;
  background: var(--border-soft);
}
.node-row {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px;
  border: 1px solid transparent;
  cursor: pointer;
  min-width: 0;
}
.node-row:hover {
  background: var(--surface-alt);
  border-color: var(--border-soft);
}
.doc-row {
  border: 1.5px solid var(--border);
  background: var(--surface-alt);
  padding: 7px 10px;
}
.sub-row {
  border: 1px solid var(--border-soft);
  background: var(--surface);
  padding: 5px 8px;
}
.file-row {
  padding: 4px 8px;
  border: 1px solid transparent;
}
.node-row.matched {
  border-left: 4px solid var(--signal);
  border-color: var(--ink);
  border-left-color: var(--signal);
}
.node-row.selected {
  background: var(--signal);
  border: 1.5px solid var(--ink);
  color: var(--ink);
  box-shadow: 3px 3px 0 var(--shadow-color);
}
.node-row.selected .node-desc,
.node-row.selected .file-dir {
  color: var(--ink);
}
.node-row.selected .tag,
.node-row.selected .pill {
  background: var(--ink);
  color: var(--signal);
  border-color: var(--ink);
}
.toggle-btn {
  width: 22px;
  height: 20px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  line-height: 1;
  display: inline-grid;
  place-items: center;
  cursor: pointer;
  flex-shrink: 0;
  padding: 0;
}
.toggle-btn:hover {
  background: var(--ink);
  color: var(--signal);
}
.spacer {
  width: 22px;
  flex-shrink: 0;
}
.tag {
  font-family: var(--font-mono);
  font-size: 9.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 2px 5px;
  flex-shrink: 0;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
}
.tag-doc {
  background: var(--ink);
  color: var(--paper);
  border-color: var(--ink);
}
html[data-theme="dark"] .tag-doc {
  background: var(--term-text);
  color: var(--term-bg);
  border-color: var(--term-text);
}
.node-main {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.node-line {
  display: flex;
  align-items: baseline;
  gap: 7px;
  min-width: 0;
  flex-wrap: wrap;
}
.node-title {
  font-weight: 700;
  font-size: 12.5px;
}
.file-name {
  font-weight: 700;
  font-size: 12px;
}
.file-dir {
  color: var(--text-muted);
  font-size: 11px;
}
.node-desc {
  color: var(--text-body);
  font-size: 11.5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.pills {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
}
.pill {
  font-family: var(--font-mono);
  font-size: 10px;
  color: var(--text);
  background: var(--surface-alt);
  border: 1px solid var(--border-soft);
  padding: 1px 6px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.root-card .pill {
  background: var(--term-surface);
  color: var(--term-text);
  border-color: var(--term-line);
}
.root-card.selected .pill {
  background: var(--ink);
  color: var(--signal);
  border-color: var(--ink);
}
.pill-warn {
  border-color: var(--border);
  font-weight: 700;
  text-transform: uppercase;
}
.pill-ref {
  border-color: var(--border);
  font-weight: 700;
}
.empty-state {
  padding: 28px 16px;
  text-align: center;
  font-family: var(--font-mono);
  font-size: 12px;
  text-transform: uppercase;
  color: var(--text-muted);
}

/* Terminal Inspector (always dark cyberpunk terminal) */
.inspector {
  background: var(--term-bg);
  background-image: var(--scanline);
  color: var(--term-text);
  border: 2px solid var(--ink);
  box-shadow: 4px 4px 0 var(--shadow-color);
  display: flex;
  flex-direction: column;
  min-height: 540px;
  height: calc(100vh - 168px);
}
html[data-theme="dark"] .inspector {
  border-color: var(--term-line);
}
.insp-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  background: var(--term-surface);
  border-bottom: 1px solid var(--term-line);
  font-family: var(--font-mono);
  font-size: 10px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--term-muted);
  flex-shrink: 0;
}
.insp-topbar .left {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  color: var(--term-text);
  font-weight: 700;
}
.insp-scroll {
  padding: 14px;
  overflow-y: auto;
  flex: 1 1 auto;
}
.insp-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}
.term-tag {
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 2px 6px;
  border: 1px solid var(--term-line);
  color: var(--term-text);
  background: var(--term-surface);
}
.term-tag-sig {
  background: var(--signal);
  color: var(--ink);
  border-color: var(--signal);
}
.insp-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  color: var(--term-text);
  word-break: break-word;
  line-height: 1.25;
}
.path-bar {
  margin-top: 9px;
  display: flex;
  align-items: center;
  gap: 6px;
  background: var(--term-surface);
  border: 1px solid var(--term-line);
  padding: 5px 8px;
}
.path-bar code {
  font-size: 11px;
  color: var(--signal);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1 1 auto;
}
.copy-btn {
  border: 1px solid var(--term-line);
  background: var(--term-bg);
  color: var(--term-text);
  padding: 2px 8px;
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  cursor: pointer;
  flex-shrink: 0;
}
.copy-btn:hover {
  background: var(--signal);
  color: var(--ink);
  border-color: var(--signal);
}
.insp-section {
  margin-top: 13px;
  padding-top: 11px;
  border-top: 1px solid var(--term-line);
}
.insp-section h3 {
  margin: 0 0 6px;
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--term-muted);
}
.insp-text {
  margin: 0;
  font-size: 12.5px;
  color: var(--term-text);
  line-height: 1.45;
}
.insp-header-quote {
  margin: 0;
  padding: 7px 10px;
  border-left: 3px solid var(--signal);
  background: var(--term-surface);
  font-size: 12px;
  color: var(--term-muted);
  line-height: 1.45;
}
.metrics-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px;
}
.metric-box {
  background: var(--term-surface);
  border: 1px solid var(--term-line);
  padding: 7px 9px;
}
.metric-box .k {
  font-family: var(--font-mono);
  font-size: 9.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--term-muted);
}
.metric-box .v {
  font-family: var(--font-mono);
  font-size: 14px;
  font-weight: 700;
  color: var(--term-text);
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}
.crumbs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--term-muted);
}
.link-btn {
  border: none;
  background: transparent;
  padding: 2px 3px;
  margin: 0;
  color: var(--term-text);
  font-size: 11.5px;
  cursor: pointer;
  text-align: left;
  text-decoration: underline;
  text-decoration-color: var(--term-line);
  text-underline-offset: 2px;
}
.link-btn:hover {
  background: var(--signal);
  color: var(--ink);
  text-decoration: none;
}
.ref-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.ref-list li {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 11.5px;
  padding: 2px 0;
  border-bottom: 1px solid #222630;
}
.ref-list li:last-child {
  border-bottom: none;
}
.ref-list .loc {
  font-family: var(--font-mono);
  color: var(--term-muted);
  font-variant-numeric: tabular-nums;
  font-size: 10.5px;
  flex-shrink: 0;
}
.areas-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 4px;
}
.area-cell {
  background: var(--term-surface);
  border: 1px solid var(--term-line);
  padding: 4px 7px;
  font-family: var(--font-mono);
  font-size: 10px;
  color: var(--term-muted);
  display: flex;
  justify-content: space-between;
  gap: 4px;
  font-variant-numeric: tabular-nums;
}
.area-cell b {
  color: var(--term-text);
}

@media (max-width: 980px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .stage-panel {
    height: 68vh;
    min-height: 440px;
  }
  .inspector {
    height: auto;
    min-height: 320px;
    max-height: none;
  }
  .match-count {
    margin-left: 0;
    width: 100%;
  }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 16 16" shape-rendering="crispEdges" aria-hidden="true"><rect width="16" height="16" fill="#0e0f12"/><path fill="#c6ff3d" d="M2 3h4v1h-4zM10 3h4v1h-4zM2 4h1v1h-1zM5 4h1v1h-1zM10 4h1v1h-1zM13 4h1v1h-1zM2 5h1v1h-1zM5 5h6v1h-6zM13 5h1v1h-1zM2 6h4v1h-4zM10 6h4v1h-4zM3 7h1v1h-1zM12 7h1v1h-1zM4 8h1v1h-1zM11 8h1v1h-1zM5 9h1v1h-1zM10 9h1v1h-1zM6 10h4v1h-4zM6 11h1v1h-1zM9 11h1v1h-1zM6 12h1v1h-1zM9 12h1v1h-1zM6 13h4v1h-4z"/></svg>
      <div>
        <div class="brand-title-row">
          <span class="live-dot" aria-hidden="true"></span>
          <h1 id="pageTitle"></h1>
        </div>
        <p id="pageSubtitle"></p>
      </div>
    </div>
    <div class="stats-strip" id="statsStrip"></div>
  </div>
</header>

<section class="controls" aria-label="Map controls">
  <div class="controls-row">
    <div class="view-switch" role="group" aria-label="View mode">
      <button class="btn active" id="viewGraphBtn" data-view="graph" type="button">Graph</button>
      <button class="btn" id="viewOutlineBtn" data-view="outline" type="button">Outline</button>
    </div>
    <div class="search-wrap">
      <input id="searchInput" type="search" placeholder="Filter path, doc, summary... (Enter = focus)" aria-label="Filter map">
      <span class="search-hint">/</span>
    </div>
    <span class="toolbar-sep" aria-hidden="true"></span>
    <button class="btn" id="expandAllBtn" type="button">Expand all</button>
    <button class="btn" id="collapseSubsBtn" type="button">Subsystems</button>
    <button class="btn" id="collapseDocsBtn" type="button">Docs only</button>
    <button class="btn" id="themeBtn" type="button">Dark term</button>
  </div>
  <div class="controls-row">
    <div class="chips" id="layerChips"></div>
    <div class="match-count" id="matchCount"></div>
  </div>
</section>

<main class="layout">
  <section class="stage-panel" aria-label="Codebase tree view">
    <div id="graphView" style="display:flex;flex-direction:column;flex:1 1 auto;min-height:0;">
      <div class="graph-hud">
        <div class="graph-meta">
          <span class="legend-item"><i class="sw sw-root"></i>Root</span>
          <span class="legend-item"><i class="sw sw-doc"></i>Doc</span>
          <span class="legend-item"><i class="sw sw-sub"></i>Subsystem</span>
          <span class="legend-item"><i class="sw sw-file"></i>File</span>
          <span class="legend-item"><i class="sw sw-sig"></i>Active</span>
        </div>
        <div class="graph-actions">
          <button class="hud-btn" id="zoomOutBtn" type="button" aria-label="Zoom out">-</button>
          <span class="zoom-readout" id="zoomReadout">100%</span>
          <button class="hud-btn" id="zoomInBtn" type="button" aria-label="Zoom in">+</button>
          <button class="hud-btn" id="fitBtn" type="button">Fit</button>
        </div>
      </div>
      <div class="graph-canvas-wrap" id="graphWrap">
        <svg id="treeSvg" role="img" aria-label="Interactive horizontal documentation to source tree graph">
          <defs>
            <pattern id="gridPattern" width="24" height="24" patternUnits="userSpaceOnUse">
              <rect id="gridDot" x="0" y="0" width="2" height="2" fill="#d0d5dd"></rect>
            </pattern>
          </defs>
          <rect width="100%" height="100%" fill="url(#gridPattern)"></rect>
          <g id="treeViewport">
            <g id="edgesLayer"></g>
            <g id="nodesLayer"></g>
          </g>
        </svg>
        <div class="graph-empty hidden" id="graphEmpty">No matching nodes</div>
      </div>
      <div class="graph-hint-bar">
        <span>Drag pan / Wheel zoom / Click node / [+N] expand branch</span>
        <span>Keys: / search, Enter focus, F fit, +/- zoom</span>
      </div>
    </div>
    <div id="outlineView" class="outline-wrap hidden">
      <div id="treeRoot"></div>
    </div>
  </section>

  <aside class="inspector" aria-label="Node inspector">
    <div class="insp-topbar">
      <span class="left"><span class="live-dot" aria-hidden="true"></span>Inspector</span>
      <span id="inspKindLabel">ROOT</span>
    </div>
    <div class="insp-scroll" id="inspectorBody"></div>
  </aside>
</main>

<script id="docmap-data" type="application/json">__DOCMAP_JSON__</script>
<script>
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("docmap-data").textContent);

  const LAYOUT = {
    colX: [0, 324, 684, 1056],
    w: [248, 278, 290, 308],
    h: [76, 62, 52, 36],
    toggleW: 36,
    toggleH: 18,
    gapFile: 7,
    gapSub: 10,
    gapDoc: 18,
    fitPad: 34,
  };

  const state = {
    view: "graph",
    query: "",
    layer: "all",
    selectedKey: "root",
    expanded: new Set(),
    cam: { x: 24, y: 24, k: 0.72 },
    hasFitted: false,
  };

  // Initial state: Root -> Parent Docs -> Subsystems visible cleanly.
  for (const doc of DATA.parent_docs) {
    state.expanded.add("doc:" + doc.id);
  }

  const index = new Map();
  const docById = new Map();
  let lastGraphNodes = new Map();
  let lastFirstMatchKey = null;
  let panAnimRaf = 0;

  index.set("root", { kind: "root", key: "root", node: DATA, parentKey: null });
  for (const doc of DATA.parent_docs) {
    const docKey = "doc:" + doc.id;
    docById.set(doc.id, doc);
    index.set(docKey, { kind: "doc", key: docKey, node: doc, parentKey: "root" });
    for (const sub of doc.subsystems) {
      const subKey = "sub:" + sub.id;
      index.set(subKey, { kind: "sub", key: subKey, node: sub, doc, parentKey: docKey });
      for (const file of sub.files) {
        const fileKey = "file:" + file.path;
        index.set(fileKey, { kind: "file", key: fileKey, node: file, doc, sub, parentKey: subKey });
      }
    }
  }

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function trunc(str, max) {
    const s = String(str == null ? "" : str);
    if (s.length <= max) return s;
    return s.slice(0, Math.max(0, max - 2)) + "..";
  }

  function fmtNum(n) {
    return Number(n || 0).toLocaleString("en-US");
  }

  function fmtBytes(n) {
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KiB";
    return (n / (1024 * 1024)).toFixed(2) + " MiB";
  }

  function prefersReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function initTheme() {
    let saved = "";
    try {
      saved = localStorage.getItem("docmap-theme") || "";
    } catch (_) {}
    // Default strictly to light laboratory theme unless user explicitly chose dark.
    applyTheme(saved === "dark" ? "dark" : "light", false);
  }

  function applyTheme(theme, rerender) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("themeBtn");
    btn.textContent = theme === "dark" ? "Light lab" : "Dark term";
    const gridDot = document.getElementById("gridDot");
    if (gridDot) {
      gridDot.setAttribute("fill", theme === "dark" ? "#262b36" : "#d0d5dd");
    }
    try {
      localStorage.setItem("docmap-theme", theme);
    } catch (_) {}
    if (rerender !== false && state.view === "graph") {
      renderGraph();
    }
  }

  function setView(view) {
    state.view = view === "outline" ? "outline" : "graph";
    const graphBtn = document.getElementById("viewGraphBtn");
    const outlineBtn = document.getElementById("viewOutlineBtn");
    const graphView = document.getElementById("graphView");
    const outlineView = document.getElementById("outlineView");
    graphBtn.classList.toggle("active", state.view === "graph");
    outlineBtn.classList.toggle("active", state.view === "outline");
    graphView.classList.toggle("hidden", state.view !== "graph");
    outlineView.classList.toggle("hidden", state.view !== "outline");
    if (state.view === "graph") {
      renderGraph();
      if (!state.hasFitted) fitToViewport(false);
    } else {
      renderOutline();
    }
  }

  function renderHeader() {
    document.getElementById("pageTitle").textContent = DATA.title;
    document.getElementById("pageSubtitle").textContent = DATA.subtitle;
    const s = DATA.stats;
    const statsHtml = [
      { v: fmtNum(s.parent_docs), l: "Docs" },
      { v: fmtNum(s.subsystems), l: "Subsystems" },
      { v: fmtNum(s.child_files), l: "Files" },
      { v: fmtNum(s.total_loc), l: "LOC" },
    ].map(function (item) {
      return '<div class="stat-card"><span class="stat-val">' + esc(item.v) + '</span><span class="stat-lbl">' + esc(item.l) + '</span></div>';
    }).join("");
    document.getElementById("statsStrip").innerHTML = statsHtml;
  }

  function renderChips() {
    const chips = [{ id: "all", label: "All", count: DATA.stats.child_files }];
    for (const layer of DATA.layers) {
      const count = DATA.stats.layer_counts[layer.id] || 0;
      if (count > 0) {
        chips.push({ id: layer.id, label: layer.label, count: count });
      }
    }
    const html = chips.map(function (c) {
      const active = state.layer === c.id ? " active" : "";
      return '<button type="button" class="chip' + active + '" data-layer="' + esc(c.id) + '">' + esc(c.label) + ' <span class="cnt">' + fmtNum(c.count) + '</span></button>';
    }).join("");
    document.getElementById("layerChips").innerHTML = html;
  }

  function fileDirectMatch(file, doc, sub, q) {
    if (state.layer !== "all" && file.layer !== state.layer) return false;
    if (!q) return true;
    const hay = [file.path, file.summary, file.header, file.layer_label, sub.title, doc.title, doc.path].join(" ").toLowerCase();
    return hay.indexOf(q) !== -1;
  }

  function buildFilteredModel() {
    const q = state.query.trim().toLowerCase();
    const filtering = q.length > 0 || state.layer !== "all";
    let visibleFiles = 0;
    let visibleDocs = 0;
    let visibleSubs = 0;
    let firstMatchKey = null;

    const docs = [];
    for (const doc of DATA.parent_docs) {
      const docKey = "doc:" + doc.id;
      const docTextMatch = q.length > 0 && (doc.title + " " + doc.path + " " + doc.summary + " " + doc.header).toLowerCase().indexOf(q) !== -1;
      const subs = [];
      let docFileCount = 0;

      for (const sub of doc.subsystems) {
        const subKey = "sub:" + sub.id;
        const subTextMatch = q.length > 0 && (sub.title + " " + sub.summary + " " + sub.layer_label).toLowerCase().indexOf(q) !== -1;
        const files = [];

        for (const file of sub.files) {
          if (state.layer !== "all" && file.layer !== state.layer) continue;
          const fileKey = "file:" + file.path;
          const isDirectFile = q.length > 0 && [file.path, file.name, file.summary, file.header, file.layer_label].join(" ").toLowerCase().indexOf(q) !== -1;
          const keep = !q || isDirectFile || (subTextMatch && state.layer === "all") || (docTextMatch && state.layer === "all") || fileDirectMatch(file, doc, sub, q);
          if (!keep) continue;
          files.push({ data: file, key: fileKey, matched: q.length > 0 && isDirectFile });
          if (q.length > 0 && isDirectFile && !firstMatchKey) {
            firstMatchKey = fileKey;
          }
        }

        if (files.length === 0) continue;
        visibleSubs += 1;
        visibleFiles += files.length;
        docFileCount += files.length;
        if (q.length > 0 && subTextMatch && !firstMatchKey) firstMatchKey = subKey;
        subs.push({
          data: sub,
          key: subKey,
          matched: q.length > 0 && subTextMatch,
          files: files,
        });
      }

      if (subs.length === 0) continue;
      visibleDocs += 1;
      if (q.length > 0 && docTextMatch && !firstMatchKey) firstMatchKey = docKey;
      docs.push({
        data: doc,
        key: docKey,
        matched: q.length > 0 && docTextMatch,
        fileCount: docFileCount,
        subs: subs,
      });
    }

    if (filtering && !firstMatchKey && docs.length > 0) {
      firstMatchKey = docs[0].subs[0].files[0].key;
    }

    return {
      q: q,
      filtering: filtering,
      docs: docs,
      visibleDocs: visibleDocs,
      visibleSubs: visibleSubs,
      visibleFiles: visibleFiles,
      firstMatchKey: firstMatchKey,
    };
  }

  function updateMatchCount(model) {
    const el = document.getElementById("matchCount");
    if (model.filtering) {
      el.textContent = fmtNum(model.visibleFiles) + " / " + fmtNum(DATA.stats.child_files) + " files (" + fmtNum(model.visibleDocs) + " docs)";
    } else {
      el.textContent = fmtNum(DATA.stats.parent_docs) + " docs / " + fmtNum(DATA.stats.subsystems) + " sub / " + fmtNum(DATA.stats.child_files) + " files";
    }
  }

  function ancestorSet(key) {
    const set = new Set();
    let cur = index.get(key);
    while (cur) {
      set.add(cur.key);
      cur = cur.parentKey ? index.get(cur.parentKey) : null;
    }
    return set;
  }

  function computeGraphLayout(model) {
    const nodes = [];
    const nodeMap = new Map();
    const edges = [];

    const docNodes = [];
    for (const d of model.docs) {
      const docExpanded = model.filtering || state.expanded.has(d.key);
      const subNodes = [];
      if (docExpanded) {
        for (const s of d.subs) {
          const subExpanded = model.filtering || state.expanded.has(s.key);
          const fileNodes = [];
          if (subExpanded) {
            for (const f of s.files) {
              const fn = {
                kind: "file",
                level: 3,
                key: f.key,
                data: f.data,
                matched: f.matched,
                dimmed: model.q.length > 0 && !f.matched && !s.matched && !d.matched,
                x: LAYOUT.colX[3],
                y: 0,
                w: LAYOUT.w[3],
                h: LAYOUT.h[3],
                subtreeH: LAYOUT.h[3],
                children: [],
                hiddenCount: 0,
                expanded: false,
                parentKey: s.key,
              };
              fileNodes.push(fn);
            }
          }

          let subSubtreeH = LAYOUT.h[2];
          if (fileNodes.length > 0) {
            const sum = fileNodes.reduce(function (a, c) { return a + c.subtreeH; }, 0) + LAYOUT.gapFile * (fileNodes.length - 1);
            subSubtreeH = Math.max(LAYOUT.h[2], sum);
          }

          const sn = {
            kind: "sub",
            level: 2,
            key: s.key,
            data: s.data,
            matched: s.matched,
            dimmed: model.q.length > 0 && !s.matched && !d.matched && !s.files.some(function (f) { return f.matched; }),
            x: LAYOUT.colX[2],
            y: 0,
            w: LAYOUT.w[2],
            h: LAYOUT.h[2],
            subtreeH: subSubtreeH,
            children: fileNodes,
            hiddenCount: subExpanded ? 0 : s.files.length,
            totalChildren: s.files.length,
            expanded: subExpanded,
            parentKey: d.key,
          };
          subNodes.push(sn);
        }
      }

      let docSubtreeH = LAYOUT.h[1];
      if (subNodes.length > 0) {
        const sum = subNodes.reduce(function (a, c) { return a + c.subtreeH; }, 0) + LAYOUT.gapSub * (subNodes.length - 1);
        docSubtreeH = Math.max(LAYOUT.h[1], sum);
      }

      const dn = {
        kind: "doc",
        level: 1,
        key: d.key,
        data: d.data,
        fileCount: d.fileCount,
        matched: d.matched,
        dimmed: false,
        x: LAYOUT.colX[1],
        y: 0,
        w: LAYOUT.w[1],
        h: LAYOUT.h[1],
        subtreeH: docSubtreeH,
        children: subNodes,
        hiddenCount: docExpanded ? 0 : d.subs.length,
        totalChildren: d.subs.length,
        expanded: docExpanded,
        parentKey: "root",
      };
      docNodes.push(dn);
    }

    let rootSubtreeH = LAYOUT.h[0];
    if (docNodes.length > 0) {
      const sum = docNodes.reduce(function (a, c) { return a + c.subtreeH; }, 0) + LAYOUT.gapDoc * (docNodes.length - 1);
      rootSubtreeH = Math.max(LAYOUT.h[0], sum);
    }

    const rootNode = {
      kind: "root",
      level: 0,
      key: "root",
      data: DATA,
      matched: false,
      dimmed: false,
      x: LAYOUT.colX[0],
      y: 0,
      w: LAYOUT.w[0],
      h: LAYOUT.h[0],
      subtreeH: rootSubtreeH,
      children: docNodes,
      hiddenCount: 0,
      totalChildren: docNodes.length,
      expanded: true,
      parentKey: null,
    };

    function gapForLevel(level) {
      if (level === 0) return LAYOUT.gapDoc;
      if (level === 1) return LAYOUT.gapSub;
      return LAYOUT.gapFile;
    }

    function place(node, topY) {
      if (node.children.length === 0) {
        node.y = Math.round(topY + (node.subtreeH - node.h) / 2);
      } else {
        const gap = gapForLevel(node.level);
        const total = node.children.reduce(function (a, c) { return a + c.subtreeH; }, 0) + gap * (node.children.length - 1);
        let cursor = topY + (node.subtreeH - total) / 2;
        for (const child of node.children) {
          place(child, cursor);
          cursor += child.subtreeH + gap;
        }
        const first = node.children[0];
        const last = node.children[node.children.length - 1];
        const center = ((first.y + first.h / 2) + (last.y + last.h / 2)) / 2;
        node.y = Math.round(center - node.h / 2);
      }
      nodes.push(node);
      nodeMap.set(node.key, node);
      for (const child of node.children) {
        edges.push({ from: node, to: child });
      }
    }

    if (docNodes.length > 0) {
      place(rootNode, 0);
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      const right = n.x + n.w + (n.totalChildren > 0 && n.level > 0 ? LAYOUT.toggleW : 0) + 6;
      if (n.x < minX) minX = n.x;
      if (n.y < minY) minY = n.y;
      if (right > maxX) maxX = right;
      if (n.y + n.h + 6 > maxY) maxY = n.y + n.h + 6;
    }
    if (!isFinite(minX)) {
      minX = 0; minY = 0; maxX = 400; maxY = 200;
    }

    return {
      nodes: nodes,
      nodeMap: nodeMap,
      edges: edges,
      bounds: { minX: minX, minY: minY, maxX: maxX, maxY: maxY, w: maxX - minX, h: maxY - minY },
    };
  }

  function applyCamera() {
    const vp = document.getElementById("treeViewport");
    vp.setAttribute("transform", "translate(" + state.cam.x.toFixed(1) + "," + state.cam.y.toFixed(1) + ") scale(" + state.cam.k.toFixed(4) + ")");
    document.getElementById("zoomReadout").textContent = Math.round(state.cam.k * 100) + "%";
  }

  function animateCamera(target, duration) {
    if (panAnimRaf) {
      cancelAnimationFrame(panAnimRaf);
      panAnimRaf = 0;
    }
    if (!duration || prefersReducedMotion()) {
      state.cam = { x: target.x, y: target.y, k: target.k };
      applyCamera();
      return;
    }
    const start = { x: state.cam.x, y: state.cam.y, k: state.cam.k };
    const t0 = performance.now();
    function step(now) {
      const p = Math.min(1, (now - t0) / duration);
      const ease = 1 - Math.pow(1 - p, 3);
      state.cam.x = start.x + (target.x - start.x) * ease;
      state.cam.y = start.y + (target.y - start.y) * ease;
      state.cam.k = start.k + (target.k - start.k) * ease;
      applyCamera();
      if (p < 1) {
        panAnimRaf = requestAnimationFrame(step);
      } else {
        panAnimRaf = 0;
      }
    }
    panAnimRaf = requestAnimationFrame(step);
  }

  function fitToViewport(animate) {
    const wrap = document.getElementById("graphWrap");
    const rect = wrap.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 40) return;
    const model = buildFilteredModel();
    const layout = computeGraphLayout(model);
    if (layout.nodes.length === 0) return;
    const b = layout.bounds;
    const pad = LAYOUT.fitPad;
    const sx = (rect.width - pad * 2) / b.w;
    const sy = (rect.height - pad * 2) / b.h;
    const k = Math.max(0.22, Math.min(1.08, Math.min(sx, sy)));
    const x = (rect.width - b.w * k) / 2 - b.minX * k;
    const y = (rect.height - b.h * k) / 2 - b.minY * k;
    state.hasFitted = true;
    animateCamera({ x: x, y: y, k: k }, animate ? 190 : 0);
  }

  function centerNode(key, animate) {
    const n = lastGraphNodes.get(key);
    if (!n) return;
    const wrap = document.getElementById("graphWrap");
    const rect = wrap.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 40) return;
    const targetK = Math.max(state.cam.k, n.kind === "file" ? 0.86 : 0.72);
    const k = Math.min(1.4, targetK);
    const cx = n.x + n.w / 2;
    const cy = n.y + n.h / 2;
    const x = rect.width / 2 - cx * k;
    const y = rect.height / 2 - cy * k;
    animateCamera({ x: x, y: y, k: k }, animate ? 210 : 0);
  }

  function zoomAt(factor, clientX, clientY) {
    const svg = document.getElementById("treeSvg");
    const rect = svg.getBoundingClientRect();
    const px = clientX != null ? clientX - rect.left : rect.width / 2;
    const py = clientY != null ? clientY - rect.top : rect.height / 2;
    const oldK = state.cam.k;
    const newK = Math.max(0.22, Math.min(2.4, oldK * factor));
    const wx = (px - state.cam.x) / oldK;
    const wy = (py - state.cam.y) / oldK;
    state.cam.k = newK;
    state.cam.x = px - wx * newK;
    state.cam.y = py - wy * newK;
    applyCamera();
  }

  function renderGraph() {
    const model = buildFilteredModel();
    updateMatchCount(model);
    lastFirstMatchKey = model.firstMatchKey;
    const emptyEl = document.getElementById("graphEmpty");
    const edgesLayer = document.getElementById("edgesLayer");
    const nodesLayer = document.getElementById("nodesLayer");

    if (model.docs.length === 0) {
      lastGraphNodes = new Map();
      edgesLayer.innerHTML = "";
      nodesLayer.innerHTML = "";
      emptyEl.classList.remove("hidden");
      return;
    }
    emptyEl.classList.add("hidden");

    const layout = computeGraphLayout(model);
    lastGraphNodes = layout.nodeMap;
    const activePath = ancestorSet(state.selectedKey);
    const dark = isDark();
    const ink = "#0e0f12";
    const sig = "#c6ff3d";
    const shadowCol = dark ? "#000000" : ink;
    const edgeIdle = dark ? "#464d5c" : "#a3aab5";
    const edgeActive = dark ? sig : ink;
    const borderStroke = dark ? "#3a3f4a" : ink;

    const idleEdges = [];
    const activeEdges = [];
    for (const e of layout.edges) {
      const fromRight = e.from.x + e.from.w + (e.from.totalChildren > 0 && e.from.level > 0 ? LAYOUT.toggleW : 0);
      const y1 = Math.round(e.from.y + e.from.h / 2) + 0.5;
      const x2 = e.to.x;
      const y2 = Math.round(e.to.y + e.to.h / 2) + 0.5;
      const midX = Math.round((fromRight + x2) / 2) + 0.5;
      const d = "M " + fromRight + " " + y1 + " H " + midX + " V " + y2 + " H " + x2;
      const onPath = activePath.has(e.from.key) && activePath.has(e.to.key);
      if (onPath) {
        activeEdges.push('<path d="' + d + '" fill="none" stroke="' + edgeActive + '" stroke-width="2.2" shape-rendering="crispEdges"></path>');
      } else {
        const op = e.to.dimmed ? ' opacity="0.28"' : "";
        idleEdges.push('<path d="' + d + '" fill="none" stroke="' + edgeIdle + '" stroke-width="1.2"' + op + ' shape-rendering="crispEdges"></path>');
      }
    }
    edgesLayer.innerHTML = idleEdges.join("") + activeEdges.join("");

    const nodeParts = [];
    for (const n of layout.nodes) {
      const sel = n.key === state.selectedKey;
      const op = n.dimmed && !sel ? ' opacity="0.38"' : "";
      const mono = 'ui-monospace, "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace';
      const sans = '"Helvetica Neue", "Segoe UI", system-ui, -apple-system, sans-serif';

      if (n.kind === "root") {
        const bg = sel ? sig : (dark ? "#161920" : ink);
        const fg = sel ? ink : "#f4f5f7";
        const muted = sel ? ink : "#a1a8b5";
        const stroke = sel ? ink : borderStroke;
        nodeParts.push(
          '<g class="svg-node" data-gselect="root" role="button" tabindex="0" aria-label="' + esc(DATA.title) + '">' +
          '<title>' + esc(DATA.title + " - " + DATA.root_description) + '</title>' +
          '<rect x="' + (n.x + 4) + '" y="' + (n.y + 4) + '" width="' + n.w + '" height="' + n.h + '" fill="' + shadowCol + '"></rect>' +
          '<rect class="node-hover-stroke" x="' + n.x + '" y="' + n.y + '" width="' + n.w + '" height="' + n.h + '" fill="' + bg + '" stroke="' + stroke + '" stroke-width="2"></rect>' +
          '<rect x="' + (n.x + 12) + '" y="' + (n.y + 13) + '" width="7" height="7" fill="' + (sel ? ink : sig) + '"></rect>' +
          '<text x="' + (n.x + 25) + '" y="' + (n.y + 20) + '" font-family="' + esc(mono) + '" font-size="9.5" font-weight="700" letter-spacing="0.8" fill="' + (sel ? ink : sig) + '">ROOT REPOSITORY</text>' +
          '<text x="' + (n.x + 12) + '" y="' + (n.y + 42) + '" font-family="' + esc(sans) + '" font-size="13" font-weight="700" fill="' + fg + '">' + esc(trunc(DATA.title, 28)) + '</text>' +
          '<text x="' + (n.x + 12) + '" y="' + (n.y + 60) + '" font-family="' + esc(mono) + '" font-size="10" fill="' + muted + '">' + esc(DATA.stats.parent_docs + " DOCS / " + DATA.stats.subsystems + " SUB / " + DATA.stats.child_files + " FILES") + '</text>' +
          '</g>'
        );
      } else if (n.kind === "doc") {
        const doc = n.data;
        const bg = sel ? sig : (dark ? "#222733" : ink);
        const fg = sel ? ink : "#f4f5f7";
        const muted = sel ? ink : "#b8bec8";
        const tagBg = sel ? ink : sig;
        const tagFg = sel ? sig : ink;
        const stroke = sel ? ink : (n.matched ? sig : borderStroke);
        const sw = sel || n.matched ? 2 : 1.5;
        const toggleLabel = n.expanded ? "[-]" : "[+" + n.hiddenCount + "]";
        const tx = n.x + n.w;
        const ty = Math.round(n.y + (n.h - LAYOUT.toggleH) / 2);
        nodeParts.push(
          '<g class="svg-node" data-gselect="' + esc(n.key) + '" role="button" tabindex="0"' + op + ' aria-label="' + esc(doc.title) + '">' +
          '<title>' + esc(doc.title + " (" + doc.path + ") - " + doc.summary) + '</title>' +
          '<rect x="' + (n.x + 3) + '" y="' + (n.y + 3) + '" width="' + n.w + '" height="' + n.h + '" fill="' + shadowCol + '"></rect>' +
          '<rect class="node-hover-stroke" x="' + n.x + '" y="' + n.y + '" width="' + n.w + '" height="' + n.h + '" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + sw + '"></rect>' +
          (n.matched && !sel ? '<rect x="' + n.x + '" y="' + n.y + '" width="4" height="' + n.h + '" fill="' + sig + '"></rect>' : '') +
          '<rect x="' + (n.x + 10) + '" y="' + (n.y + 10) + '" width="30" height="14" fill="' + tagBg + '"></rect>' +
          '<text x="' + (n.x + 25) + '" y="' + (n.y + 20) + '" text-anchor="middle" font-family="' + esc(mono) + '" font-size="8.5" font-weight="700" fill="' + tagFg + '">DOC</text>' +
          '<text x="' + (n.x + 46) + '" y="' + (n.y + 21) + '" font-family="' + esc(sans) + '" font-size="12" font-weight="700" fill="' + fg + '">' + esc(trunc(doc.title, 26)) + '</text>' +
          '<text x="' + (n.x + 10) + '" y="' + (n.y + 42) + '" font-family="' + esc(mono) + '" font-size="9.5" fill="' + muted + '">' + esc(trunc(doc.path, 26)) + '</text>' +
          '<text x="' + (n.x + n.w - 10) + '" y="' + (n.y + 54) + '" text-anchor="end" font-family="' + esc(mono) + '" font-size="9" font-weight="700" fill="' + muted + '">' + esc(n.fileCount + " FILES / " + fmtNum(doc.loc) + " LOC") + '</text>' +
          '<g class="svg-toggle" data-gtoggle="' + esc(n.key) + '">' +
          '<rect x="' + tx + '" y="' + ty + '" width="' + LAYOUT.toggleW + '" height="' + LAYOUT.toggleH + '" fill="' + (dark ? "#0e0f12" : "#ffffff") + '" stroke="' + borderStroke + '" stroke-width="1.3"></rect>' +
          '<text x="' + (tx + LAYOUT.toggleW / 2) + '" y="' + (ty + 12.5) + '" text-anchor="middle" font-family="' + esc(mono) + '" font-size="9.5" font-weight="700" fill="' + (dark ? "#f4f5f7" : ink) + '">' + esc(toggleLabel) + '</text>' +
          '</g></g>'
        );
      } else if (n.kind === "sub") {
        const sub = n.data;
        const bg = sel ? sig : (dark ? "#181c24" : "#f4f5f7");
        const fg = sel ? ink : (dark ? "#f4f5f7" : ink);
        const muted = sel ? ink : (dark ? "#a1a8b5" : "#555960");
        const stroke = sel ? ink : (n.matched && dark ? sig : borderStroke);
        const sw = sel || n.matched ? 2 : 1.5;
        const layerText = sub.layer_label.toUpperCase();
        const badgeW = Math.max(38, layerText.length * 6.4 + 10);
        const toggleLabel = n.expanded ? "[-]" : "[+" + n.hiddenCount + "]";
        const tx = n.x + n.w;
        const ty = Math.round(n.y + (n.h - LAYOUT.toggleH) / 2);
        nodeParts.push(
          '<g class="svg-node" data-gselect="' + esc(n.key) + '" role="button" tabindex="0"' + op + ' aria-label="' + esc(sub.title) + '">' +
          '<title>' + esc(sub.title + " - " + sub.summary) + '</title>' +
          '<rect x="' + (n.x + 2) + '" y="' + (n.y + 2) + '" width="' + n.w + '" height="' + n.h + '" fill="' + shadowCol + '"></rect>' +
          '<rect class="node-hover-stroke" x="' + n.x + '" y="' + n.y + '" width="' + n.w + '" height="' + n.h + '" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + sw + '"></rect>' +
          (n.matched && !sel ? '<rect x="' + (n.x + 1) + '" y="' + (n.y + 1) + '" width="5" height="' + (n.h - 2) + '" fill="' + sig + '"></rect>' : '') +
          '<rect x="' + (n.x + 9) + '" y="' + (n.y + 8) + '" width="' + badgeW + '" height="14" fill="' + (sel ? ink : (dark ? "#0e0f12" : "#ffffff")) + '" stroke="' + (sel ? ink : borderStroke) + '" stroke-width="1"></rect>' +
          '<text x="' + (n.x + 9 + badgeW / 2) + '" y="' + (n.y + 18) + '" text-anchor="middle" font-family="' + esc(mono) + '" font-size="8.5" font-weight="700" fill="' + (sel ? sig : fg) + '">' + esc(layerText) + '</text>' +
          '<text x="' + (n.x + n.w - 9) + '" y="' + (n.y + 18) + '" text-anchor="end" font-family="' + esc(mono) + '" font-size="9" fill="' + muted + '">' + esc(n.totalChildren + "F / " + fmtNum(sub.loc) + "L") + '</text>' +
          '<text x="' + (n.x + 9) + '" y="' + (n.y + 39) + '" font-family="' + esc(sans) + '" font-size="11.5" font-weight="700" fill="' + fg + '">' + esc(trunc(sub.title, 34)) + '</text>' +
          '<g class="svg-toggle" data-gtoggle="' + esc(n.key) + '">' +
          '<rect x="' + tx + '" y="' + ty + '" width="' + LAYOUT.toggleW + '" height="' + LAYOUT.toggleH + '" fill="' + (dark ? "#0e0f12" : "#ffffff") + '" stroke="' + borderStroke + '" stroke-width="1.3"></rect>' +
          '<text x="' + (tx + LAYOUT.toggleW / 2) + '" y="' + (ty + 12.5) + '" text-anchor="middle" font-family="' + esc(mono) + '" font-size="9.5" font-weight="700" fill="' + (dark ? "#f4f5f7" : ink) + '">' + esc(toggleLabel) + '</text>' +
          '</g></g>'
        );
      } else {
        const file = n.data;
        const bg = sel ? sig : (dark ? "#12151b" : "#ffffff");
        const fg = sel ? ink : (dark ? "#f4f5f7" : ink);
        const muted = sel ? ink : (dark ? "#a1a8b5" : "#555960");
        const stroke = sel ? ink : (n.matched && dark ? sig : borderStroke);
        const sw = sel || n.matched ? 1.8 : 1;
        const metric = file.binary ? fmtBytes(file.bytes) : fmtNum(file.loc) + "L";
        const layerText = file.layer.toUpperCase();
        const badgeW = Math.max(36, layerText.length * 5.8 + 8);
        nodeParts.push(
          '<g class="svg-node" data-gselect="' + esc(n.key) + '" role="button" tabindex="0"' + op + ' aria-label="' + esc(file.path) + '">' +
          '<title>' + esc(file.path + " - " + file.summary) + '</title>' +
          (sel ? '<rect x="' + (n.x + 2) + '" y="' + (n.y + 2) + '" width="' + n.w + '" height="' + n.h + '" fill="' + shadowCol + '"></rect>' : '') +
          '<rect class="node-hover-stroke" x="' + n.x + '" y="' + n.y + '" width="' + n.w + '" height="' + n.h + '" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + sw + '"></rect>' +
          (n.matched && !sel ? '<rect x="' + (n.x + 1) + '" y="' + (n.y + 1) + '" width="4" height="' + (n.h - 2) + '" fill="' + sig + '"></rect>' : '') +
          '<rect x="' + (n.x + 7) + '" y="' + (n.y + 10) + '" width="' + badgeW + '" height="16" fill="' + (sel ? ink : (dark ? "#1d212a" : "#f4f5f7")) + '" stroke="' + (sel ? ink : (dark ? "#3a3f4a" : "#c6cad1")) + '" stroke-width="1"></rect>' +
          '<text x="' + (n.x + 7 + badgeW / 2) + '" y="' + (n.y + 21) + '" text-anchor="middle" font-family="' + esc(mono) + '" font-size="8" font-weight="700" fill="' + (sel ? sig : muted) + '">' + esc(layerText) + '</text>' +
          '<text x="' + (n.x + badgeW + 13) + '" y="' + (n.y + 22) + '" font-family="' + esc(mono) + '" font-size="11" font-weight="700" fill="' + fg + '">' + esc(trunc(file.name, 26)) + '</text>' +
          '<text x="' + (n.x + n.w - 8) + '" y="' + (n.y + 22) + '" text-anchor="end" font-family="' + esc(mono) + '" font-size="9.5" fill="' + muted + '">' + esc(metric) + '</text>' +
          '</g>'
        );
      }
    }
    nodesLayer.innerHTML = nodeParts.join("");
    applyCamera();
  }

  function renderOutline() {
    const model = buildFilteredModel();
    updateMatchCount(model);
    lastFirstMatchKey = model.firstMatchKey;

    const rootSel = state.selectedKey === "root" ? " selected" : "";
    let out = '<div class="root-card' + rootSel + '" data-select="root" role="button" tabindex="0">';
    out += '<div><div class="root-title">' + esc(DATA.title) + '</div><div class="root-sub">' + esc(DATA.root_description) + '</div></div>';
    out += '<div class="pills"><span class="pill">' + fmtNum(DATA.stats.parent_docs) + ' docs</span><span class="pill">' + fmtNum(DATA.stats.child_files) + ' files</span></div>';
    out += '</div>';

    if (model.docs.length === 0) {
      out += '<div class="empty-state">No matching nodes.</div>';
      document.getElementById("treeRoot").innerHTML = out;
      return;
    }

    let docsHtml = "";
    for (const d of model.docs) {
      const doc = d.data;
      const docExpanded = model.filtering || state.expanded.has(d.key);
      const docSel = state.selectedKey === d.key ? " selected" : "";
      const docMatch = d.matched && !docSel ? " matched" : "";
      let subsHtml = "";

      if (docExpanded) {
        for (const s of d.subs) {
          const sub = s.data;
          const subExpanded = model.filtering || state.expanded.has(s.key);
          const subSel = state.selectedKey === s.key ? " selected" : "";
          const subMatch = s.matched && !subSel ? " matched" : "";

          subsHtml += '<li class="tree-item">';
          subsHtml += '<div class="node-row sub-row' + subSel + subMatch + '" data-select="' + esc(s.key) + '">';
          subsHtml += '<button type="button" class="toggle-btn" data-toggle="' + esc(s.key) + '" aria-expanded="' + (subExpanded ? "true" : "false") + '" aria-label="Toggle ' + esc(sub.title) + '">' + (subExpanded ? "-" : "+") + '</button>';
          subsHtml += '<span class="tag">' + esc(sub.layer_label) + '</span>';
          subsHtml += '<div class="node-main"><div class="node-line"><span class="node-title">' + esc(sub.title) + '</span></div>';
          subsHtml += '<div class="node-desc">' + esc(sub.summary) + '</div></div>';
          subsHtml += '<div class="pills"><span class="pill">' + fmtNum(s.files.length) + ' files</span><span class="pill">' + fmtNum(sub.loc) + ' LOC</span></div>';
          subsHtml += '</div>';

          if (subExpanded) {
            subsHtml += '<ul class="tree-list">';
            for (const f of s.files) {
              const file = f.data;
              const fileSel = state.selectedKey === f.key ? " selected" : "";
              const fileMatch = f.matched && !fileSel ? " matched" : "";
              const metric = file.binary ? fmtBytes(file.bytes) : fmtNum(file.loc) + " LOC";
              subsHtml += '<li class="tree-item">';
              subsHtml += '<div class="node-row file-row' + fileSel + fileMatch + '" data-select="' + esc(f.key) + '">';
              subsHtml += '<span class="spacer"></span>';
              subsHtml += '<span class="tag">' + esc(file.layer_label) + '</span>';
              subsHtml += '<div class="node-main"><div class="node-line"><span class="file-name mono">' + esc(file.name) + '</span>';
              if (file.dir) subsHtml += '<span class="file-dir mono">' + esc(file.dir + "/") + '</span>';
              subsHtml += '</div><div class="node-desc">' + esc(file.summary) + '</div></div>';
              subsHtml += '<div class="pills">';
              if (file.cross_refs.length > 0) {
                subsHtml += '<span class="pill pill-ref">' + file.cross_refs.length + ' ref</span>';
              }
              subsHtml += '<span class="pill">' + esc(metric) + '</span></div>';
              subsHtml += '</div></li>';
            }
            subsHtml += '</ul>';
          }
          subsHtml += '</li>';
        }
      }

      docsHtml += '<li class="tree-item">';
      docsHtml += '<div class="node-row doc-row' + docSel + docMatch + '" data-select="' + esc(d.key) + '">';
      docsHtml += '<button type="button" class="toggle-btn" data-toggle="' + esc(d.key) + '" aria-expanded="' + (docExpanded ? "true" : "false") + '" aria-label="Toggle ' + esc(doc.title) + '">' + (docExpanded ? "-" : "+") + '</button>';
      docsHtml += '<span class="tag tag-doc">Doc</span>';
      docsHtml += '<div class="node-main"><div class="node-line"><span class="node-title">' + esc(doc.title) + '</span>';
      docsHtml += '<span class="file-dir mono">' + esc(doc.path) + '</span></div>';
      docsHtml += '<div class="node-desc">' + esc(doc.summary) + '</div></div>';
      docsHtml += '<div class="pills">';
      if (!doc.exists) docsHtml += '<span class="pill pill-warn">Export</span>';
      docsHtml += '<span class="pill">' + fmtNum(d.fileCount) + ' files</span>';
      docsHtml += '<span class="pill">' + fmtNum(doc.loc) + ' LOC</span></div></div>';
      if (docExpanded) {
        docsHtml += '<ul class="tree-list">' + subsHtml + '</ul>';
      }
      docsHtml += '</li>';
    }

    out += '<ul class="tree-list">' + docsHtml + '</ul>';
    document.getElementById("treeRoot").innerHTML = out;
  }

  function renderActiveView() {
    if (state.view === "graph") {
      renderGraph();
    } else {
      renderOutline();
    }
  }

  function renderPathBar(pathText) {
    return '<div class="path-bar"><code title="' + esc(pathText) + '">' + esc(pathText) + '</code><button type="button" class="copy-btn" data-copy="' + esc(pathText) + '">Copy</button></div>';
  }

  function renderInspector() {
    const entry = index.get(state.selectedKey) || index.get("root");
    const box = document.getElementById("inspectorBody");
    const kindLbl = document.getElementById("inspKindLabel");
    let html = "";

    if (entry.kind === "root") {
      kindLbl.textContent = "ROOT";
      const s = DATA.stats;
      html += '<div class="insp-head"><span class="term-tag term-tag-sig">Root</span></div>';
      html += '<h2 class="insp-title">' + esc(DATA.title) + '</h2>';
      html += '<div class="insp-section"><h3>Overview</h3><p class="insp-text">' + esc(DATA.root_description) + '</p></div>';
      html += '<div class="insp-section"><h3>Totals</h3><div class="metrics-grid">';
      html += '<div class="metric-box"><div class="k">Parent Docs</div><div class="v">' + fmtNum(s.parent_docs) + '</div></div>';
      html += '<div class="metric-box"><div class="k">Subsystems</div><div class="v">' + fmtNum(s.subsystems) + '</div></div>';
      html += '<div class="metric-box"><div class="k">Child Files</div><div class="v">' + fmtNum(s.child_files) + '</div></div>';
      html += '<div class="metric-box"><div class="k">Total LOC</div><div class="v">' + fmtNum(s.total_loc) + '</div></div>';
      html += '</div></div>';
      html += '<div class="insp-section"><h3>Areas (Files / LOC)</h3><div class="areas-grid">';
      for (const area of s.areas) {
        html += '<div class="area-cell"><b>' + esc(area.name) + '</b><span>' + fmtNum(area.files) + ' / ' + fmtNum(area.loc) + '</span></div>';
      }
      html += '</div></div>';
      html += '<div class="insp-section"><h3>Parent Documents</h3><ul class="ref-list">';
      for (const doc of DATA.parent_docs) {
        html += '<li><button type="button" class="link-btn" data-jump="doc:' + esc(doc.id) + '">' + esc(doc.title) + '</button><span class="loc">' + fmtNum(doc.file_count) + ' files</span></li>';
      }
      html += '</ul></div>';
    } else if (entry.kind === "doc") {
      kindLbl.textContent = "PARENT DOC";
      const doc = entry.node;
      html += '<div class="insp-head"><span class="term-tag term-tag-sig">Parent Doc</span>';
      if (!doc.exists) html += '<span class="term-tag">Exported</span>';
      html += '</div>';
      html += '<h2 class="insp-title">' + esc(doc.title) + '</h2>';
      html += renderPathBar(doc.path);
      html += '<div class="insp-section"><h3>Breadcrumbs</h3><div class="crumbs"><button type="button" class="link-btn" data-jump="root">Root</button><span>/</span><span>' + esc(doc.title) + '</span></div></div>';
      html += '<div class="insp-section"><h3>Summary</h3><p class="insp-text">' + esc(doc.summary) + '</p></div>';
      if (doc.header) {
        html += '<div class="insp-section"><h3>Doc Lead</h3><p class="insp-header-quote">' + esc(doc.header) + '</p></div>';
      }
      html += '<div class="insp-section"><h3>Metrics</h3><div class="metrics-grid">';
      html += '<div class="metric-box"><div class="k">Doc LOC</div><div class="v">' + (doc.exists ? fmtNum(doc.doc_loc) : "N/A") + '</div></div>';
      html += '<div class="metric-box"><div class="k">Child Files</div><div class="v">' + fmtNum(doc.file_count) + '</div></div>';
      html += '<div class="metric-box"><div class="k">Subsystems</div><div class="v">' + fmtNum(doc.subsystems.length) + '</div></div>';
      html += '<div class="metric-box"><div class="k">Child LOC</div><div class="v">' + fmtNum(doc.loc) + '</div></div>';
      html += '</div></div>';
      html += '<div class="insp-section"><h3>Subsystems</h3><ul class="ref-list">';
      for (const sub of doc.subsystems) {
        html += '<li><button type="button" class="link-btn" data-jump="sub:' + esc(sub.id) + '">' + esc(sub.title) + '</button><span class="loc">' + fmtNum(sub.file_count) + ' files</span></li>';
      }
      html += '</ul></div>';
      if (doc.cross_refs.length > 0) {
        html += '<div class="insp-section"><h3>Related Docs</h3><ul class="ref-list">';
        for (const refId of doc.cross_refs) {
          const refDoc = docById.get(refId);
          if (!refDoc) continue;
          html += '<li><button type="button" class="link-btn" data-jump="doc:' + esc(refDoc.id) + '">' + esc(refDoc.title) + '</button><span class="loc">' + esc(refDoc.path) + '</span></li>';
        }
        html += '</ul></div>';
      }
    } else if (entry.kind === "sub") {
      kindLbl.textContent = "SUBSYSTEM";
      const sub = entry.node;
      const doc = entry.doc;
      html += '<div class="insp-head"><span class="term-tag term-tag-sig">' + esc(sub.layer_label) + '</span><span class="term-tag">Subsystem</span></div>';
      html += '<h2 class="insp-title">' + esc(sub.title) + '</h2>';
      html += '<div class="insp-section"><h3>Breadcrumbs</h3><div class="crumbs"><button type="button" class="link-btn" data-jump="root">Root</button><span>/</span><button type="button" class="link-btn" data-jump="doc:' + esc(doc.id) + '">' + esc(doc.title) + '</button><span>/</span><span>' + esc(sub.title) + '</span></div></div>';
      html += '<div class="insp-section"><h3>Role</h3><p class="insp-text">' + esc(sub.summary) + '</p></div>';
      html += '<div class="insp-section"><h3>Metrics</h3><div class="metrics-grid">';
      html += '<div class="metric-box"><div class="k">Files</div><div class="v">' + fmtNum(sub.file_count) + '</div></div>';
      html += '<div class="metric-box"><div class="k">LOC</div><div class="v">' + fmtNum(sub.loc) + '</div></div>';
      html += '</div></div>';
      html += '<div class="insp-section"><h3>Child Files</h3><ul class="ref-list">';
      for (const file of sub.files) {
        const m = file.binary ? fmtBytes(file.bytes) : fmtNum(file.loc) + " LOC";
        html += '<li><button type="button" class="link-btn mono" data-jump="file:' + esc(file.path) + '">' + esc(file.name) + '</button><span class="loc">' + esc(m) + '</span></li>';
      }
      html += '</ul></div>';
    } else if (entry.kind === "file") {
      kindLbl.textContent = "CHILD FILE";
      const file = entry.node;
      const sub = entry.sub;
      const doc = entry.doc;
      html += '<div class="insp-head"><span class="term-tag term-tag-sig">' + esc(file.layer_label) + '</span><span class="term-tag">Child File</span></div>';
      html += '<h2 class="insp-title mono">' + esc(file.name) + '</h2>';
      html += renderPathBar(file.path);
      html += '<div class="insp-section"><h3>Breadcrumbs</h3><div class="crumbs"><button type="button" class="link-btn" data-jump="root">Root</button><span>/</span><button type="button" class="link-btn" data-jump="doc:' + esc(doc.id) + '">' + esc(doc.title) + '</button><span>/</span><button type="button" class="link-btn" data-jump="sub:' + esc(sub.id) + '">' + esc(sub.title) + '</button></div></div>';
      html += '<div class="insp-section"><h3>Role</h3><p class="insp-text">' + esc(file.summary) + '</p></div>';
      if (file.header) {
        html += '<div class="insp-section"><h3>File Header</h3><p class="insp-header-quote">' + esc(file.header) + '</p></div>';
      }
      html += '<div class="insp-section"><h3>Metrics</h3><div class="metrics-grid">';
      html += '<div class="metric-box"><div class="k">' + (file.binary ? "Type" : "Lines (LOC)") + '</div><div class="v">' + (file.binary ? "Binary" : fmtNum(file.loc)) + '</div></div>';
      html += '<div class="metric-box"><div class="k">Size</div><div class="v">' + esc(fmtBytes(file.bytes)) + '</div></div>';
      html += '</div></div>';
      if (file.cross_refs.length > 0) {
        html += '<div class="insp-section"><h3>Cross-Refs</h3><ul class="ref-list">';
        for (const refId of file.cross_refs) {
          const refDoc = docById.get(refId);
          if (!refDoc) continue;
          html += '<li><button type="button" class="link-btn" data-jump="doc:' + esc(refDoc.id) + '">' + esc(refDoc.title) + '</button><span class="loc">' + esc(refDoc.path) + '</span></li>';
        }
        html += '</ul></div>';
      }
      const siblings = sub.files.filter(function (f) { return f.path !== file.path; });
      if (siblings.length > 0) {
        html += '<div class="insp-section"><h3>Siblings (' + fmtNum(siblings.length) + ')</h3><ul class="ref-list">';
        for (const sib of siblings) {
          const m = sib.binary ? fmtBytes(sib.bytes) : fmtNum(sib.loc) + " LOC";
          html += '<li><button type="button" class="link-btn mono" data-jump="file:' + esc(sib.path) + '">' + esc(sib.name) + '</button><span class="loc">' + esc(m) + '</span></li>';
        }
        html += '</ul></div>';
      }
    }

    box.innerHTML = html;
  }

  function jumpTo(key) {
    const entry = index.get(key);
    if (!entry) return;
    state.selectedKey = key;
    if (entry.doc) state.expanded.add("doc:" + entry.doc.id);
    if (entry.sub) state.expanded.add("sub:" + entry.sub.id);
    if (entry.kind === "doc") state.expanded.add("doc:" + entry.node.id);
    if (entry.kind === "sub") state.expanded.add("sub:" + entry.node.id);
    renderActiveView();
    renderInspector();
    if (state.view === "graph") {
      centerNode(key, true);
    } else {
      const target = document.querySelector('#outlineView [data-select="' + CSS.escape(key) + '"]');
      if (target) target.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
    }
  }

  function toggleExpand(key) {
    if (state.expanded.has(key)) {
      state.expanded.delete(key);
    } else {
      state.expanded.add(key);
    }
    renderActiveView();
  }

  // Pan & zoom pointer interactions on SVG canvas
  (function bindPanZoom() {
    const svg = document.getElementById("treeSvg");
    let dragging = false;
    let moved = false;
    let startX = 0;
    let startY = 0;
    let originX = 0;
    let originY = 0;

    svg.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      if (e.target.closest("[data-gtoggle]")) return;
      if (panAnimRaf) {
        cancelAnimationFrame(panAnimRaf);
        panAnimRaf = 0;
      }
      dragging = true;
      moved = false;
      startX = e.clientX;
      startY = e.clientY;
      originX = state.cam.x;
      originY = state.cam.y;
    });

    window.addEventListener("pointermove", function (e) {
      if (!dragging) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (!moved && Math.abs(dx) + Math.abs(dy) < 4) return;
      moved = true;
      svg.classList.add("dragging");
      state.cam.x = originX + dx;
      state.cam.y = originY + dy;
      applyCamera();
    });

    window.addEventListener("pointerup", function () {
      if (!dragging) return;
      dragging = false;
      svg.classList.remove("dragging");
    });

    svg.addEventListener("click", function (e) {
      if (moved) {
        moved = false;
        return;
      }
      const toggle = e.target.closest("[data-gtoggle]");
      if (toggle) {
        e.stopPropagation();
        toggleExpand(toggle.getAttribute("data-gtoggle"));
        return;
      }
      const node = e.target.closest("[data-gselect]");
      if (node) {
        state.selectedKey = node.getAttribute("data-gselect");
        renderGraph();
        renderInspector();
      }
    });

    svg.addEventListener("dblclick", function (e) {
      if (e.target.closest("[data-gtoggle]")) return;
      const node = e.target.closest("[data-gselect]");
      if (!node) return;
      const key = node.getAttribute("data-gselect");
      if (key.indexOf("doc:") === 0 || key.indexOf("sub:") === 0) {
        toggleExpand(key);
      }
    });

    svg.addEventListener("wheel", function (e) {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      zoomAt(factor, e.clientX, e.clientY);
    }, { passive: false });
  })();

  document.getElementById("viewGraphBtn").addEventListener("click", function () { setView("graph"); });
  document.getElementById("viewOutlineBtn").addEventListener("click", function () { setView("outline"); });
  document.getElementById("zoomInBtn").addEventListener("click", function () { zoomAt(1.2); });
  document.getElementById("zoomOutBtn").addEventListener("click", function () { zoomAt(1 / 1.2); });
  document.getElementById("fitBtn").addEventListener("click", function () { fitToViewport(true); });

  document.getElementById("searchInput").addEventListener("input", function (e) {
    state.query = e.target.value;
    renderActiveView();
  });

  document.getElementById("searchInput").addEventListener("keydown", function (e) {
    if (e.key === "Enter" && lastFirstMatchKey) {
      e.preventDefault();
      jumpTo(lastFirstMatchKey);
    }
  });

  document.getElementById("layerChips").addEventListener("click", function (e) {
    const btn = e.target.closest("[data-layer]");
    if (!btn) return;
    state.layer = btn.getAttribute("data-layer");
    renderChips();
    renderActiveView();
    if (state.view === "graph") fitToViewport(true);
  });

  document.getElementById("expandAllBtn").addEventListener("click", function () {
    for (const doc of DATA.parent_docs) {
      state.expanded.add("doc:" + doc.id);
      for (const sub of doc.subsystems) {
        state.expanded.add("sub:" + sub.id);
      }
    }
    renderActiveView();
    if (state.view === "graph") fitToViewport(true);
  });

  document.getElementById("collapseSubsBtn").addEventListener("click", function () {
    state.expanded.clear();
    for (const doc of DATA.parent_docs) {
      state.expanded.add("doc:" + doc.id);
    }
    renderActiveView();
    if (state.view === "graph") fitToViewport(true);
  });

  document.getElementById("collapseDocsBtn").addEventListener("click", function () {
    state.expanded.clear();
    renderActiveView();
    if (state.view === "graph") fitToViewport(true);
  });

  document.getElementById("themeBtn").addEventListener("click", function () {
    applyTheme(isDark() ? "light" : "dark", true);
  });

  document.getElementById("treeRoot").addEventListener("click", function (e) {
    const toggle = e.target.closest("[data-toggle]");
    if (toggle) {
      e.stopPropagation();
      toggleExpand(toggle.getAttribute("data-toggle"));
      return;
    }
    const row = e.target.closest("[data-select]");
    if (!row) return;
    state.selectedKey = row.getAttribute("data-select");
    renderOutline();
    renderInspector();
  });

  document.getElementById("inspectorBody").addEventListener("click", function (e) {
    const jump = e.target.closest("[data-jump]");
    if (jump) {
      jumpTo(jump.getAttribute("data-jump"));
      return;
    }
    const copy = e.target.closest("[data-copy]");
    if (copy) {
      const value = copy.getAttribute("data-copy");
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(function () {
          copy.textContent = "Copied";
          setTimeout(function () { copy.textContent = "Copy"; }, 1100);
        }).catch(function () {});
      }
    }
  });

  document.addEventListener("keydown", function (e) {
    const input = document.getElementById("searchInput");
    const typing = document.activeElement === input;
    if (e.key === "/" && !typing) {
      e.preventDefault();
      input.focus();
    } else if (e.key === "Escape" && typing) {
      input.value = "";
      state.query = "";
      input.blur();
      renderActiveView();
      if (state.view === "graph") fitToViewport(true);
    } else if (!typing && state.view === "graph") {
      if (e.key === "f" || e.key === "F") {
        fitToViewport(true);
      } else if (e.key === "+" || e.key === "=") {
        zoomAt(1.2);
      } else if (e.key === "-") {
        zoomAt(1 / 1.2);
      }
    }
  });

  window.addEventListener("resize", function () {
    if (state.view === "graph" && !state.hasFitted) {
      fitToViewport(false);
    }
  });

  initTheme();
  renderHeader();
  renderChips();
  renderInspector();
  renderGraph();
  requestAnimationFrame(function () {
    fitToViewport(false);
  });
})();
</script>
</body>
</html>
"""


def render_html(data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    # Escape sequences that could close the script tag.
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    title = html.escape(f"{data['title']} - Codebase Map")
    return HTML_TEMPLATE.replace("__PAGE_TITLE__", title).replace("__DOCMAP_JSON__", payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build HTML tree map (Parent Docs -> Child Source Files).")
    parser.add_argument(
        "--repo",
        type=Path,
        default=repo_root_default(),
        help="Repository root directory (defaults to parent of tools/docmap).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to manifest JSON (defaults to <repo>/{DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output HTML path (defaults to <repo>/{DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify manifest schema, file existence, and scan_roots coverage.",
    )
    parser.add_argument(
        "--check-fresh",
        action="store_true",
        help="Fail if existing output HTML differs from fresh output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo.resolve()
    manifest_path = (args.manifest or (repo_root / DEFAULT_MANIFEST)).resolve()
    output_explicit = args.output is not None
    output_path = (args.output or (repo_root / DEFAULT_OUTPUT)).resolve()

    manifest = load_manifest(manifest_path)

    if args.check or args.check_fresh:
        errors, stats = validate_manifest(repo_root, manifest)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(
            f"OK: {stats['parent_docs']} parent docs, "
            f"{stats['subsystems']} subsystems, "
            f"{stats['child_files']} child files mapped."
        )

    data = build_tree_data(repo_root, manifest)
    rendered = render_html(data)

    if args.check_fresh:
        if not output_path.is_file():
            print(f"ERROR: Output file does not exist: {output_path}", file=sys.stderr)
            return 1
        existing = output_path.read_text(encoding="utf-8")
        if existing != rendered:
            print(f"ERROR: Output file is stale: {output_path}", file=sys.stderr)
            return 1
        print(f"FRESH: {output_path}")
        return 0

    if args.check and not output_explicit:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8", newline="\n")
    print(
        f"Wrote {output_path} "
        f"({data['stats']['parent_docs']} docs, "
        f"{data['stats']['child_files']} files, "
        f"{data['stats']['total_loc']} LOC)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
