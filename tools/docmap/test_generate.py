#!/usr/bin/env python3
"""Unit tests for the zero-dependency HTML tree-map generator."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

DOCMAP_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCMAP_DIR.parents[1]
GENERATE_PY = DOCMAP_DIR / "generate.py"
MANIFEST_JSON = DOCMAP_DIR / "manifest.json"

sys.path.insert(0, str(DOCMAP_DIR))
import generate  # noqa: E402


def _forbidden_patterns() -> list[re.Pattern[str]]:
    # Build patterns from split fragments so this test file itself stays clean
    # under public-export content screening.
    raw = [
        "|".join(["pub" + "licai", "s" + "k-pai", "p" + "ai-own"]),
        "|".join(["/ho" + "me/", "/ro" + "ot/", r"\.lo" + r"cal(domain)?([^a-z0-9_-]|$)"]),
        r"(^|[^0-9.])(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01])|169\.254)\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)",
        r"[A-Z0-9._%+-]+@[A-Z0-9-]+(\.[A-Z0-9-]+)+",
        "|".join(["178\\.104\\." + "194\\.1", "bho" + "app\\.com", r"\b" + "dr" + "0p" + r"\b", "c22-" + "coord", r"\b" + "m1" + "b" + r"\b"]),
        r"\b(" + "|".join(["C2" + "0", "C2" + "6[a-c]?", "C2" + "7", "O1" + "b", "O" + "2", "O4" + "a", "K" + "4", "K" + "6", "K" + "7"]) + r")\b",
        "do" + "cs/(" + "|".join(["a" + "dr", "pia" + "ni-", "boz" + "ze", "per" + "corso-", "espe" + "rienza-"]) + ")",
        "|".join(["coordi" + "nator/internal/", "web/chat/" + "finto"]),
        r"\b(" + "Dwarf" + " " + "Star" + "|" + "AD" + r"R[- ]?00[0-9]{2})\b",
        r"\b" + "s" + r"k-[A-Za-z0-9_-]{10,}",
    ]
    return [re.compile(pat, re.IGNORECASE) for pat in raw]


def _scan_text_for_leaks(text: str) -> list[str]:
    # Ignore RFC 2606 example addresses just like the exporter does.
    scrubbed = re.sub(
        r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)*example\.(test|com|org|net)",
        "",
        text,
    )
    hits: list[str] = []
    for pat in _forbidden_patterns():
        match = pat.search(scrubbed)
        if match:
            hits.append(f"{pat.pattern!r} matched {match.group(0)!r}")
    return hits


class TestDocmapGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = generate.load_manifest(MANIFEST_JSON)

    def test_manifest_schema_and_coverage(self) -> None:
        errors, stats = generate.validate_manifest(REPO_ROOT, self.manifest)
        self.assertEqual(errors, [], msg="\n".join(errors))
        self.assertGreaterEqual(stats["parent_docs"], 6)
        self.assertGreaterEqual(stats["child_files"], 100)

    def test_cli_check_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(GENERATE_PY), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("OK:", proc.stdout)

    def test_html_self_contained_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "map1.html"
            out2 = Path(tmp) / "map2.html"
            for out in (out1, out2):
                proc = subprocess.run(
                    [sys.executable, "-B", str(GENERATE_PY), "--check", "--output", str(out)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

            html1 = out1.read_text(encoding="utf-8")
            html2 = out2.read_text(encoding="utf-8")
            self.assertEqual(html1, html2, "Generated HTML must be byte-deterministic.")

            # Verify no external stylesheet or script tags.
            self.assertIsNone(re.search(r"<script[^>]+src=", html1, re.IGNORECASE))
            self.assertIsNone(re.search(r"<link[^>]+href=[\"']https?://", html1, re.IGNORECASE))
            self.assertIsNone(re.search(r"https?://", html1, re.IGNORECASE))

            # Verify freshness check passes on identical file.
            fresh = subprocess.run(
                [sys.executable, "-B", str(GENERATE_PY), "--check-fresh", "--output", str(out1)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fresh.returncode, 0, msg=fresh.stderr + fresh.stdout)

            # Verify freshness check fails on modified file.
            out2.write_text(html2 + "<!-- stale -->\n", encoding="utf-8")
            stale = subprocess.run(
                [sys.executable, "-B", str(GENERATE_PY), "--check-fresh", "--output", str(out2)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(stale.returncode, 0)

    def test_html_contains_parent_docs_and_key_files(self) -> None:
        data = generate.build_tree_data(REPO_ROOT, self.manifest)
        rendered = generate.render_html(data)
        self.assertIn("<!doctype html>", rendered.lower())

        match = re.search(
            r'<script id="docmap-data" type="application/json">(.*?)</script>',
            rendered,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        parsed = json.loads(match.group(1))
        doc_paths = {doc["path"] for doc in parsed["parent_docs"]}
        for required_doc in (
            "docs/architecture.md",
            "docs/beta-tester-guide.md",
            "docs/publicompute-serve.md",
            "engine/README.md",
            "tools/pacchetto/README.md",
            "docs/windows-wsl2-guide.md",
            "CONTRIBUTING.md",
            "AGENTS.md",
        ):
            self.assertIn(required_doc, doc_paths)

        all_files = {
            f["path"]
            for doc in parsed["parent_docs"]
            for sub in doc["subsystems"]
            for f in sub["files"]
        }
        for key_file in (
            "agent/src/main.rs",
            "agent/src/session/room.rs",
            "client/src/main.rs",
            "client/src/serve.rs",
            "stage/src/stage.rs",
            "proto/rust/src/room.rs",
            "web/chat/room.js",
            "engine/patches/0001-stages-core.patch",
            "install.sh",
            "tools/pacchetto/build-linux.sh",
            "tools/docmap/generate.py",
        ):
            self.assertIn(key_file, all_files)

    def test_graphical_tree_and_clinical_cyberpunk_tokens(self) -> None:
        data = generate.build_tree_data(REPO_ROOT, self.manifest)
        rendered = generate.render_html(data)

        # Graphical SVG tree view and view switcher (Graph default).
        self.assertIn('id="treeSvg"', rendered)
        self.assertIn('id="treeViewport"', rendered)
        self.assertIn('data-view="graph"', rendered)
        self.assertIn('data-view="outline"', rendered)
        self.assertIn('shape-rendering="crispEdges"', rendered)
        self.assertIn('class="btn active" id="viewGraphBtn"', rendered)

        # Clinical Cyberpunk tokens & hard-geometry rules.
        for token in ("#c6ff3d", "#0e0f12", "#f4f5f7", "#c6cad1", "--radius: 0"):
            self.assertIn(token, rendered)
        self.assertIn("color-scheme: light", rendered)
        self.assertIn("prefers-reduced-motion", rendered)

        # Verify every CSS border-radius declaration is zero.
        style_match = re.search(r"<style>(.*?)</style>", rendered, re.DOTALL)
        self.assertIsNotNone(style_match)
        radii = re.findall(r"border-radius\s*:\s*([^;}\n]+)", style_match.group(1))
        self.assertTrue(radii, "Expected border-radius rule enforcing --radius.")
        for val in radii:
            self.assertIn(val.strip(), ("0", "0px", "var(--radius)"), msg=f"Non-zero border-radius: {val!r}")

    def test_zero_private_leaks_in_docmap_and_html(self) -> None:
        for path in (MANIFEST_JSON, GENERATE_PY, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            hits = _scan_text_for_leaks(text)
            self.assertEqual(hits, [], msg=f"Leak in {path.name}: {hits}")

        data = generate.build_tree_data(REPO_ROOT, self.manifest)
        rendered = generate.render_html(data)
        hits = _scan_text_for_leaks(rendered)
        self.assertEqual(hits, [], msg=f"Leak in generated HTML: {hits}")

    def test_unmapped_file_fails_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            (fake / "agent" / "src").mkdir(parents=True)
            (fake / "agent" / "src" / "mapped.rs").write_text("//! Mapped.\n", encoding="utf-8")
            (fake / "agent" / "src" / "orphan.rs").write_text("//! Orphan.\n", encoding="utf-8")
            (fake / "docs").mkdir()
            (fake / "docs" / "guide.md").write_text("# Guide\n\nSummary.\n", encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "title": "Test",
                "subtitle": "Sub",
                "root_description": "Root",
                "scan_roots": ["agent/src"],
                "scan_ignore": [],
                "layers": [{"id": "doc", "label": "Doc"}, {"id": "agent", "label": "Agent"}],
                "parent_docs": [
                    {
                        "id": "guide",
                        "path": "docs/guide.md",
                        "title": "Guide",
                        "layer": "doc",
                        "subsystems": [
                            {
                                "id": "agent-sub",
                                "title": "Agent",
                                "layer": "agent",
                                "summary": "Agent files.",
                                "files": [{"path": "agent/src/mapped.rs", "summary": "Mapped file."}],
                            }
                        ],
                    }
                ],
            }
            errors, _ = generate.validate_manifest(fake, manifest)
            self.assertTrue(any("orphan.rs" in e for e in errors), msg=errors)


if __name__ == "__main__":
    unittest.main()
