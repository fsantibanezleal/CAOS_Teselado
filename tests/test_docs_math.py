"""The formulas of the public pages stay in the two forms GitHub hands to its renderer unchanged.

GitHub applies Markdown to the text inside dollar delimiters before it renders a formula: a thin space arrives as a
comma, the braces of a set disappear, a pair of stars becomes emphasis. A fenced block with the info string ``math`` and
the inline form of a dollar sign, a backtick, the formula, a backtick and a dollar sign arrive as written.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
FENCE = re.compile(r"^\s*(?:>\s*)*(`{3,})\s*(\w*)")
SPAN = re.compile(r"\$`([^`\n]+)`\$|(`+)(?!`).+?(?<!`)\2(?!`)")


def findings(text: str) -> list[str]:
    found: list[str] = []
    fence = ""
    for number, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
        mark = FENCE.match(line)
        if mark:
            fence = "" if fence else (mark.group(2) or "code")
            continue
        if fence == "math":
            if re.search(r"[<>]", line):
                found.append(f"{number}: a bare < or > in a formula")
            if line.rstrip().endswith("\\\\"):
                found.append(f"{number}: a row break ends the line")
        elif not fence:
            for span in SPAN.finditer(line):
                formula = span.group(1) or ""
                if re.search(r"[<>]", formula) or (line.lstrip().startswith("|") and "|" in formula):
                    found.append(f"{number}: a bare <, > or table bar in a formula")
            if "$" in SPAN.sub("", line):
                found.append(f"{number}: a dollar sign outside code")
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_formula_reaches_the_renderer_as_written(page: Path) -> None:
    assert findings(page.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "planted",
    [
        "$$\na\n$$",
        "the bound $\\varepsilon$",
        "so $`a < b`$",
        "| $`|P|`$ |",
        "```math\na &= b \\\\\n```",
        "```math\na > b\n```",
    ],
)
def test_a_form_that_github_changes_is_found(planted: str) -> None:
    assert findings(planted)


def test_code_and_the_accepted_forms_pass() -> None:
    assert findings("`$HOME` and $`a \\lt b`$\n\n```math\na \\,\n\\\\ b\n```\n\n```sh\necho $PATH\n```") == []
