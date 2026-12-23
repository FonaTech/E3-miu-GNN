"""Guard the Markdown math syntax used by the GitHub documentation."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
INLINE = re.compile(r"\$`([^`\n]+)`\$|`+[^`\n]*`+|(?<!\\)\$([^$\n]+)\$")
RULES = (
    (re.compile(r"\\operatorname(?![a-zA-Z])"), r"Use \mathrm{...} with explicit spacing."),
    (re.compile(r"[<>]"), r"Use \lt or \gt for inequalities."),
    (re.compile(r"^\s*\\hline(?![a-zA-Z])"), r"Keep \hline on the row with the preceding \\."),
    (re.compile(r"(?<!\\)\\\s*$"), "Remove the trailing backslash or complete the row break."),
)


def math_issues(text):
    """Check fenced math and inline formulas without scanning code examples."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        if fence:
            closing, is_math, _ = fence
            if closing.fullmatch(line):
                fence = None
                continue
            if not is_math:
                continue
            formulas = [line]
        elif match := FENCE.match(line):
            marker = match[1]
            closing = re.compile(r" {0,3}" + marker + marker[0] + r"*\s*")
            fence = (closing, match[2].strip() == "math", number)
            continue
        elif line.strip() == "$$":
            fence = (re.compile(r"\s*\$\$\s*"), True, number)
            continue
        else:
            formulas = [m[1] or m[2] for m in INLINE.finditer(line) if m[1] or m[2]]
        for formula in formulas:
            for pattern, message in RULES:
                if pattern.search(formula):
                    yield number, message
    if fence and fence[1]:
        yield fence[2], "Unclosed math block."


def test_github_math_syntax():
    failures = []
    paths = list(ROOT.glob("*.md"))
    for directory in ("docs", "kernel", "examples", "models", "datasets", "coupling"):
        paths.extend((ROOT / directory).rglob("*.md"))
    for path in sorted(paths):
        for number, message in math_issues(path.read_text(encoding="utf-8")):
            failures.append(f"{path.relative_to(ROOT)}:{number} {message}")
    assert paths and not failures, "\n".join(failures)
