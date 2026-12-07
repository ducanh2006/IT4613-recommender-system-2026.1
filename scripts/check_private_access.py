"""AST check against reaching into another recommender's private state.

The legacy demo hybrid (``models/hybrid.py``) is out of scope; the files passed
on the command line are the ones the gate cares about. We flag:

* ``obj._attr`` when ``obj`` is one of the known module handles
  (``cf``, ``seq``, ``cb``, ``kb``, ``lightgcn``, ``sasrec``, ``content``,
  ``kb_model``) or when the attribute chain passes through one of them.
* ``obj.trained_users`` / ``user_profiles`` / ... on those handles.
* ``getattr(obj, "_attr")`` on those handles.
* ``from evaluation... import ...`` inside ``models/`` (backend must not depend
  on the offline evaluation package).

Dynamic ``getattr`` through an alias is not detected; code review covers it.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

MODULE_HANDLES = frozenset(
    {"cf", "seq", "cb", "kb", "lightgcn", "sasrec", "content", "kb_model"}
)
INTERNAL_ATTRS = frozenset(
    {
        "trained_users",
        "user_profiles",
        "feature_matrix",
        "item_index",
        "user_index",
        "user_sequences",
        "popularity_scores",
    }
)


def _dotted_parts(node: ast.AST) -> list[str]:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    elif isinstance(current, ast.Call) and isinstance(current.func, ast.Name):
        parts.append(current.func.id)
    else:
        return []
    return list(reversed(parts))


def _violations_for_tree(tree: ast.AST, path: Path) -> list[str]:
    violations: list[str] = []
    is_model_file = "/recommender/models/" in path.as_posix()

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if is_model_file and (
                node.module == "evaluation" or node.module.startswith("evaluation.")
            ):
                violations.append(
                    f"{path}:{node.lineno}: models must not import {node.module}"
                )
        if isinstance(node, ast.Attribute):
            parts = _dotted_parts(node)
            if len(parts) >= 2:
                handles = [part for part in parts[:-1] if part in MODULE_HANDLES]
                final = parts[-1]
                if handles and (
                    (final.startswith("_") and not (final.startswith("__") and final.endswith("__")))
                    or final in INTERNAL_ATTRS
                ):
                    violations.append(
                        f"{path}:{node.lineno}: private access {'.'.join(parts)}"
                    )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "getattr" and len(node.args) >= 2:
                target = _dotted_parts(node.args[0])
                attribute = node.args[1]
                if (
                    any(part in MODULE_HANDLES for part in target)
                    and isinstance(attribute, ast.Constant)
                    and isinstance(attribute.value, str)
                    and (
                        attribute.value in INTERNAL_ATTRS
                        or (
                            attribute.value.startswith("_")
                            and not (
                                attribute.value.startswith("__")
                                and attribute.value.endswith("__")
                            )
                        )
                    )
                ):
                    violations.append(
                        f"{path}:{node.lineno}: private getattr "
                        f"{'.'.join(target)}, {attribute.value!r}"
                    )
    return violations


def check_paths(paths: list[Path]) -> list[str]:
    violations: list[str] = []
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        tree = ast.parse(source, filename=str(path))
        violations.extend(_violations_for_tree(tree, path))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reject private cross-module access")
    parser.add_argument("--paths", nargs="+", type=Path, required=True)
    args = parser.parse_args(argv)
    violations = check_paths(args.paths)
    for violation in violations:
        print(violation)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
