---
name: code-review
description: Severity-ranked engineering review for bugs, regressions, edge cases, and test gaps.
triggers: review, code review, audit diff, مراجعة كود
---
# RHENIUM Code Review Protocol
- Inspect changed files directly with `read_file` and `search_files` before commenting.
- Rank findings by severity (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) with exact `file:line` references.
- Focus on correctness, edge cases, concurrency, resource leaks, and missing tests — skip style nitpicks.
- Verify any proposed fix against real runtime tests (`run_cmd`).
