---
name: simplify
description: Behavior-preserving refactoring for clarity, zero duplication, and shallow nesting.
triggers: simplify, refactor, clean up, تبسيط, إعادة هيكلة
---
# RHENIUM Simplify Protocol
- Read the target module completely and verify current tests pass before editing.
- Eliminate duplicate logic, flatten deep nesting with early returns, and keep helper functions single-purpose.
- Preserve every public API signature, edge-case guard, and existing behavior.
- Re-run tests via `run_cmd` after edits to confirm zero regressions.
