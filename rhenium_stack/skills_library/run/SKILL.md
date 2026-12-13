---
name: run
description: Launch and smoke-verify local apps, servers, and scripts using observed command output.
triggers: run, launch, smoke test, start server, verify app, تشغيل, اختبار التشغيل
---
# RHENIUM Run & Verify Protocol
- Execute commands via `run_cmd` with strict `shell=False` argument lists.
- For background services, track stdout/stderr via `monitor_task` watching both readiness signals and failure signatures (`Traceback|Error|FAILED|Killed`).
- Report exact exit codes, URLs, and observed output verbatim.
