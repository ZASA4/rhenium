---
name: security-review
description: Local security audit covering CWE-22 path traversal, SSRF, shell=False, auth tokens, and secret leaks.
triggers: security, vulnerability, cwe, ssrf, xss, أمني, ثغرة, فحص أمني
---
# RHENIUM Security Review Protocol
- Audit path handling for CWE-22 traversal (`os.path.realpath` + `commonpath` containment).
- Confirm all subprocess calls use strict `shell=False` argv lists with sanitized inputs.
- Check external URL fetchers for SSRF guards (public HTTP/HTTPS schemes and non-private resolved IPs).
- Verify secrets and auth tokens are never logged, embedded into untrusted iframes, or leaked in error messages.
