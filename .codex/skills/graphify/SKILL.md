---
name: graphify
description: Query Graphify for cross-file relationships on request.
---

Use the existing graph. Run `scripts/graphify.ps1` on Windows or `scripts/graphify.sh` with `query "question"`, `path "from" "to"` or `explain "symbol"`. Check the installed CLI help for other operations.

Verify important edges in source and distinguish inferred links. If stale, refresh relevant inputs only with `update --no-cluster`. Keep private files out and generated data in ignored `graphify-out/`. Fall back to source navigation when unavailable.
