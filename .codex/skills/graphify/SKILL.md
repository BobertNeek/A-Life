---
name: graphify
description: Build, refresh, merge or explore a Graphify knowledge graph. Use for /graphify, dependency paths, cross-file architecture questions, or finding communities and relationships across code and documents.
---

# Build and query knowledge graphs

For an existing graph, start with the relevant question. On Windows use the repository wrapper from the root. The shell equivalent is `scripts/graphify.sh`.

```powershell
scripts/graphify.ps1 query "How does a save reach the archive?"
scripts/graphify.ps1 path "GpuLiveBrainRuntime" "LineageLibrary"
scripts/graphify.ps1 explain "FoundationWeightAsset"
```

Check freshness, edge direction and source locations. Separate explicit links from inferences and ambiguous associations. A missing edge can mean missing coverage. Confirm consequential paths in the source. If the graph is unavailable, use the source directly for navigation and report the gap.

## Build or refresh

1. Confirm the intended corpus and exclusions. Inventory code, documents and media. Keep credentials, private inputs outside scope, generated outputs and unrelated checkouts out. Check the installed version and command help. The wrappers supply `.` for update and extract. For a subset run the CLI with its explicit root.
2. For structural code links run `graphify update <root> --no-cluster`. This reads syntax, so rationale, shared assumptions and conceptual links still need semantic extraction. Preserve existing semantic work before replacing a mixed graph.
3. For a full build, load the installed Graphify workflow below. Extract code structure and semantic fragments from the selected sources. Reuse unchanged fragments. For documents capture concepts, citations and reasons for decisions. For media inspect the content or timestamped transcript. Preserve source paths and locations, stable node IDs, confidence and caller-to-callee direction. Merge by identity, keeping distinct relations and flagging unresolved endpoints. On updates remove stale contributions from changed or deleted sources.
4. Cluster the merged graph, inspect hubs and unexpected connections, and give communities descriptive names from their members. Verify graph counts, representative paths and citations against source. Check the saved manifest, `graphify-out/graph.json`, `GRAPH_REPORT.md` and requested exports. Report omissions, raw cohesion scores and measured usage when available. Warn about rendering more than 5,000 nodes before generating a large visualization.

### Full workflow and command references

Graphify 0.8.36 ships the original build procedure with its Python package. Locate it using the interpreter belonging to the installed Graphify tool. For a Windows uv installation run

```powershell
$python = Join-Path (uv tool dir) 'graphifyy/Scripts/python.exe'
& $python -c "import graphify, pathlib; print(pathlib.Path(graphify.__file__).parent)"
```

Read `skill-codex.md` there for the build steps and `skills/codex/references/` for the requested operation. Use `extraction-spec.md` for semantic fragments, `update.md` for incremental builds, `query.md` for traversal, `github-and-merge.md` for multiple roots, `exports.md` for alternate formats, `transcribe.md` for media, and `add-watch.md` or `hooks.md` for requested automation. Check the installed layout if the version differs.

Use the host agent for semantic work or an authorized backend. Check the destination before sending any source externally. A configured key alone does not authorize uploading the corpus. Use host-native task controls for parallel work when available and authorized. Keep generated data under the ignored output directory. Install persistent hooks or watchers only on request.
