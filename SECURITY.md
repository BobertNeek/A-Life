# Reporting a security issue

Use [GitHub's private reporting form](https://github.com/BobertNeek/A-Life/security/advisories/new)
for issues in A-Life, its bundled crates or the generated source export. For
the standalone Ferracotta application and published crates, use
[Ferracotta's reporting form](https://github.com/BobertNeek/Ferracotta/security/advisories/new).

Include the revision, operating system, relevant features and a minimal way
to reproduce the problem. For graphics or cognition issues, include the GPU
and backend. Use a disposable profile with synthetic data. Keep private
brains, learned weights, save files, credentials and personal paths out of
reports and public issues.

## Dependency changes

Run `cargo audit --deny unsound --deny yanked` on the workspace and repeat
with `--file scripts/ferracotta/Cargo.lock` for the source export. CI checks
both lockfiles and requires registry publishing to be disabled. Review
unmaintained dependencies separately. A change to an archive codec requires
a saved-brain and weight compatibility check before it ships.
