# alife_storage

Own optional process-local logical-byte output quotas for exclusively owned
temporary output trees. Keep simulation, neural, and archive logic outside this
crate.

Preserve atomic staged-file replacement and immutability of existing files. With
no active quota registered, wrappers must fall straight through to ordinary
filesystem operations.
