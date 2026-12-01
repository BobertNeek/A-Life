# Paused recovery controller

This source implements the replacement ledger's **paused administrative writer**. It does not schedule tests, write brain weights, promote, reconstruct lost history, or unpause. It appends only authenticated dispositions for named surviving candidate evidence. It never treats the missing predecessor queue as empty. Keep the installed watchdog and official state unchanged during review.

## Verify

Use Python 3 on Linux and cryptography with Ed25519 raw key support. Set `QUALIA_EXACT_GENESIS` to the exact private replacement ledger JSON, then run `python3 -B test_controller.py`. The suite generates temporary keys, uses real subprocesses for CLI replay, forces process exits before and after the durable head change, and injects directory sync failure after the rename. It does not need a GPU or edit the provided genesis.

For a fresh process restore check, use `controller.py replay --root <owner-0700-directory> --policy-sha <trusted-policy-digest> --expected-head <independently-verified-head>`. It requires the observed head to match the independently obtained value; do not derive that expected value from the same archive. A valid older archive is only historical evidence when a newer verified head exists. No signer private keys belong inside an archive.

## Limited write path

Initialize an empty, separate owner-only draft directory with `init-draft --genesis <exact-file> --policy <canonical-policy-file>` and an independently known `--policy-sha`. The controller binds the policy digest and separate authority/controller public keys. All envelopes are canonical sorted compact JSON with trailing newline; Ed25519 signs the domain-separated canonical payload (see source). A fresh write requires an exact one-shot permit from that authority, the current independently verified head, the exact original receipt and independent review evidence bytes, both bound by the permit, and the separate controller signing key. It records hashes and validates bytes, not the meaning of the affidavits; the authority must verify the provenance of those underlying documents before signing. Keep key files private and outside the journal. Without `--commit`, apply only replays and writes nothing.

Under one owner lock, the writer persists and reads back immutable evidence/event/snapshot files, flushes the directory, and only then atomically replaces the head. Readers validate the complete signed chain, sequence, committed UTC, and evidence digests. An exact retry resyncs the journal directory before returning the original receipt, even after expiry, without appending another event. A readable head alone is not proof that its rename survived a failed sync. If the directory sync still fails, apply refuses to confirm durability. Fresh writes check the permit at entry and again immediately before head replacement, under the same lock. If expiry is crossed during file staging, the old head stays authoritative. The signed event time is the staging authorization time; the final check is before publication, not a post-fsync timestamp. Unreferenced objects after interruption never count as a transaction.

Keep each generation’s verification policy and public keys with its historical receipt. Rotate signers only in a separately reviewed generation transition; never replace policy.json in place.

Live deployment still needs real signer provisioning, verified off-host head and archive readback, a separately verified native reopen and control, and authorized paused cutover. There is no live scheduler integration in this implementation.
