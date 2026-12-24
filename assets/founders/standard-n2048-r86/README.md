# Certified Standard2048 Founder Germline (`standard-n2048-r86`)

Compact, certified `Standard2048` (`N2048`) founder germline extracted from cold-verified checkpoint `R86` (`17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965`).

Contains **only** inherited germline structure (no private save, no acquired lifetime learning weights, no memory traces, no live body state):
- `compiler-inputs.json`: `PhenotypeCompilerInputs` with the trained 32,768-weight `FoundationWeightAsset` and ABI digests.
- `inherited-wiring.json`: `InheritedNeuralWiring` (`512` dendritic branches, `vnext_config`, and `vnext_sparse_edges`).
- `donor-genome.json`: Diploid `CreatureGenome` preserving homologous brain-construction alleles.
- `manifest.json`: SHA-256 digests and qualification provenance.

## Qualification Provenance
- **Benchmark:** `n2048-survival-v2` (`ROOM_REVISION = 5`, `single_eat_acquire_first_bite_v1`, `nursery-grove-v5`, `BrainActivityPolicyV1::production_v2`)
- **Evaluated commit:** `fd3b5af4be06136fcdb19265a4875eb051b8d7c1`
- **Official blind `--qualify` (`290` rooms + `5 × 18,000`-tick Islands incl. `3` fresh blind seeds `>= 1,000,000`):** **`100 / 100`**, `deployment_ready: true`, `room_deaths: 0`, `blockers: []` (Reflexes `25/25`, Transfer `15/15`, Island `60/60`).
- **Separate mutations-ON verification (`8b887b3f` 24-locus bounds):** `6/6` Islands passed (`4 × 4f/18k` Gen 3–4 + `2 × 8f/30k` Gen 3: `24/24` alive on every world, `1,538` spontaneous mutations, `0` extinctions, `0` runtime errors).

## Shared-Brain Chemistry Breeds
New Game defaults to this certified `Standard2048` germline across two rival founding lineages (**Hearthkin** and **Bramblekin**) that share the **exact same trained `Standard2048` brain** while differentiating founder chemistry, temperament, appearance hue, lineage grouping, and heritable `KinScentLoci`.
