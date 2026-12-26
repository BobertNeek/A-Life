//! Device-free, opt-in migration and cold verification of detached lab data.
#![recursion_limit = "256"]
use alife_training::research_growth::{
    r86_source, rich_fixture, sha256, FrameworkMask, ResearchGrowth, ResearchSource, Result,
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

const USAGE: &str =
    "n4096_growth <migrate|verify> <r86|fixture|research-source.json> <bundle-directory> [--mask framework.json]";

fn read(path: &Path) -> Result<Vec<u8>> {
    let info = fs::metadata(path)?;
    if !info.is_file() || info.len() > 128 * 1024 * 1024 {
        return Err(format!("invalid or oversized research input {}", path.display()).into());
    }
    Ok(fs::read(path)?)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if matches!(args.as_slice(), [flag] if flag == "--help" || flag == "-h") {
        println!("{USAGE}");
        println!("migrate creates a new directory. verify rebuilds from the specified source and compares every file.");
        println!("Use r86 for the certified germline, fixture for a synthetic v5 checkpoint, or a detached qualia.n2048_research_source.v1 JSON file.");
        println!("Use the same optional framework mask for both commands. World saves and promotion are unsupported.");
        return Ok(());
    }
    let [op, name, dest, more @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let write = match op.to_str() {
        Some("migrate") => true,
        Some("verify") => false,
        _ => return Err(USAGE.into()),
    };
    let mut source = match name.to_str() {
        Some("r86") => r86_source()?,
        Some("fixture") => rich_fixture()?,
        _ => ResearchSource::decode(&read(Path::new(name))?)?,
    };
    match more {
        [] => {}
        [flag, mask] if flag == "--mask" && source.framework_mask.is_none() => {
            source.framework_mask = Some(serde_json::from_slice::<FrameworkMask>(&read(Path::new(mask))?)?);
        }
        _ => return Err(USAGE.into()),
    }
    let dir = PathBuf::from(dest);
    if write && dir.try_exists()? {
        return Err("refusing to overwrite an existing output directory".into());
    }
    // Rebuild from the independently supplied source, never from the mapping,
    // hashes, or verification results declared by the output.
    let bundle = source.migrate()?;
    let g = &bundle.growth;
    let receipt = &g.migration.receipt;
    let v = &g.v11_checkpoint;
    let mut files = BTreeMap::new();
    files.insert("source.json", serde_json::to_vec(&source)?);
    files.insert("growth.json", serde_json::to_vec(g)?);
    files.insert("inherited-stratum.json", serde_json::to_vec(&bundle.cumulative_mask)?);
    if let Some(wiring) = &bundle.carried_wiring {
        files.insert("inherited-wiring.json", serde_json::to_vec(wiring)?);
    }
    if let Some(mask) = &bundle.carried_mask {
        files.insert("framework-mask.json", serde_json::to_vec(mask)?);
    }
    let hashes: BTreeMap<_, _> = files.iter().map(|(&name, bytes)| (name, sha256(bytes))).collect();
    let proof = json!({
        "schema": "qualia.n4096_research_proof.v1",
        "promoted": receipt.promoted,
        "execution": "cpu_replay_and_device_free_gpu_layout",
        "files_sha256": hashes,
        "source_foundation_blake3": g.source_foundation_digest.to_string(),
        "source_policy_version": source.compiler_inputs.live_policy().map(|p| p.policy_version),
        "source_plan_digest": g.source_plan_digest, "target_plan_digest": g.target_plan_digest,
        "source_hash": receipt.source_hash, "target_hash": receipt.target_hash,
        "source_layout": receipt.source_address_map_digest.to_string(),
        "target_layout": receipt.target_address_map_digest.to_string(),
        "architecture_schema": g.migration.phenotype.cognitive_architecture().schema_version(),
        "memory_candidate_gain": g.migration.phenotype.cognitive_architecture().memory_candidate_bound(),
        "branch_allowance": g.migration.phenotype.cognitive_architecture().dendritic_branch_capacity(),
        "neurons_preserved": receipt.source_to_target_neurons.len(),
        "synapses_preserved": receipt.source_to_target_synapses.len(),
        "dormant_neurons": receipt.expansion_neurons_dormant,
        "dormant_synapses": receipt.expansion_synapses_dormant,
        "speech_synapses": g.migration.phenotype.speech_decoder().ok_or("missing speech bank")?.decoder_synapse_count(),
        "branches": v.dendritic_branches.branches().len(),
        "taps": v.dendritic_branches.branches().iter().map(|b| b.inputs.len()).sum::<usize>(),
        "sparse_edges": v.vnext_sparse_edges.len(), "structural_edges": v.structural.connection_count(),
        "structural_candidates": v.structural.candidate_count(),
        "gates": [v.vnext_config.kv_write_gate_neuron, v.vnext_config.kv_reset_gate_neuron],
        "kv_words": v.vnext_kv_scratchpad.len(),
        "external_inherited_wiring": bundle.carried_wiring.is_some(),
        "carried_framework_mask": bundle.carried_mask.is_some(),
        "inherited_locks": bundle.cumulative_mask.protected_decoder_edits.len(),
        "source_sealed_brain_digest": source.sealed_brain.as_ref().map(|s| s.canonical_digest),
        "sealed_brain_digest": g.sealed_brain.as_ref().map(|s| s.canonical_digest),
        "physical_weights_per_bank": g.sealed_brain.as_ref().map(|s| s.parts.fast_bank_0_bits.len()),
        "replay_events": g.sealed_brain.as_ref().map(|s| s.parts.replay_journal_event_count),
        "replay_spans": g.sealed_brain.as_ref().map(|s| s.parts.replay_spans.len()),
        "max_optimizer_age": g.trainer_checkpoint.as_ref().and_then(|cp| cp.update_ages.iter().max()),
        "optimizer_step": g.trainer_checkpoint.as_ref().map(|cp| cp.optimizer_step),
        "probe": g.probe, "optimizer_probe": g.optimizer_probe,
    });
    files.insert("proof.json", serde_json::to_vec_pretty(&proof)?);
    if write {
        fs::create_dir(&dir)?;
        for (name, bytes) in &files {
            let mut f = OpenOptions::new().create_new(true).write(true).open(dir.join(name))?;
            f.write_all(bytes)?;
            f.sync_all()?;
        }
    }
    if fs::read_dir(&dir)?.count() != files.len() {
        return Err("missing or unexpected files in growth bundle".into());
    }
    for (name, expected) in &files {
        let actual = read(&dir.join(name))?;
        if actual != *expected {
            return Err(format!("independent reconstruction differs in {name}").into());
        }
        if *name == "growth.json" {
            let decoded: ResearchGrowth = serde_json::from_slice(&actual)?;
            if serde_json::to_vec(&decoded)? != actual {
                return Err("growth codec did not preserve all bits".into());
            }
        }
        if *name == "source.json" && ResearchSource::decode(&actual)? != source {
            return Err("source codec did not preserve the research input".into());
        }
    }
    println!("{}", serde_json::to_string_pretty(&proof)?);
    Ok(())
}
