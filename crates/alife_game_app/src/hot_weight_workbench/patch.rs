use super::*;
use alife_core::OrganismId;
use alife_training::SameIndividualProgressV1;
use std::io::Write;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchWeightsArgs {
    pub expected_revision: DecimalU64,
    pub scope: WeightEditScope,
    pub guardrails: Option<WeightEditGuardrails>,
    pub edits: Vec<SynapseWeightEdit>,
    pub v11_dendritic_branches: Option<DendriticBranchSet>,
    #[serde(default)]
    pub v11_sparse_edges: Option<Vec<GpuV11SparseEdge>>,
    #[serde(default)]
    pub vnext_config: Option<VNextNeuralConfig>,
}

#[derive(Debug, Serialize)]
pub struct PatchWeightsResult {
    pub(super) revision: DecimalU64,
    phenotype_hash: String,
    changed_weights: usize,
    branch_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HotWeightRecipeV1 {
    pub schema: u16,
    pub source_sha256: String,
    pub base_phenotype_hash: String,
    pub target_phenotype_hash: String,
    pub revision: DecimalU64,
    pub policy_version: DecimalU64,
    pub scope: WeightEditScope,
    pub guardrails: WeightEditGuardrails,
    pub edits: Vec<SynapseWeightEdit>,
    pub v11_dendritic_branches: DendriticBranchSet,
    #[serde(default)]
    pub v11_sparse_edges: Vec<GpuV11SparseEdge>,
    #[serde(default)]
    pub vnext_config: VNextNeuralConfig,
}

#[derive(Debug, Serialize)]
pub struct ExportRecipeResult {
    recipe: HotWeightRecipeV1,
    written_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportCheckpointArgs {
    pub output_dir: PathBuf,
    pub controlled_gpu_time_ns: Option<DecimalU64>,
}

#[derive(Debug, Serialize)]
pub struct ExportCheckpointResult {
    output_dir: PathBuf,
    portable_world_path: PathBuf,
    calibrated_checkpoint_path: PathBuf,
    receipt_path: PathBuf,
    source_unchanged: bool,
    cold_verified: bool,
    exported_phenotype_hash: String,
    changed_weights: usize,
    branch_count: usize,
}

const CHECKPOINT_NAME: &str = "CALIBRATED-PARENT.alife-checkpoint";
const RECEIPT_NAME: &str = "HOT-WEIGHT-EXPORT-RECEIPT.json";
const PORTABLE_WORLD: &str = "life/world.json";

impl HotWeightWorkbench {
    pub fn patch_weights(&mut self, args: PatchWeightsArgs) -> Result<PatchWeightsResult> {
        let session = self.session_mut()?;
        session.expect_revision(args.expected_revision)?;
        ensure(args.edits.len() <= MAX_EDITS, "too many weight edits")?;
        let guardrails = args.guardrails.unwrap_or_default();
        let (base_bits, weights) = if args.edits.is_empty() {
            (true, None)
        } else {
            let w = req(validate_n2048_weight_edits(
                &session.base.phenotype,
                &session.source.handoff.actor.weights,
                &args.edits,
                args.scope,
                guardrails,
            ))?;
            let same = weights_bits_equal(&w, &session.source.handoff.actor.weights);
            (same, Some(w))
        };
        let (branches, vnext_config, vnext_sparse_edges) =
            session.base.resolve_vnext(args.v11_dendritic_branches, args.vnext_config, args.v11_sparse_edges)?;
        ensure(
            args.edits != session.current.edits
                || branches != session.current.branches
                || vnext_config != session.current.vnext_config
                || vnext_sparse_edges != session.current.vnext_sparse_edges,
            "calibration leaves the current policy unchanged",
        )?;
        let (inputs, phenotype) = if base_bits {
            (Arc::clone(&session.base.inputs), Arc::clone(&session.base.phenotype))
        } else {
            session.compile_calibrated_policy(weights.expect("non-empty edits produced weights"), true)?
        };
        session.commit_policy(Arc::new(Policy {
            inputs,
            phenotype,
            branches,
            vnext_config,
            vnext_sparse_edges,
            edits: args.edits,
            scope: args.scope,
            guardrails,
        }))
    }

    pub fn reset_weights(&mut self, expected_revision: DecimalU64) -> Result<PatchWeightsResult> {
        let session = self.session_mut()?;
        session.expect_revision(expected_revision)?;
        session.commit_policy(Arc::clone(&session.base))
    }

    pub fn export_recipe(&self, output_path: Option<PathBuf>) -> Result<ExportRecipeResult> {
        let recipe = self.session()?.recipe();
        if let Some(path) = &output_path {
            write_exclusive(path, &req(serde_json::to_vec_pretty(&recipe))?)?;
        }
        Ok(ExportRecipeResult { recipe, written_path: output_path })
    }

    pub fn export_checkpoint(&mut self, args: ExportCheckpointArgs) -> Result<ExportCheckpointResult> {
        let session = self.session_mut()?;
        let policy = Arc::clone(&session.current);
        ensure(
            !policy.edits.is_empty() || policy.vnext_differs(&session.base),
            "checkpoint export requires a weight, branch, or vNext edit",
        )?;
        let name = args.output_dir.file_name().ok_or_else(|| Error::request("output directory requires a name"))?;
        let parent =
            args.output_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).canonicalize()?;
        let output = parent.join(name);
        match fs::symlink_metadata(&output) {
            Ok(_) => return Err(Error::request("output directory already exists")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let staged = TemporaryDirectory::new(&parent)?;
        let pressure = session.pressure(args.controlled_gpu_time_ns);
        let (actor, revision) = (session.base_room.actor, session.revision);
        let mut scratch = session.baseline_export_room();
        let base = Arc::clone(&session.base);
        session.unpin()?;
        let reference = (|| {
            let backend = session.backend_mut()?;
            let handles = admit_wave(backend, std::slice::from_mut(&mut scratch), &base, &policy)?;
            let step = (|| {
                let rows = tick_rooms_with_replay(
                    backend,
                    &mut [&mut scratch.room],
                    &handles,
                    revision,
                    pressure,
                    WorkbenchPlasticity::Active,
                    false,
                    false,
                )
                .map_err(room_error)?;
                let after = backend.capture_workbench_typed_cut(handles[0], scratch.room.world.tick())?;
                Ok((rows.into_iter().next().expect("one tick"), after))
            })();
            match step {
                Ok(val) => {
                    finish_wave(backend, &handles, Ok(()))?;
                    Ok(val)
                }
                Err(err) => {
                    finish_wave(backend, &handles, Err(err))?;
                    unreachable!("failed scratch")
                }
            }
        })();
        let (reference, reference_gpu) = session.track_backend_failure(reference)?;
        // The workbench, writer and verifier have disjoint device lifetimes.
        session.drop_backend();
        if let Err(mut error) = session.export_with_cold_verification(
            &staged.path,
            actor,
            pressure,
            &scratch.room,
            &reference,
            &reference_gpu,
        ) {
            error.previous_session_recoverable = true;
            return Err(error);
        }
        session.reopen_backend()?;
        publish_directory_no_replace(&staged.path, &output)?;
        Ok(ExportCheckpointResult {
            portable_world_path: output.join(PORTABLE_WORLD),
            calibrated_checkpoint_path: output.join(CHECKPOINT_NAME),
            receipt_path: output.join(RECEIPT_NAME),
            output_dir: output,
            source_unchanged: true,
            cold_verified: true,
            exported_phenotype_hash: hex_words(policy.phenotype.phenotype_hash().0),
            changed_weights: policy.edits.len(),
            branch_count: policy.branches.branches().len(),
        })
    }
}

impl Session {
    pub(super) fn expect_revision(&self, expected: DecimalU64) -> Result<()> {
        if expected.0 != self.revision {
            return Err(Error::new("revision_conflict", format!("expected {}, current {}", expected.0, self.revision)));
        }
        Ok(())
    }

    pub(super) fn commit_policy(&mut self, policy: Arc<Policy>) -> Result<PatchWeightsResult> {
        let revision = self.revision.checked_add(1).ok_or_else(|| Error::request("revision exhausted"))?;
        let res = PatchWeightsResult {
            revision: DecimalU64(revision),
            phenotype_hash: hex_words(policy.phenotype.phenotype_hash().0),
            changed_weights: policy.edits.len(),
            branch_count: policy.branches.branches().len(),
        };
        self.current = policy;
        self.revision = revision;
        Ok(res)
    }

    fn recipe(&self) -> HotWeightRecipeV1 {
        HotWeightRecipeV1 {
            schema: 1,
            source_sha256: self.source_sha256.clone(),
            base_phenotype_hash: hex_words(self.base.phenotype.phenotype_hash().0),
            target_phenotype_hash: hex_words(self.current.phenotype.phenotype_hash().0),
            revision: DecimalU64(self.revision),
            policy_version: DecimalU64(self.source.handoff.policy_version),
            scope: self.current.scope,
            guardrails: self.current.guardrails,
            edits: self.current.edits.clone(),
            v11_dendritic_branches: self.current.branches.clone(),
            v11_sparse_edges: self.current.vnext_sparse_edges.clone(),
            vnext_config: self.current.vnext_config,
        }
    }

    fn baseline_export_room(&self) -> scenario::RoomRun {
        let spec = RoomScenarioSpec {
            room_id: "export".into(),
            setup: ScenarioSetup::SavedLifeBaseline,
            assertions: Vec::new(),
        };
        scenario::RoomCut::new(spec, self.base_room.clone(), Arc::clone(&self.base_cut), &self.base.phenotype, 0)
            .expect("admitted baseline room")
            .run()
    }

    fn open_writer_or_verifier(&self, life: &Path) -> Result<GpuLiveBrainRuntime> {
        let backend = self.open_production_backend(GpuRuntimeProfile::production_v1(), "invalid_source")?;
        check_same_adapter(&backend, self.adapter_digest)?;
        src(GpuLiveBrainRuntime::restore_workbench_audited_continuous_wake(backend, life, self.base_room.sampling))
    }

    fn export_with_cold_verification(
        &self,
        staged: &Path,
        actor: OrganismId,
        pressure: WorkbenchPressureControl,
        expected_world: &WorkbenchRoom,
        expected_row: &crate::gpu_live_runtime::workbench::DecisionEvidenceRow,
        expected_gpu: &GpuTypedCutSnapshot,
    ) -> Result<()> {
        let dir = staged.join("life");
        fs::create_dir(&dir)?;
        let life_bundle = self.source.life.as_ref().ok_or_else(|| Error::source("private life is missing"))?;
        src(life::materialize(life_bundle, &dir))?;
        let (save_path, asset_root) = (dir.join("world.json"), dir.join("world-assets"));
        let mut writer = self.open_writer_or_verifier(&dir)?;
        let deadline = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            .saturating_add(30);
        src(writer.quiesce_live_foundation_policy_boundary(actor, deadline))?;
        if !self.current.edits.is_empty() {
            let asset = self.current.inputs.n2048_candidate_asset().expect("compiled asset").clone();
            let tr = src(N2048LivePolicyTransition::calibrate_existing_policy(
                &self.base.inputs,
                self.source.handoff.policy_version,
                asset,
            ))?;
            let receipt = src(writer.install_live_foundation_policy(actor, &tr))?;
            ensure_src(
                receipt.submission_completed && receipt.mutable_words_written == 0,
                "export policy installation altered mutable GPU authority",
            )?;
        }
        if self.current.vnext_differs(&self.base) {
            src(writer.set_workbench_export_vnext(
                actor,
                &self.current.branches,
                Some(&self.current.vnext_config),
                Some(&self.current.vnext_sparse_edges),
            ))?;
        }
        src(writer.quiesce_live_foundation_checkpoint(deadline))?;
        let exact = src(writer.capture_portable_checkpoint())?;
        src(GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &exact))?;
        drop(writer);

        let embedded = src(life::capture(&dir))?;
        let mut handoff = self.source.handoff.clone();
        handoff.compiler_inputs = (*self.current.inputs).clone();
        handoff.actor.phenotype_hash = self.current.phenotype.phenotype_hash();
        handoff.actor.source_foundation_digest =
            self.current.inputs.n2048_candidate_asset().expect("marked asset").digest();
        handoff.actor.weights = self.current.weights_vec();
        let baseline = self.source.same_individual.as_ref().expect("admitted tag");
        let tick = self.base_room.world.tick().raw();
        let next = src(self.source.same_individual_workbench_calibration_successor(
            &self.source_bytes,
            handoff,
            embedded,
            SameIndividualProgressV1 {
                session_nonce: baseline.progress.session_nonce,
                organism_id: actor.raw(),
                session_start_world_tick: tick,
                world_tick: tick,
                trained_rows: 0,
                completed_updates: 0,
                sampling_temperature: self.base_room.sampling.temperature,
            },
            self.source.seeds.clone(),
            self.current.edits.is_empty(),
        ))?;
        let checkpoint_path = staged.join(CHECKPOINT_NAME);
        let bytes = src(next.encode())?;
        write_exclusive(&checkpoint_path, &bytes)?;
        let reopened = src(read_current_training_checkpoint(&checkpoint_path))?;
        src(reopened.require_workbench_calibratable())?;
        ensure_src(src(reopened.encode())? == bytes, "cold checkpoint bytes differ after validation")?;

        let mut verifier = self.open_writer_or_verifier(&dir)?;
        src(verifier.verify_workbench_export_topology_vnext(
            actor,
            &self.current.phenotype,
            &self.base_cut,
            &self.current.branches,
            &self.current.vnext_config,
            &self.current.vnext_sparse_edges,
        ))?;
        let (cold_room, cold_gpu) = src(verifier.workbench_import_cut(actor))?;
        let mut expected_v11 = self.base_cut.topology.v11_checkpoint.clone();
        expected_v11.dendritic_branches = self.current.branches.clone();
        expected_v11.vnext_config = self.current.vnext_config;
        expected_v11.vnext_sparse_edges = self.current.vnext_sparse_edges.clone();
        if self.current.vnext_config.kv_scratchpad_enabled && expected_v11.vnext_kv_scratchpad.is_empty() {
            expected_v11.vnext_kv_scratchpad = vec![0.0; alife_core::VNEXT_KV_LEN];
        } else if !self.current.vnext_config.kv_scratchpad_enabled {
            expected_v11.vnext_kv_scratchpad.clear();
        }
        ensure_src(
            cold_gpu.phenotype.phenotype_hash() == self.current.phenotype.phenotype_hash()
                && cold_gpu.topology.v11_checkpoint == expected_v11
                && banks_equal(&self.base_cut, &cold_gpu)
                && cold_room.sampling == self.base_room.sampling
                && cold_room.private_prior_resume == self.base_room.private_prior_resume,
            "independent restore changed policy, topology, banks or sampling",
        )?;
        let actual = src(verifier.step_workbench_cold_verify(pressure))?;
        let (actual_room, actual_gpu) = src(verifier.workbench_import_cut(actor))?;
        let mut diffs = expected_row.parity_differences(&actual);
        if !banks_equal(expected_gpu, &actual_gpu) {
            diffs.push("fast or lifetime banks");
        }
        diffs.extend(src(expected_world.parity_differences(&actual_room))?);
        if !diffs.is_empty() {
            return Err(Error::source(format!(
                "cold verifier diverged from workbench evaluation in {}",
                diffs.join(", ")
            )));
        }
        drop(verifier);
        ensure_src(
            alife_training::native_receipt::sha256_file(&self.source_path)? == self.source_sha256,
            "source checkpoint changed during export",
        )?;
        let receipt = serde_json::json!({
            "schema": 1, "source_sha256": self.source_sha256,
            "calibrated_checkpoint_sha256": alife_training::native_receipt::sha256(&bytes),
            "portable_world_path": PORTABLE_WORLD, "calibrated_checkpoint_path": CHECKPOINT_NAME,
            "receipt_path": RECEIPT_NAME, "cold_verified": true,
            "exported_phenotype_hash": hex_words(self.current.phenotype.phenotype_hash().0),
            "changed_weights": self.current.edits.len(), "branch_count": self.current.branches.branches().len(),
        });
        write_exclusive(&staged.join(RECEIPT_NAME), &req(serde_json::to_vec_pretty(&receipt))?)?;
        Ok(())
    }
}

fn banks_equal(a: &GpuTypedCutSnapshot, b: &GpuTypedCutSnapshot) -> bool {
    let (a, b) = (a.checkpoint.clone().into_parts(), b.checkpoint.clone().into_parts());
    a.lifetime_bank_0_bits == b.lifetime_bank_0_bits
        && a.lifetime_bank_1_bits == b.lifetime_bank_1_bits
        && a.fast_bank_0_bits == b.fast_bank_0_bits
        && a.fast_bank_1_bits == b.fast_bank_1_bits
        && a.active_weight_bank == b.active_weight_bank
}

fn write_exclusive(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(windows)]
fn publish_directory_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_WRITE_THROUGH};
    let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
    let (from, to) = (wide(from), wide(to));
    // Both slices are NUL-terminated and remain live across this call.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn publish_directory_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::ffi::{c_char, c_int, c_uint, CString};
    use std::os::unix::ffi::OsStrExt;
    let (from, to) = (CString::new(from.as_os_str().as_bytes())?, CString::new(to.as_os_str().as_bytes())?);
    #[cfg(target_os = "linux")]
    let rc = {
        unsafe extern "C" {
            fn renameat2(
                olddirfd: c_int,
                oldpath: *const c_char,
                newdirfd: c_int,
                newpath: *const c_char,
                flags: c_uint,
            ) -> c_int;
        }
        unsafe { renameat2(-100, from.as_ptr(), -100, to.as_ptr(), 1) } // AT_FDCWD, RENAME_NOREPLACE
    };
    #[cfg(target_os = "macos")]
    let rc = {
        unsafe extern "C" {
            fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
        }
        unsafe { renamex_np(from.as_ptr(), to.as_ptr(), 4) } // RENAME_EXCL
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn publish_directory_no_replace(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "atomic no-replace publication is unavailable"))
}

#[cfg(all(test, any(windows, target_os = "linux", target_os = "macos")))]
#[test]
fn hot_weight_workbench_publish_refuses_an_existing_directory() {
    let root = TemporaryDirectory::new(&std::env::temp_dir()).unwrap();
    let (from, to) = (root.path.join("staging"), root.path.join("published"));
    fs::create_dir(&from).unwrap();
    fs::write(from.join("new"), b"new").unwrap();
    fs::create_dir(&to).unwrap();
    fs::write(to.join("existing"), b"existing").unwrap();
    assert!(publish_directory_no_replace(&from, &to).is_err());
    assert_eq!(fs::read(to.join("existing")).unwrap(), b"existing");
    assert_eq!(fs::read(from.join("new")).unwrap(), b"new");
    let absent = root.path.join("unused");
    publish_directory_no_replace(&from, &absent).unwrap();
    assert_eq!(fs::read(absent.join("new")).unwrap(), b"new");
}
