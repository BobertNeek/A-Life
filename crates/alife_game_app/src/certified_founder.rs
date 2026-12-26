//! Certified `Standard2048` (`R86`) germline bundle embedded for default New Game admission.
//!
//! Contains only inherited germline structure (trained 32,768-weight foundation,
//! 512-branch `InheritedNeuralWiring`, and diploid donor genome) with zero
//! acquired memory, lifetime weights, or private body state.

use std::sync::OnceLock;

use alife_core::{dendritic::InheritedNeuralWiring, CreatureGenome, PhenotypeCompilerInputs};

use crate::GameAppShellError;

const COMPILER_INPUTS_JSON: &[u8] = include_bytes!("../../../assets/founders/standard-n2048-r86/compiler-inputs.json");
const INHERITED_WIRING_JSON: &[u8] =
    include_bytes!("../../../assets/founders/standard-n2048-r86/inherited-wiring.json");
const DONOR_GENOME_JSON: &[u8] = include_bytes!("../../../assets/founders/standard-n2048-r86/donor-genome.json");

pub const CERTIFIED_N2048_CANDIDATE_ID: &str = "standard-n2048-r86";
pub const CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256: &str =
    "17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965";

const CERTIFIED_N2048_BRANCH_COUNT: usize = 512;
const COMPILER_INPUTS_BLAKE3: &str = "c45bfa364a48e8f248552d22104e2e96c951db4c1e9ae5701cf8bee62d9dc332";
const INHERITED_WIRING_BLAKE3: &str = "0ba6e49d6359e582283b7fedfbb406a1de0e1b7ee99258bad71a8a0dc095e3cb";
const DONOR_GENOME_BLAKE3: &str = "948d70c830e01c4c99679e1913a1dbbb1147cc6a6a8ac796288d3b99d07898ad";

#[derive(Debug, Clone)]
pub struct CertifiedN2048Germline {
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub inherited_wiring: InheritedNeuralWiring,
    pub donor_genome: CreatureGenome,
}

fn verify_blake3(label: &str, bytes: &[u8], expected_hex: &str) -> Result<(), GameAppShellError> {
    let actual = blake3::hash(bytes).to_hex();
    if actual.as_str() != expected_hex {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!(
                "certified N2048 germline blake3 mismatch for {label}: expected {expected_hex}, got {actual}"
            ),
        });
    }
    Ok(())
}

/// Parse and pin-verify the bundled certified `Standard2048` (`R86`) germline once.
pub fn certified_n2048_germline() -> Result<&'static CertifiedN2048Germline, GameAppShellError> {
    static CACHE: OnceLock<Result<CertifiedN2048Germline, String>> = OnceLock::new();
    let entry = CACHE.get_or_init(|| {
        (|| -> Result<CertifiedN2048Germline, GameAppShellError> {
            verify_blake3("compiler-inputs.json", COMPILER_INPUTS_JSON, COMPILER_INPUTS_BLAKE3)?;
            verify_blake3("inherited-wiring.json", INHERITED_WIRING_JSON, INHERITED_WIRING_BLAKE3)?;
            verify_blake3("donor-genome.json", DONOR_GENOME_JSON, DONOR_GENOME_BLAKE3)?;
            let compiler_inputs: PhenotypeCompilerInputs =
                serde_json::from_slice(COMPILER_INPUTS_JSON).map_err(|e| {
                    GameAppShellError::InvalidProductionFrontend {
                        message: format!("failed to parse certified compiler-inputs.json: {e}"),
                    }
                })?;
            let inherited_wiring: InheritedNeuralWiring =
                serde_json::from_slice(INHERITED_WIRING_JSON).map_err(|e| {
                    GameAppShellError::InvalidProductionFrontend {
                        message: format!("failed to parse certified inherited-wiring.json: {e}"),
                    }
                })?;
            let donor_genome: CreatureGenome = serde_json::from_slice(DONOR_GENOME_JSON).map_err(|e| {
                GameAppShellError::InvalidProductionFrontend {
                    message: format!("failed to parse certified donor-genome.json: {e}"),
                }
            })?;
            if inherited_wiring.dendritic_branches.branches().len() != CERTIFIED_N2048_BRANCH_COUNT {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: format!(
                        "certified N2048 germline expected {CERTIFIED_N2048_BRANCH_COUNT} dendritic branches, got {}",
                        inherited_wiring.dendritic_branches.branches().len(),
                    ),
                });
            }
            if compiler_inputs.n2048_candidate_asset().is_none() {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: "certified N2048 germline is missing its trained foundation asset".to_string(),
                });
            }
            Ok(CertifiedN2048Germline { compiler_inputs, inherited_wiring, donor_genome })
        })()
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| GameAppShellError::InvalidProductionFrontend { message: msg.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_certified_n2048_germline_parses_and_matches_pinned_hashes() {
        let g = certified_n2048_germline().unwrap_or_else(|e| {
            panic!(
                "germline load failed: {e}\nactual blake3:\n  compiler-inputs={}\n  inherited-wiring={}\n  donor-genome={}",
                blake3::hash(COMPILER_INPUTS_JSON).to_hex(),
                blake3::hash(INHERITED_WIRING_JSON).to_hex(),
                blake3::hash(DONOR_GENOME_JSON).to_hex(),
            )
        });
        assert_eq!(g.inherited_wiring.dendritic_branches.branches().len(), 512);
        assert_eq!(g.compiler_inputs.n2048_candidate_asset().unwrap().weights().len(), 32_768);
        assert_eq!(g.donor_genome.express().unwrap().brain_genome, *g.compiler_inputs.genome());
    }
}
