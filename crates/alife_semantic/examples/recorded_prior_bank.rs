//! Offline export/inspection of existing captured semantic-prior responses.
//! This example cannot initialize an inference provider or generate outputs.

#[cfg(feature = "local-llamacpp")]
mod offline {
    use std::{fs::File, io::Read, path::Path};

    use alife_semantic::{RecordedPriorBank, RecordedPriorOrigin, MAX_RECORDED_PRIOR_BANK_BYTES};

    const MAX_ORIGIN_BYTES: usize = 4096;

    fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|error| format!("cannot open {}: {error}", path.display()))?
            .take((limit + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        if bytes.len() > limit {
            return Err(format!("{} exceeds {limit} bytes", path.display()));
        }
        Ok(bytes)
    }

    fn export(
        cache_path: &Path,
        origin_path: &Path,
        expected_context_contract: &str,
        bank_path: &Path,
    ) -> Result<usize, String> {
        let origin: RecordedPriorOrigin =
            serde_json::from_slice(&read_bounded(origin_path, MAX_ORIGIN_BYTES)?)
                .map_err(|error| format!("invalid source capture origin JSON: {error}"))?;
        let bank = RecordedPriorBank::from_cache_json_slice(
            origin,
            &read_bounded(cache_path, MAX_RECORDED_PRIOR_BANK_BYTES)?,
            expected_context_contract,
        )?;
        bank.save(bank_path)?;
        Ok(bank.entries().len())
    }

    pub fn run(args: &[String]) -> Result<(), String> {
        match args {
            [command, cache, origin, contract, bank] if command == "export" => {
                let entries = export(Path::new(cache), Path::new(origin), contract, Path::new(bank))?;
                println!("Exported {entries} existing captured responses to {bank}; no inference was performed.");
                println!("Source provenance is caller-declared; this export does not establish recording authenticity or neural use.");
                Ok(())
            }
            [command, path, contract] if command == "inspect" => {
                let bank = RecordedPriorBank::load(path, contract)?;
                println!("Valid frozen bank: {} exact contexts", bank.entries().len());
                println!("Source provider: {}", bank.origin().provider_identity);
                println!("Declared source model: {}", bank.origin().model);
                println!("Declared model SHA256: {}", bank.origin().model_sha256);
                println!("Context contract: {}", bank.origin().context_contract);
                println!("Validation checks compatibility and bounds, not recording authenticity or neural use.");
                Ok(())
            }
            _ => Err(concat!(
                "usage: recorded_prior_bank export <captured-cache.json> <capture-origin.json> ",
                "<expected-context-contract> <new-bank.json>\n",
                "       recorded_prior_bank inspect <bank.json> <expected-context-contract>\n",
                "Origin JSON must contain provider_identity, model, model_sha256, context_contract ",
                "copied from the actual source capture/runtime receipt. Use unverified-model only ",
                "when the source model digest was not verified. Export refuses existing files."
            )
            .into()),
        }
    }
}

#[cfg(feature = "local-llamacpp")]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = offline::run(&args) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "local-llamacpp"))]
fn main() {
    eprintln!("recorded_prior_bank requires --features local-llamacpp; it performs no inference");
    std::process::exit(1);
}
