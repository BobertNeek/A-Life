//! LOCAL-only evidence persistence. Never overwrites or retries a run directory.
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};
pub struct LocalEvidence {
    directory: PathBuf,
    last_valid: Option<Vec<u8>>,
}
impl LocalEvidence {
    pub fn begin(root: &Path, id: &str) -> io::Result<Self> {
        if id.is_empty()
            || id.len() > 96
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(io::Error::other("simple unique evidence_id required"));
        }
        fs::create_dir_all(root)?;
        // Raw evidence must not be uploaded. Never alter an existing ignore file.
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(root.join(".gitignore"))
        {
            Ok(mut file) => {
                file.write_all(b"*\n")?;
                file.sync_all()?;
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        let directory = root.join(id);
        fs::create_dir(&directory)?;
        let evidence = Self {
            directory,
            last_valid: None,
        };
        // Always protect the newly claimed run, even when the caller's outer
        // ignore file exists but does not cover raw checkpoints. Failure leaves
        // a claimed, non-retryable directory and no raw evidence is written.
        evidence.save(".gitignore", b"*\n")?;
        Ok(evidence)
    }
    pub fn save(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name == "."
            || name == ".."
        {
            return Err(io::Error::other("invalid evidence filename"));
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.directory.join(name))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        #[cfg(unix)]
        fs::File::open(&self.directory)?.sync_all()?;
        Ok(())
    }
    pub fn remember_valid(&mut self, bytes: Vec<u8>) {
        self.last_valid = Some(bytes);
    }
    pub fn retain_error_checkpoint(&self) -> io::Result<bool> {
        if let Some(bytes) = &self.last_valid {
            self.save("ERROR-LAST-VALID.cp.json", bytes)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    pub fn directory(&self) -> &Path {
        &self.directory
    }
}
/// Opt-in lossless CPU evidence format. This is not a model checkpoint schema.
#[cfg(feature = "cpu-backend")]
#[allow(dead_code)] // Explicit APIs need not be used by every including example.
pub mod compressed_checkpoint {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::io::Read;

    const MAGIC: &[u8; 8] = b"ALCPZ001";
    const FOOTER: &[u8; 8] = b"ENDCPZ01";
    const HEADER: usize = 88;
    /// Hard limit per uncompressed checkpoint; callers can choose less.
    pub const MAX_JSON_BYTES: usize = 256 * 1024 * 1024;
    const MAX_PAYLOAD_BYTES: usize = MAX_JSON_BYTES + 1024 * 1024;

    fn invalid() -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid compressed checkpoint evidence",
        )
    }
    fn digest(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }
    fn encode(bytes: &[u8], limit: usize) -> io::Result<Vec<u8>> {
        if bytes.len() > limit.min(MAX_JSON_BYTES) {
            return Err(invalid());
        }
        let payload = zstd::bulk::compress(bytes, 3)?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(invalid());
        }
        let mut encoded = Vec::with_capacity(HEADER + payload.len() + FOOTER.len());
        encoded.extend_from_slice(MAGIC);
        encoded.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        encoded.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        encoded.extend_from_slice(&digest(bytes));
        encoded.extend_from_slice(&digest(&payload));
        encoded.extend_from_slice(&payload);
        encoded.extend_from_slice(FOOTER);
        Ok(encoded)
    }
    /// Checks both hashes, exact lengths and one standard zstd frame before decoding.
    /// Returns the original bytes, never parsed/reformatted JSON. The byte limit is
    /// not a model validator; the caller must still validate the native checkpoint.
    pub fn read(path: &Path, limit: usize) -> io::Result<Vec<u8>> {
        let mut file = fs::File::open(path)?;
        let mut header = [0_u8; HEADER];
        file.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(invalid());
        }
        let original_len = u64::from_le_bytes(header[8..16].try_into().unwrap());
        let payload_len = u64::from_le_bytes(header[16..24].try_into().unwrap());
        if original_len > limit.min(MAX_JSON_BYTES) as u64
            || payload_len > MAX_PAYLOAD_BYTES as u64
            || file.metadata()?.len() != HEADER as u64 + payload_len + FOOTER.len() as u64
        {
            return Err(invalid());
        }
        // This format is emitted by bulk::compress; do not allocate a large
        // payload for a tiny declared original, even within the global cap.
        if payload_len as usize > zstd::zstd_safe::compress_bound(original_len as usize) {
            return Err(invalid());
        }
        let mut payload = vec![0; payload_len as usize];
        file.read_exact(&mut payload)?;
        let mut footer = [0; 8];
        file.read_exact(&mut footer)?;
        let mut extra = [0];
        if footer != *FOOTER
            || file.read(&mut extra)? != 0
            || digest(&payload) != header[56..88]
            || !payload.starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
            || zstd::zstd_safe::find_frame_compressed_size(&payload).map_err(|_| invalid())?
                != payload.len()
        {
            return Err(invalid());
        }
        let mut decoder = zstd::bulk::Decompressor::new()?;
        // Bounds decoder history independently of the declared output length.
        decoder.set_parameter(zstd::zstd_safe::DParameter::WindowLogMax(28))?;
        let bytes = decoder.decompress(&payload, original_len as usize)?;
        if bytes.len() != original_len as usize || digest(&bytes) != header[24..56] {
            return Err(invalid());
        }
        Ok(bytes)
    }
    impl LocalEvidence {
        /// Explicit opt-in. Final name must end in `.cp.zst`; default `save` is unchanged.
        /// Writes/syncs a create-only `.pending` file, verifies it, then atomically
        /// hard-links the final name without replacement. Pending evidence is retained
        /// on failure AND success (same inode, not a second payload allocation).
        /// Unsupported hard links fail closed. A post-link directory-sync error has
        /// an uncertain durability outcome: inspect, never retry/overwrite the name.
        pub fn save_compressed_checkpoint(
            &self,
            name: &str,
            bytes: &[u8],
            limit: usize,
        ) -> io::Result<()> {
            if !name.ends_with(".cp.zst") || name.len() > 160 {
                return Err(invalid());
            }
            let pending_name = format!("{name}.pending");
            let encoded = encode(bytes, limit)?;
            self.save(&pending_name, &encoded)?;
            let pending = self.directory.join(pending_name);
            if read(&pending, limit)? != bytes {
                return Err(invalid());
            }
            fs::hard_link(pending, self.directory.join(name))?;
            #[cfg(unix)]
            fs::File::open(&self.directory)?.sync_all()?;
            Ok(())
        }
        /// Separate API; the legacy JSON error-retention path remains byte-identical.
        pub fn retain_error_checkpoint_compressed(&self, limit: usize) -> io::Result<bool> {
            if let Some(bytes) = &self.last_valid {
                self.save_compressed_checkpoint("ERROR-LAST-VALID.cp.zst", bytes, limit)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }
}
