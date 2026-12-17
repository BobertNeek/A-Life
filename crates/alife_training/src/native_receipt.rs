//! Bounded legacy receipt import and immutable, hash-addressed native ancestry.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

pub const MAX_RECEIPT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_LEGACY_JSON_DEPTH: usize = 256;
pub const MAX_LINEAGE_RECEIPTS: usize = 100_000;
const MAX_LINEAGE_INDEX_BYTES: usize = MAX_RECEIPT_BYTES;
const DIRECTORY: &str = "source-lineage";
mod packs;

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}
pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Hash a checkpoint or receipt without loading the entire file into memory.
pub fn sha256_file(path: impl AsRef<Path>) -> io::Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

struct Unique(Value);
impl<'de> serde::Deserialize<'de> for Unique {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Unique, M::Error> {
                let mut out = serde_json::Map::new();
                while let Some((k, Unique(v))) = map.next_entry::<String, Unique>()? {
                    if out.insert(k, v).is_some() {
                        return Err(serde::de::Error::custom("duplicate seed evidence key"));
                    }
                }
                Ok(Unique(Value::Object(out)))
            }
            fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<Unique, S::Error> {
                let mut out = Vec::new();
                while let Some(Unique(v)) = seq.next_element()? {
                    out.push(v);
                }
                Ok(Unique(Value::Array(out)))
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Unique, E> {
                Ok(Unique(json!(v)))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
        }
        d.deserialize_any(Visitor)
    }
}

fn depth(bytes: &[u8]) -> io::Result<usize> {
    if bytes.len() > MAX_RECEIPT_BYTES {
        return Err(invalid("seed evidence exceeds64 MiB"));
    }
    let (mut string, mut escape, mut maximum, mut stack) = (false, false, 0, Vec::new());
    for &b in bytes {
        if string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                string = false;
            }
        } else {
            match b {
                b'"' => string = true,
                b'{' | b'[' => {
                    stack.push(b);
                    maximum = maximum.max(stack.len());
                    if maximum > MAX_LEGACY_JSON_DEPTH {
                        return Err(invalid("legacy receipt JSON exceeds bounded compatibility depth"));
                    }
                }
                b'}' | b']' if stack.pop() != Some(if b == b'}' { b'{' } else { b'[' }) => {
                    return Err(invalid("invalid JSON containers"));
                }
                _ => (),
            }
        }
    }
    Ok(maximum)
}

fn parse_checked(bytes: &[u8]) -> io::Result<Value> {
    let mut dec = serde_json::Deserializer::from_slice(bytes);
    dec.disable_recursion_limit();
    let Unique(v) = <Unique as serde::Deserialize>::deserialize(&mut dec).map_err(io::Error::other)?;
    dec.end().map_err(io::Error::other)?;
    Ok(v)
}

pub fn parse(bytes: &[u8]) -> io::Result<Value> {
    if depth(bytes)? > 96 {
        let bytes = bytes.to_vec();
        std::thread::Builder::new()
            .name("legacy-receipt-reader".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(move || parse_checked(&bytes))?
            .join()
            .map_err(|_| invalid("legacy receipt reader panicked"))?
    } else {
        parse_checked(bytes)
    }
}

fn read_bytes(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(MAX_RECEIPT_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_RECEIPT_BYTES {
        return Err(invalid("seed evidence exceeds64 MiB"));
    }
    Ok(bytes)
}

pub fn read(path: &Path) -> io::Result<(Vec<u8>, Value)> {
    let bytes = read_bytes(path)?;
    let value = parse(&bytes)?;
    Ok((bytes, value))
}

#[derive(Debug)]
pub struct Lineage {
    frames: Vec<Frame>,
    pub terminal_proof: Option<Value>,
    pub legacy_proof_error: Option<String>,
    blobs: BTreeMap<String, usize>,
    retained: BTreeMap<String, Vec<u8>>,
    index_bytes: usize,
    source_directory: PathBuf,
    store: packs::Store,
}

#[derive(Debug)]
enum Frame {
    Inline(Value),
    Archived(String),
    TerminalProof,
}

fn header(value: &Value) -> Value {
    let mut result = serde_json::Map::new();
    if let Some(obj) = value.as_object() {
        for (k, v) in obj {
            if k == "seed_provenance" {
                let prov = v
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .filter(|(pk, _)| pk.as_str() != "native_source_receipt")
                            .map(|(pk, pv)| (pk.clone(), pv.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                result.insert(k.clone(), Value::Object(prov));
            } else {
                result.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(result)
}

fn parent(value: &Value) -> io::Result<(&str, &str)> {
    let map = value["seed_provenance"]["source_sha256"]
        .as_object()
        .ok_or_else(|| invalid("missing training ancestry hashes"))?;
    let names: Vec<_> =
        ["cycle.json", "cpu-cycle.json", "group50.json"].into_iter().filter(|n| map.contains_key(*n)).collect();
    if names.len() != 1
        || map.len() != 4
        || ["trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"]
            .iter()
            .any(|n| !map.contains_key(*n))
    {
        return Err(invalid("invalid native ancestry pin set"));
    }
    Ok((names[0], map[names[0]].as_str().ok_or_else(|| invalid("missing pinned ancestry receipt hash"))?))
}

fn digest_name(digest: &str) -> io::Result<String> {
    if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return Err(invalid("invalid lineage SHA256"));
    }
    Ok(format!("{digest}.json"))
}

fn load_flat_blob(directory: &Path, digest: &str) -> io::Result<Vec<u8>> {
    let base = directory.join(DIRECTORY);
    if fs::symlink_metadata(&base)?.file_type().is_symlink() {
        return Err(invalid("lineage directory must not be a symlink"));
    }
    let path = base.join(digest_name(digest)?);
    if !fs::symlink_metadata(&path)?.is_file() {
        return Err(invalid("lineage blob must be a regular file"));
    }
    let bytes = read_bytes(&path)?;
    if sha256(&bytes) != digest {
        return Err(invalid("lineage blob differs from pinned SHA256"));
    }
    Ok(bytes)
}

pub fn read_ancestry_blob(directory: &Path, digest: &str) -> io::Result<Vec<u8>> {
    packs::Store::open(directory)?.read(directory, digest)
}

impl Lineage {
    pub fn load(root: &Value, directory: &Path) -> io::Result<Self> {
        let mut res = Self {
            frames: Vec::new(),
            terminal_proof: None,
            legacy_proof_error: None,
            blobs: BTreeMap::new(),
            retained: BTreeMap::new(),
            index_bytes: 0,
            source_directory: directory.to_path_buf(),
            store: packs::Store::open(directory)?,
        };
        let (mut current, mut seen, mut current_digest, mut expected_domain) =
            (root.clone(), BTreeSet::new(), None, None::<String>);
        loop {
            res.push_frame(&current, current_digest.take())?;
            let prov = &current["seed_provenance"];
            let group = current["complete"] == true
                && current["mode"] == "group50_shared_habitat"
                && current["population"] == 50;
            let cpu = current["complete"] == true
                && matches!(
                    current["mode"].as_str(),
                    Some("native_cpu_fresh_cohort" | "native_cpu_cooperative_founder" | "native_cpu_untrained_founder")
                )
                && current["backend"] == "native-cpu"
                && current["receipt_filename"] == "cpu-cycle.json"
                && current["objective_state_reset"] == false
                && current["biological_objective_version"] == 2
                && current["critic_objective_version"] == 1;
            if expected_domain.as_deref().is_some_and(|n| match n {
                "cpu-cycle.json" => !cpu,
                "group50.json" => !group,
                _ => true,
            }) {
                return Err(invalid("invalid training ancestry receipt domain"));
            }
            if !prov.is_object()
                || (!prov["native_source_receipt"].is_object() && prov.get("native_source_receipt_ref").is_none())
            {
                if expected_domain.is_some()
                    && !(cpu
                        && current["fixture"] == true
                        && prov["source_sha256"].as_object().is_some_and(|m| m.is_empty()))
                {
                    return Err(invalid("truncated native training ancestry"));
                }
                break;
            }
            if !group && !cpu {
                return Err(invalid("invalid training ancestry receipt"));
            }
            let (name, expected) = parent(&current)?;
            let (name, expected) = (name.to_owned(), expected.to_owned());
            let terminal_pins = prov["source_sha256"].clone();
            let child = if let Some(reference) = prov.get("native_source_receipt_ref") {
                if prov.get("native_source_receipt").is_some() || reference.as_str() != Some(expected.as_str()) {
                    return Err(invalid("lineage reference differs from direct predecessor pin"));
                }
                if !seen.insert(expected.clone()) {
                    return Err(invalid("cyclic or repeated lineage reference"));
                }
                let bytes = res.store.read(directory, &expected)?;
                let val = parse(&bytes)?;
                res.reserve_index(256)?;
                res.blobs.insert(expected.clone(), bytes.len());
                current_digest = Some(expected);
                val
            } else {
                let child = current["seed_provenance"]["native_source_receipt"].take();
                if name != "cycle.json" {
                    let mut verified = false;
                    if res.frames.len() == 1 {
                        let retained =
                            directory.join(if cpu { "source-native" } else { "source-receipts" }).join(&name);
                        if retained.is_file() {
                            let (bytes, doc) = read(&retained)?;
                            verified = sha256(&bytes) == expected && doc == child;
                            if !verified {
                                res.legacy_proof_error
                                    .get_or_insert("retained training ancestry receipt changed".into());
                            }
                        }
                    }
                    if !verified {
                        for mut bytes in [
                            serde_json::to_vec(&child).map_err(io::Error::other)?,
                            serde_json::to_vec_pretty(&child).map_err(io::Error::other)?,
                        ] {
                            verified |= sha256(&bytes) == expected;
                            bytes.push(b'\n');
                            verified |= sha256(&bytes) == expected;
                        }
                    }
                    if !verified {
                        res.legacy_proof_error
                            .get_or_insert("embedded training receipt differs from pinned source hash".into());
                    }
                }
                child
            };
            if name == "cycle.json" {
                let proof = json!({"pin_set_sha256":sha256(&serde_json::to_vec(&terminal_pins).map_err(io::Error::other)?),"terminal_native_receipt":child});
                res.reserve_index(serde_json::to_vec(&proof).map_err(io::Error::other)?.len())?;
                res.terminal_proof = Some(proof);
                if current_digest.is_some() {
                    res.push_frame(&child, current_digest.take())?;
                } else {
                    res.push_index_frame(Frame::TerminalProof, 128)?;
                }
                break;
            }
            expected_domain = Some(name);
            current = child;
        }
        Ok(res)
    }

    fn reserve_index(&mut self, bytes: usize) -> io::Result<()> {
        self.index_bytes = self
            .index_bytes
            .checked_add(bytes)
            .filter(|&n| n <= MAX_LINEAGE_INDEX_BYTES)
            .ok_or_else(|| invalid("native lineage reference index exceeds64 MiB"))?;
        Ok(())
    }

    fn push_frame(&mut self, value: &Value, digest: Option<String>) -> io::Result<()> {
        let (frame, bytes) = if let Some(d) = digest {
            (Frame::Archived(d), 128)
        } else {
            let v = header(value);
            let b = serde_json::to_vec(&v).map_err(io::Error::other)?.len();
            (Frame::Inline(v), b)
        };
        self.push_index_frame(frame, bytes)
    }

    fn push_index_frame(&mut self, frame: Frame, bytes: usize) -> io::Result<()> {
        if self.frames.len() >= MAX_LINEAGE_RECEIPTS {
            return Err(invalid("native lineage work bound exceeded"));
        }
        self.reserve_index(bytes)?;
        self.frames.push(frame);
        Ok(())
    }

    pub fn frames(&self) -> impl Iterator<Item = io::Result<Value>> + '_ {
        self.frames.iter().map(|f| match f {
            Frame::Inline(v) => Ok(v.clone()),
            Frame::Archived(d) => Ok(header(&parse(&self.imported_bytes(d)?)?)),
            Frame::TerminalProof => self
                .terminal_proof
                .as_ref()
                .and_then(|p| p.get("terminal_native_receipt"))
                .map(header)
                .ok_or_else(|| invalid("missing retained inline terminal proof")),
        })
    }

    pub fn contains_fixture(&self) -> io::Result<bool> {
        let mut found = false;
        for f in self.frames() {
            found |= f?["fixture"] == true;
        }
        Ok(found)
    }

    fn imported_bytes(&self, digest: &str) -> io::Result<Vec<u8>> {
        let bytes = self.store.read(&self.source_directory, digest)?;
        if self.blobs.get(digest) != Some(&bytes.len()) {
            return Err(invalid("source lineage length changed"));
        }
        Ok(bytes)
    }

    fn verify_flat_blob(&self, dest: &Path, digest: &str) -> io::Result<()> {
        if self.blobs.get(digest) != Some(&load_flat_blob(dest, digest)?.len()) {
            return Err(invalid("source lineage length changed"));
        }
        Ok(())
    }

    pub fn write_to(&self, destination: &Path) -> io::Result<()> {
        if self.blobs.is_empty() {
            return Ok(());
        }
        let base = destination.join(DIRECTORY);
        fs::create_dir(&base)?;
        for digest in self.blobs.keys() {
            let name = digest_name(digest)?;
            let target = base.join(&name);
            let bytes = if let Some(b) = self.retained.get(digest) {
                b.clone()
            } else {
                let b = self.imported_bytes(digest)?;
                let src = self.source_directory.join(DIRECTORY).join(name);
                if fs::hard_link(&src, &target).is_ok() {
                    self.verify_flat_blob(destination, digest)?;
                    continue;
                }
                b
            };
            fs::write(target, &bytes)?;
            self.verify_flat_blob(destination, digest)?;
        }
        Ok(())
    }

    pub fn write_packed_to(&self, destination: &Path) -> io::Result<()> {
        packs::write_to(self, destination)
    }

    pub fn raw_files(&self) -> io::Result<BTreeMap<String, Vec<u8>>> {
        let total = self
            .blobs
            .values()
            .try_fold(0usize, |acc, &b| acc.checked_add(b))
            .ok_or_else(|| invalid("materialized ancestry byte count overflow"))?;
        if total > MAX_RECEIPT_BYTES {
            return Err(invalid(
                "cooperative source materialization supports at most64 MiB of ancestry blobs; originals remain intact",
            ));
        }
        self.blobs
            .keys()
            .map(|d| {
                let bytes = if let Some(b) = self.retained.get(d) {
                    if sha256(b) != *d {
                        return Err(invalid("retained lineage bytes changed"));
                    }
                    b.clone()
                } else {
                    self.imported_bytes(d)?
                };
                Ok((format!("{DIRECTORY}/{}", digest_name(d)?), bytes))
            })
            .collect()
    }

    pub fn verify_at(&self, source: &Path) -> io::Result<()> {
        let store = packs::Store::open(source)?;
        if !self.store.same_manifest(&store) {
            return Err(invalid("source ancestry manifest changed"));
        }
        self.verify_store(source, &store, false)
    }

    pub fn verify_inherited_copy_at(&self, dest: &Path) -> io::Result<()> {
        self.verify_store(dest, &packs::Store::open(dest)?, false)
    }

    pub fn verify_written_at(&self, dest: &Path) -> io::Result<()> {
        self.verify_store(dest, &packs::Store::open(dest)?, true)
    }

    fn verify_store(&self, dir: &Path, store: &packs::Store, include_retained: bool) -> io::Result<()> {
        for d in self.blobs.keys().filter(|d| include_retained || !self.retained.contains_key(*d)) {
            if self.blobs.get(d) != Some(&store.read(dir, d)?.len()) {
                return Err(invalid("source lineage length changed"));
            }
        }
        Ok(())
    }

    pub fn check_parent(&self, bytes: &[u8]) -> io::Result<String> {
        if bytes.len() > MAX_RECEIPT_BYTES {
            return Err(invalid("seed evidence exceeds64 MiB"));
        }
        let digest = sha256(bytes);
        if self.retained.contains_key(&digest) {
            return Ok(digest);
        }
        if !self.retained.is_empty() {
            return Err(invalid("native lineage already retained its direct parent"));
        }
        if self.frames.len() >= MAX_LINEAGE_RECEIPTS {
            return Err(invalid("native lineage work bound exceeded"));
        }
        if self.index_bytes.checked_add(384).is_none_or(|n| n > MAX_LINEAGE_INDEX_BYTES) {
            return Err(invalid("native lineage reference index exceeds64 MiB"));
        }
        Ok(digest)
    }

    pub fn retain_parent(&mut self, bytes: Vec<u8>) -> io::Result<String> {
        let digest = self.check_parent(&bytes)?;
        if self.retained.contains_key(&digest) {
            return Ok(digest);
        }
        self.reserve_index(384)?;
        self.blobs.insert(digest.clone(), bytes.len());
        self.retained.insert(digest.clone(), bytes);
        Ok(digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Tree(PathBuf);
    impl Tree {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "alife-lineage-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn store(&self, bytes: &[u8]) -> String {
            let d = sha256(bytes);
            let dir = self.0.join(DIRECTORY);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(format!("{d}.json")), bytes).unwrap();
            d
        }
    }
    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn reference(name: &str, digest: &str, seed: u64) -> Value {
        json!({"complete":true,"mode":"native_cpu_fresh_cohort","backend":"native-cpu","receipt_filename":"cpu-cycle.json",
            "objective_state_reset":false,"biological_objective_version":2,"critic_objective_version":1,"seed":seed,
            "seed_provenance":{"source_sha256":{name:digest,"trained.alife-foundation":"asset","actor-checkpoint.json":"actor","value-checkpoint.json":"value"},"native_source_receipt_ref":digest}})
    }
    #[test]
    fn references_cannot_select_another_parent_or_hide_corruption() {
        let tree = Tree::new();
        let digest = tree.store(br#"{"seed":7}"#);
        let root = reference("cycle.json", &digest, 8);
        assert!(Lineage::load(&root, &tree.0).is_ok());
        let mut wrong = root.clone();
        wrong["seed_provenance"]["native_source_receipt_ref"] = json!("other");
        assert!(Lineage::load(&wrong, &tree.0).is_err());
        let path = tree.0.join(DIRECTORY).join(format!("{digest}.json"));
        assert_eq!(sha256_file(&path).unwrap(), digest);
        fs::write(&path, b"{}").unwrap();
        assert!(Lineage::load(&root, &tree.0).is_err());
        fs::remove_file(&path).unwrap();
        assert_eq!(sha256_file(path).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(Lineage::load(&root, &tree.0).is_err());
        assert!(Lineage::load(&reference("cycle.json", "../outside", 8), &tree.0).is_err());
    }
}
