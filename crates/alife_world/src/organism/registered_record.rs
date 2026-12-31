//! Registry-owned record whose validation proof invalidates on any `&mut` access.

use std::{
    ops::{Deref, DerefMut},
    sync::OnceLock,
};

use super::WorldOrganismRecord;

#[derive(Debug, Clone)]
pub(super) struct RegisteredRecord {
    record: WorldOrganismRecord,
    validated: OnceLock<()>,
}

impl RegisteredRecord {
    pub(super) fn new(record: WorldOrganismRecord) -> Self {
        Self { record, validated: OnceLock::new() }
    }
    pub(super) fn validate_contract(&self) -> alife_core::ContractResult<()> {
        if self.validated.get().is_none() {
            self.record.validate_contract()?;
            let _ = self.validated.set(());
        }
        Ok(())
    }
    pub(super) fn into_inner(self) -> WorldOrganismRecord {
        self.record
    }
}

impl Deref for RegisteredRecord {
    type Target = WorldOrganismRecord;
    fn deref(&self) -> &Self::Target {
        &self.record
    }
}

impl DerefMut for RegisteredRecord {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.validated.take();
        &mut self.record
    }
}
