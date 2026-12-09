//! CPU orchestration evidence only; these fixtures do not execute GPU arithmetic.
use std::cell::RefCell;

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Failure {
    Backup,
    Prepare,
    ActorBeforeSubmit,
    ActorAfterSubmit,
    Restore,
}

struct Host {
    operations: RefCell<Vec<&'static str>>,
    // Two coordinates in each of the five value-head planes, with literal bits.
    value: RefCell<[u32; 10]>,
    actor: [u32; 6],
    actor_age: u32,
    ready: bool,
    failure: Option<Failure>,
}

impl Host {
    fn new(failure: Option<Failure>) -> Self {
        Self {
            operations: RefCell::new(Vec::new()),
            value: RefCell::new([
                1.0_f32.to_bits(),
                (-0.0_f32).to_bits(),
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
            ]),
            actor: [10, 11, 12, 13, 14, 15],
            actor_age: 17,
            ready: true,
            failure,
        }
    }

    fn apply(&mut self, enabled: bool) -> Result<u32, TrainingError> {
        apply_ppo_batch_update(
            self,
            enabled,
            |host| {
                host.operations.borrow_mut().push("backup");
                if host.failure == Some(Failure::Backup) {
                    return Err(TrainingError::GpuSubmission);
                }
                Ok(*host.value.borrow())
            },
            |host, enabled| {
                host.operations.borrow_mut().push("prepare");
                if host.failure == Some(Failure::Prepare) {
                    return Err(invalid());
                }
                let dispatch = value_update_dispatch_enabled(host.ready, enabled)?;
                if dispatch {
                    host.operations.borrow_mut().push("value_dispatch");
                }
                // A dispatched zero-coefficient GPU kernel still returns before
                // writing. Model that separately from whether it was dispatched.
                Ok(dispatch && enabled)
            },
            |host, dispatch| {
                host.operations.borrow_mut().push("actor");
                if host.failure == Some(Failure::ActorBeforeSubmit) {
                    return Err(invalid());
                }
                if dispatch {
                    for word in &mut host.value.borrow_mut()[..6] {
                        *word ^= 1;
                    }
                }
                for word in &mut host.actor {
                    *word ^= 1;
                }
                if matches!(
                    host.failure,
                    Some(Failure::ActorAfterSubmit | Failure::Restore)
                ) {
                    return Err(TrainingError::MalformedReadback);
                }
                host.actor_age += 1;
                Ok(host.actor_age)
            },
            |host, backup| {
                host.operations.borrow_mut().push("restore");
                if host.failure == Some(Failure::Restore) {
                    return Err(TrainingError::GpuSubmission);
                }
                *host.value.borrow_mut() = backup;
                Ok(())
            },
        )
    }
}

#[test]
fn positive_value_update_retains_backup_apply_and_actor_failure_restore_order() {
    let mut host = Host::new(None);
    let value = *host.value.borrow();
    assert_eq!(host.apply(true).unwrap(), 18);
    assert_eq!(
        *host.operations.borrow(),
        ["backup", "prepare", "value_dispatch", "actor"]
    );
    assert_ne!(host.value.borrow()[..6], value[..6]);
    assert_eq!(host.value.borrow()[6..], value[6..]);
    for failure in [Failure::ActorBeforeSubmit, Failure::ActorAfterSubmit] {
        let mut host = Host::new(Some(failure));
        let value = *host.value.borrow();
        let actor = host.actor;
        assert!(host.apply(true).is_err());
        assert_eq!(
            *host.operations.borrow(),
            ["backup", "prepare", "value_dispatch", "actor", "restore"]
        );
        assert_eq!(*host.value.borrow(), value);
        assert_eq!(host.actor_age, 17);
        assert_eq!(
            host.actor == actor,
            failure == Failure::ActorBeforeSubmit,
            "the helper restores value only; it does not add actor rollback"
        );
    }
}
