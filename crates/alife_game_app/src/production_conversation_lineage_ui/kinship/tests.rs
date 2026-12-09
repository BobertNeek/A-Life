use super::*;

fn member(id: u64, genome: u64, born: u64, parents: &[u64]) -> Member {
    Member {
        id,
        genome,
        born,
        parents: parents.to_vec(),
        founder: parents.is_empty(),
        alive: true,
        name: format!("Individual {id}"),
    }
}
pub(super) fn family() -> Album {
    Album::new(
        [
            member(1, 101, 0, &[]),
            Member {
                alive: false,
                ..member(2, 102, 0, &[])
            },
            member(3, 103, 12, &[101, 102]),
            member(4, 104, 13, &[101, 102]),
            member(5, 105, 14, &[101, 102]),
            member(6, 106, 15, &[101, 102]),
            member(7, 107, 6, &[]),
            member(8, 108, 22, &[103, 107]),
        ],
        Some(3),
    )
    .unwrap()
}

#[test]
fn unambiguous_recorded_genomes_link_parents_and_children_in_birth_order() {
    let mut a = family();
    assert_eq!(a.parent(&a.members[&3], 101), Relative::Individual(1));
    assert_eq!(a.parent(&a.members[&3], 102), Relative::Individual(2));
    assert!(!a.members[&2].alive);
    assert_eq!(a.children(), [8]);
    a.visit(1);
    assert_eq!(a.children(), [3, 4, 5, 6]);
    a.activate(Control::Later);
    assert_eq!(a.page, 1);
    a.activate(Control::Later);
    assert_eq!(a.page, 1);
    a.visit(6);
    assert_eq!(a.page, 0);
    a.activate(Control::Back);
    assert_eq!(a.focus, 1);
    a.activate(Control::Back);
    assert_eq!(a.focus, 3);
}

#[test]
fn missing_future_and_shared_genomes_never_identify_a_parent() {
    let mut a = Album::new(
        [
            member(1, 90, 0, &[]),
            member(2, 90, 0, &[]),
            member(3, 92, 5, &[90, 91]),
            member(4, 91, 6, &[]),
            member(7, 93, 8, &[91, 94]),
        ],
        Some(3),
    )
    .unwrap();
    let child = &a.members[&3];
    assert_eq!(a.parent(child, 90), Relative::Unresolved(90));
    assert_eq!(a.parent(child, 91), Relative::Unresolved(91));
    assert_eq!(a.parent(&a.members[&7], 94), Relative::Unresolved(94));
    a.visit(1);
    assert!(a.children().is_empty());
    assert!(Album::new([member(1, 42, 0, &[])], Some(99)).is_none());
    assert!(Album::new([], None).is_none());
}
