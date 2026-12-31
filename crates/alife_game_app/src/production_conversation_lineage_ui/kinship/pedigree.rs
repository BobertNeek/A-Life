//! Scalar identity snapshot. Never clone an organism's genome or touch its biology.
use super::Control;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const PAGE: usize = 3;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct TraitBand {
    pub(super) mean: f32,
    pub(super) min: f32,
    pub(super) max: f32,
}
impl TraitBand {
    pub(super) fn from_samples(samples: impl IntoIterator<Item = f32>) -> Option<Self> {
        let (mut n, mut sum, mut min, mut max) = (0usize, 0.0f32, f32::INFINITY, f32::NEG_INFINITY);
        for v in samples.into_iter().filter(|v| v.is_finite()) {
            n += 1;
            sum += v;
            min = min.min(v);
            max = max.max(v);
        }
        (n > 0).then(|| Self { mean: sum / n as f32, min, max })
    }
    pub(super) fn format_band(band: Option<Self>) -> String {
        band.map_or_else(|| "—".into(), |b| format!("{:.2} ({:.2}–{:.2})", b.mean, b.min, b.max))
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ColonyChronicle {
    pub(super) living: usize,
    pub(super) deceased: usize,
    pub(super) eggs: usize,
    pub(super) memorials: usize,
    pub(super) ordinary_births: usize,
    pub(super) max_generation: u32,
    pub(super) n512_living: usize,
    pub(super) n2048_living: usize,
    pub(super) distinct_coats: usize,
    pub(super) adult_maned_males: usize,
    pub(super) temperature_tolerance: Option<TraitBand>,
    pub(super) reproductive_threshold: Option<TraitBand>,
    pub(super) metabolic_efficiency: Option<TraitBand>,
}
impl ColonyChronicle {
    pub(super) fn from_runtime(runtime: &crate::GpuLiveBrainRuntime, album: &Album) -> Self {
        let world = runtime.world();
        let (mut living, mut deceased, mut ordinary_births, mut n512_living, mut n2048_living, mut adult_maned_males) =
            (0, 0, 0, 0, 0, 0);
        let (mut coats, mut temps, mut repros, mut metas) = (BTreeSet::new(), Vec::new(), Vec::new(), Vec::new());
        for r in world.organism_registry().iter() {
            let g = r.genome();
            if g.provenance.ordinary_birth {
                ordinary_births += 1;
            }
            if r.lifecycle().is_alive() {
                living += 1;
                match crate::production_voxel_renderer::ui_kit::tier_badge(g.foundation.brain_class_id) {
                    "N2048" => n2048_living += 1,
                    "N512" => n512_living += 1,
                    _ => {}
                }
                let p = r.phenotype();
                temps.push(p.body.temperature_tolerance);
                repros.push(p.chemistry.reproductive_threshold);
                metas.push(p.body.metabolic_efficiency);
                if let Some(app) = r.birth_appearance() {
                    coats.insert(app.palette_family);
                    if crate::founder_promotion::adult(r) && app.sex() == alife_world::AppearanceSex::Male {
                        adult_maned_males += 1;
                    }
                }
            } else {
                deceased += 1;
            }
        }
        let archived_extra = album.members.values().filter(|m| !m.alive).count().saturating_sub(deceased);
        let (eggs, memorials) = world.island_dressing_state().map_or((0, 0), |d| (d.eggs.len(), d.memorials.len()));
        Self {
            living,
            deceased: deceased + archived_extra,
            eggs,
            memorials,
            ordinary_births,
            max_generation: album.max_generation(),
            n512_living,
            n2048_living,
            distinct_coats: coats.len(),
            adult_maned_males,
            temperature_tolerance: TraitBand::from_samples(temps),
            reproductive_threshold: TraitBand::from_samples(repros),
            metabolic_efficiency: TraitBand::from_samples(metas),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PromotionEligibility {
    Eligible,
    Immature,
    UnsupportedTier,
    NoRetainedCheckpoint,
}
impl PromotionEligibility {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Eligible => "Eligible to promote",
            Self::Immature => "Juvenile · adult required",
            Self::UnsupportedTier => "Unsupported tier",
            Self::NoRetainedCheckpoint => "No retained checkpoint",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Member {
    pub(super) id: u64,
    pub(super) genome: u64,
    pub(super) parents: Vec<u64>,
    pub(super) founder: bool,
    pub(super) born: u64,
    pub(super) alive: bool,
    pub(super) name: String,
    pub(super) brain_tier: &'static str,
    pub(super) promotion: PromotionEligibility,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Relative {
    Individual(u64),
    Unresolved(u64),
}

pub(super) struct Album {
    pub(super) members: BTreeMap<u64, Member>,
    carriers: BTreeMap<u64, Vec<u64>>,
    pub(super) focus: u64,
    pub(super) history: Vec<(u64, usize)>,
    pub(super) page: usize,
}
impl Album {
    pub(super) fn living_members(rt: &crate::GpuLiveBrainRuntime) -> Vec<Member> {
        let world = rt.world();
        world
            .organism_registry()
            .iter()
            .map(|r| {
                let (g, id) = (r.genome(), r.world_entity_id());
                let cid = g.foundation.brain_class_id;
                let promotion = if !crate::founder_promotion::supported_capacity_class_id(cid) {
                    PromotionEligibility::UnsupportedTier
                } else if !crate::founder_promotion::adult(r) {
                    PromotionEligibility::Immature
                } else if r.lifecycle().is_alive()
                    || rt
                        .archive_retirement_receipt(r.organism_id())
                        .is_some_and(|rc| rc.learned_checkpoint_digest.is_some())
                {
                    PromotionEligibility::Eligible
                } else {
                    PromotionEligibility::NoRetainedCheckpoint
                };
                Member {
                    id: id.raw(),
                    genome: g.id.raw(),
                    parents: g.parent_genome_ids.iter().map(|p| p.raw()).collect(),
                    founder: g.parent_genome_ids.is_empty() && !g.provenance.ordinary_birth,
                    born: r.birth_tick().raw(),
                    alive: r.lifecycle().is_alive(),
                    name: world.entity(id).map_or_else(|| format!("Individual {}", id.raw()), |o| o.label.clone()),
                    brain_tier: crate::production_voxel_renderer::ui_kit::tier_badge(cid),
                    promotion,
                }
            })
            .collect()
    }
    /// The island records a stone for every death, even without a retained
    /// mind. Only an eligible checkpoint can become a breed selection.
    pub(super) fn add_memorials(
        rt: &crate::GpuLiveBrainRuntime,
        members: &mut Vec<Member>,
        archived: &mut BTreeMap<u64, super::ArchivedSelection>,
    ) {
        let world = rt.world();
        let Some(island) = world.island_dressing_state() else { return };
        let Some((library, run)) = rt.player_lineage_archive() else { return };
        let mut eligible = None;
        for &raw in &island.memorials {
            let id = alife_core::OrganismId(raw);
            if world.organism_registry().get(id).is_some() {
                continue;
            }
            let link = island.memorial_archives.get(&raw);
            let digest = match link {
                Some(m) => m.life_manifest_digest,
                None => {
                    // Older stones have only an ID. Never guess between histories.
                    let Ok(Some(digest)) = library.unique_life_for(run, id) else { continue };
                    digest
                }
            };
            let Ok(manifest) = library.load_manifest(digest) else { continue };
            let Some(life) = &manifest.life else { continue };
            if manifest.genetic.organism_id != id
                || life.death_tick > world.tick()
                || link.is_some_and(|m| m.death_tick != life.death_tick)
            {
                continue;
            }
            let Some(previous) = manifest.previous_manifest_digest else { continue };
            let Ok(birth) = library.load_manifest(previous) else { continue };
            if birth.life.is_some() || birth.genetic != manifest.genetic {
                continue;
            }
            let Ok(genome) = library.load_brain_genome(&manifest) else { continue };
            let Some(stone) = world.entity_id(&format!("memorial-{raw}")) else { continue };
            let key = stone.raw();
            let can_promote = matches!(life.checkpoint, alife_core::ArchiveCheckpointDisposition::Stored(_))
                && eligible
                    .get_or_insert_with(|| crate::founder_promotion::archived(rt))
                    .iter()
                    .any(|m| m.organism == id && m.digest == digest);
            let promotion = if can_promote {
                archived.insert(key, (id, digest));
                PromotionEligibility::Eligible
            } else {
                PromotionEligibility::NoRetainedCheckpoint
            };
            members.push(Member {
                id: key,
                genome: genome.id.raw(),
                parents: genome.parent_genome_ids.iter().map(|id| id.raw()).collect(),
                founder: genome.parent_genome_ids.is_empty(),
                born: manifest.genetic.birth_tick.raw(),
                alive: false,
                name: link.map_or_else(|| format!("Archived {raw}"), |m| m.name.clone()),
                brain_tier: crate::production_voxel_renderer::ui_kit::tier_badge(genome.brain_class_id),
                promotion,
            });
        }
    }

    pub(super) fn new(members: impl IntoIterator<Item = Member>, selected: Option<u64>) -> Option<Self> {
        let members: BTreeMap<_, _> = members.into_iter().map(|m| (m.id, m)).collect();
        let focus = match selected {
            Some(id) if members.contains_key(&id) => id,
            Some(_) => return None,
            None => *members.keys().next()?,
        };
        let mut carriers: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for m in members.values() {
            carriers.entry(m.genome).or_default().push(m.id);
        }
        Some(Self { members, carriers, focus, history: Vec::new(), page: 0 })
    }
    pub(super) fn parent(&self, child: &Member, genome: u64) -> Relative {
        let mut cands = self
            .carriers
            .get(&genome)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&id| id != child.id && self.members[&id].born < child.born);
        match (cands.next(), cands.next()) {
            (Some(id), None) => Relative::Individual(id),
            _ => Relative::Unresolved(genome),
        }
    }
    pub(super) fn children(&self) -> Vec<u64> {
        let me = &self.members[&self.focus];
        let mut kids: Vec<_> = self
            .members
            .values()
            .filter(|c| c.parents.contains(&me.genome) && self.parent(c, me.genome) == Relative::Individual(me.id))
            .map(|m| (m.born, m.id))
            .collect();
        kids.sort_unstable();
        kids.into_iter().map(|(_, id)| id).collect()
    }
    pub(super) fn generation_of(&self, id: u64) -> u32 {
        fn depth(a: &Album, id: u64, vis: &mut BTreeSet<u64>, memo: &mut BTreeMap<u64, u32>) -> u32 {
            if let Some(&c) = memo.get(&id) {
                return c;
            }
            if !vis.insert(id) {
                return 1;
            }
            let pmax = a.members.get(&id).and_then(|m| {
                m.parents
                    .iter()
                    .filter_map(|&g| match a.parent(m, g) {
                        Relative::Individual(pid) => Some(depth(a, pid, vis, memo)),
                        Relative::Unresolved(_) => None,
                    })
                    .max()
            });
            vis.remove(&id);
            let gen = pmax.map_or(1, |p| p.saturating_add(1));
            memo.insert(id, gen);
            gen
        }
        depth(self, id, &mut BTreeSet::new(), &mut BTreeMap::new())
    }
    pub(super) fn max_generation(&self) -> u32 {
        self.members.keys().map(|&id| self.generation_of(id)).max().unwrap_or(0)
    }
    pub(super) fn visit(&mut self, id: u64) {
        if id == self.focus || !self.members.contains_key(&id) {
            return;
        }
        if self.history.last().is_some_and(|&(previous, _)| previous == id) {
            self.back();
            return;
        }
        if self.history.len() == 32 {
            self.history.remove(0);
        }
        let previous = self.focus;
        self.history.push((previous, self.page));
        self.focus = id;
        // When going up the tree, keep the child we came from in view.
        self.page = self.children().iter().position(|&child| child == previous).map_or(0, |i| i / PAGE);
    }
    fn back(&mut self) {
        if let Some((id, page)) = self.history.pop() {
            self.focus = id;
            self.page = page;
        }
    }
    pub(super) fn activate(&mut self, action: Control) -> bool {
        let before = (self.focus, self.page);
        match action {
            Control::Visit(id) => self.visit(id),
            Control::Back => self.back(),
            Control::Earlier => self.page = self.page.saturating_sub(1),
            Control::Later => self.page = (self.page + 1).min(self.children().len().saturating_sub(1) / PAGE),
            _ => {}
        }
        before != (self.focus, self.page)
    }
}
