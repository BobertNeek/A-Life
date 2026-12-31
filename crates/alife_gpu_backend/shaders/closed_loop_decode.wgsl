const ACTIVE_DISPATCH_ROW_WORDS:u32 = 332u;
const INVALID_LOGIT_BITS:u32 = 0x7fc00001u;
const DECODER_SCHEMA_VERSION:u32 = 1u;
const SELECTOR_DIAGNOSTIC_RECORD_WORDS:u32 = 29u;
const FACTORIZED_MOTOR_CHANNEL_SLOT_COUNT:u32 = 6u;
const ACTION_KIND_IDLE:u32 = 0u;
const ACTION_KIND_HOLD:u32 = 1u;
const ACTION_KIND_REST:u32 = 2u;
const ACTION_KIND_INSPECT:u32 = 3u;
const ACTION_KIND_MOVE:u32 = 4u;
const ACTION_KIND_INTERACT:u32 = 5u;
const ACTION_KIND_VOCALIZE:u32 = 6u;
const ACTION_KIND_WRITE:u32 = 7u;
const ACTION_KIND_GESTURE:u32 = 8u;
const ACTION_KIND_LOOK:u32 = 9u;

fn find_decoder_family(decoder:GpuDecoderPlanRecord, family_raw:u32) -> GpuDecoderFamilyRecord {
  for (var index=0u; index<decoder.family_count; index++) {
    let family = load_decoder_family(decoder.family_offset + index * 8u);
    if (family.family_raw == family_raw) { return family; }
  }
  return GpuDecoderFamilyRecord(0xffffffffu,0u,0u,0u,0u,0u,0u,0u);
}

fn finite_decode(value:f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

fn span_within(start:u32, count:u32, limit:u32) -> bool {
  return start <= limit && count <= limit - start;
}

fn innate_family_contribution(
    header:GpuPerceptionHeader,
    candidate_record:GpuCandidateRecord,
    family:GpuDecoderFamilyRecord
) -> f32 {
  let mask = family.reserved0 & 0x1ffu;
  let gain = bitcast<f32>(family.reserved1);
  if (mask == 0u || gain == 0.0) { return 0.0; }
  // Targetless NO_POSTURE is the neutral Posture choice; emergency drives must
  // not penalize it below Rest.
  let bearing_sin = bitcast<f32>(frame_payload_words[candidate_record.feature_offset]);
  let bearing_cos = bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 1u]);
  if (family.family_raw == 7u
      && bearing_sin == 0.0
      && bearing_cos == 0.0
      && bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 21u]) == 1.0
      && bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 22u]) == 0.0
      && bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 23u]) == 1.0) {
    return 0.0;
  }
  let cue_code = (family.reserved0 >> 16u) & 0xffu;
  let contact = bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 18u]);
  let noncontact_avoid = family.family_raw == 4u && cue_code == 16u
    && (family.reserved0 & 0x02000000u) != 0u
    && (family.reserved0 & 0x01000000u) == 0u
    && contact == 0.0;
  // Non-contact Avoid responds to fear/pain threats only, never bare ambient
  // temperature stress (e.g. fleeing a safe hearth when cold).
  let effective_mask = select(mask, mask & 0x0cu, noncontact_avoid);
  var urgency = 0.0;
  for (var lane=0u; lane<9u; lane++) {
    if ((effective_mask & (1u << lane)) != 0u) {
      urgency = max(urgency, bitcast<f32>(frame_payload_words[header.sensory_offset + 55u + lane]));
    }
  }
  var cue = 1.0;
  if (cue_code != 0u) {
    let noncontact_bearing = (1.0 - contact) * clamp(abs(bearing_sin) + abs(bearing_cos), 0.0, 1.0);
    var signal = 0.0;
    if (cue_code == 25u) {
      let chem = bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 15u]);
      var valence_scale = 0.75;
      if (chem < -0.2) {
        valence_scale = 0.0;
      } else if (chem > 0.2) {
        valence_scale = 1.0;
      }
      let scaled_bearing = noncontact_bearing * valence_scale;
      signal = select(scaled_bearing, -scaled_bearing, (family.reserved0 & 0x02000000u) != 0u);
    } else {
      let feature = bitcast<f32>(frame_payload_words[candidate_record.feature_offset + cue_code - 1u]);
      let inverted = (family.reserved0 & 0x02000000u) != 0u;
      signal = select(feature, -feature, inverted);
    }
    // Bound contact chemistry keeps its original meaning. Before contact,
    // fear/pain urgency can instead withdraw from actually observed geometry.
    if (noncontact_avoid) {
      signal = clamp(abs(bearing_sin) + abs(bearing_cos), 0.0, 1.0);
    }
    cue = clamp((signal - 0.4) / 0.6, 0.0, 1.0);
  }
  var reach = 1.0;
  if ((family.reserved0 & 0x01000000u) != 0u) {
    let distance = bitcast<f32>(frame_payload_words[candidate_record.feature_offset + 2u]);
    reach = clamp((0.15625 - distance) / 0.10, 0.0, 1.0);
  }
  return max(0.0, urgency - 0.55) * gain * cue * reach;
}

@compute @workgroup_size(32)
fn decode_candidates(@builtin(global_invocation_id) gid:vec3<u32>) {
  let header = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  if (!activity_contract_prevalidated(header)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  let direct_weight_banks = load_weight_bank_pair_direct(brain);
  let weight_bases = direct_weight_banks.active_bases;
  let candidate = gid.x;
  if (candidate >= header.candidate_count) { return; }
  let candidate_record = load_candidate(header.candidate_offset + candidate * 8u);
  let decoder = load_decoder_plan(brain.decoder_plan_offset);
  let frame_word_count = arrayLength(&frame_payload_words);
  var valid = decoder.schema_version == DECODER_SCHEMA_VERSION
    && decoder.feature_count == 24u
    && decoder.flattened_input_lane_count >= decoder.feature_count
    && decoder.flattened_input_lane_count <= 64u
    && decoder.family_offset == brain.decoder_family_offset
    && decoder.family_count == 8u
    && span_within(decoder.motor_start, decoder.motor_width, brain.neuron_count)
    && brain.recurrent_synapse_count <= brain.synapse_count
    && span_within(
      brain.recurrent_synapse_count,
      decoder.decoder_synapse_count,
      brain.synapse_count
    )
    && candidate_record.candidate_index == candidate
    && span_within(candidate_record.feature_offset, 24u, frame_word_count);
  var family = GpuDecoderFamilyRecord(0xffffffffu,0u,0u,0u,0u,0u,0u,0u);
  if (valid) { family = find_decoder_family(decoder, candidate_record.family); }
  valid = valid && family.family_raw == candidate_record.family
    && family.weight_index_count == family.decoder_synapse_count
    && (family.reserved0 & 0xfc00fe00u) == 0u
    && ((family.reserved0 >> 16u) & 0xffu) <= decoder.feature_count + 1u
    && (((family.reserved0 >> 16u) & 0xffu) != 25u
      || (family.family_raw == 3u && (family.reserved0 & 0x03000000u) == 0u))
    && finite_decode(bitcast<f32>(family.reserved1))
    && family.decoder_synapse_start >= brain.recurrent_synapse_count
    && span_within(family.decoder_synapse_start, family.decoder_synapse_count, brain.synapse_count)
    && family.weight_index_start >= brain.decoder_weight_indices_offset
    && family.weight_index_count <= 0x3fffffffu
    && decoder.decoder_synapse_count <= 0x3fffffffu
    && span_within(
      family.weight_index_start - brain.decoder_weight_indices_offset,
      family.weight_index_count * 4u,
      decoder.decoder_synapse_count * 4u
    );
  let final_side = atomicLoad(&mutable_state_words[brain.diagnostic_offset + 3u]);
  valid = valid && final_side <= 1u;
  let activation_offset = select(brain.activation_a_offset, brain.activation_b_offset, final_side == 1u);
  var logit = bitcast<f32>(family.bias_bits);
  if (valid) {
    logit += innate_family_contribution(header, candidate_record, family);
    valid = finite_decode(logit);
  }
  var diagnostic_requested = false;
  var diagnostic_base = 0u;
  var diagnostic_synapse_count = 0u;
  if (header.reserved != 0u) {
    let request_count = frame_payload_words[header.reserved];
    valid = valid && request_count > 0u && request_count <= 8u;
    for (var request = 0u; request < request_count && valid; request++) {
      let request_base = header.reserved + 1u + request * 3u;
      if (frame_payload_words[request_base] == candidate) {
        diagnostic_requested = true;
        diagnostic_base = header.reserved + frame_payload_words[request_base + 1u];
        diagnostic_synapse_count = frame_payload_words[request_base + 2u];
      }
    }
    valid = valid && (!diagnostic_requested || diagnostic_synapse_count == family.weight_index_count);
  }
  for (var index=0u; index<family.weight_index_count && valid; index++) {
    let map = load_decoder_weight_index(family.weight_index_start + index * 4u);
    valid = map.reserved0 == 0u
      && map.input_lane < decoder.feature_count
      && map.motor_index < decoder.motor_width
      && map.global_synapse_id == family.decoder_synapse_start + index
      && map.global_synapse_id >= brain.recurrent_synapse_count
      && map.global_synapse_id < brain.synapse_count;
    if (valid) {
      let motor = load_state_f32(activation_offset + decoder.motor_start + map.motor_index);
      let feature = bitcast<f32>(frame_payload_words[candidate_record.feature_offset + map.input_lane]);
      let genetic = bitcast<f32>(immutable_weight_words[brain.genetic_weight_offset + map.global_synapse_id]);
      let alpha = bitcast<f32>(immutable_weight_words[brain.alpha_offset + map.global_synapse_id]);
      let lifetime = load_state_f32(weight_bases.lifetime + map.global_synapse_id);
      let fast = load_state_f32(weight_bases.fast + map.global_synapse_id);
      let effective = genetic + lifetime + alpha * fast;
      let contribution = motor * feature * effective;
      logit += contribution;
      if (diagnostic_requested) {
        let receipt_base = diagnostic_base + index * SELECTOR_DIAGNOSTIC_RECORD_WORDS;
        frame_payload_words[receipt_base] = candidate;
        frame_payload_words[receipt_base + 1u] = index;
        frame_payload_words[receipt_base + 2u] = map.global_synapse_id;
        frame_payload_words[receipt_base + 3u] = map.input_lane;
        frame_payload_words[receipt_base + 4u] = map.motor_index;
        frame_payload_words[receipt_base + 5u] = bitcast<u32>(motor);
        frame_payload_words[receipt_base + 6u] = bitcast<u32>(feature);
        frame_payload_words[receipt_base + 7u] = bitcast<u32>(genetic);
        frame_payload_words[receipt_base + 8u] = bitcast<u32>(lifetime);
        frame_payload_words[receipt_base + 9u] = bitcast<u32>(alpha);
        frame_payload_words[receipt_base + 10u] = bitcast<u32>(fast);
        frame_payload_words[receipt_base + 11u] = bitcast<u32>(effective);
        frame_payload_words[receipt_base + 12u] = bitcast<u32>(contribution);
        frame_payload_words[receipt_base + 13u] = bitcast<u32>(logit);
        frame_payload_words[receipt_base + 14u] = final_side;
        frame_payload_words[receipt_base + 15u] = activation_offset;
        frame_payload_words[receipt_base + 16u] = decoder.motor_start;
        frame_payload_words[receipt_base + 17u] = candidate_record.feature_offset;
        frame_payload_words[receipt_base + 18u] = brain.decoder_plan_offset;
        frame_payload_words[receipt_base + 19u] = family.decoder_synapse_start;
        frame_payload_words[receipt_base + 20u] = family.decoder_synapse_count;
        frame_payload_words[receipt_base + 21u] = family.weight_index_start;
        frame_payload_words[receipt_base + 22u] = family.weight_index_count;
        frame_payload_words[receipt_base + 23u] = brain.genetic_weight_offset;
        frame_payload_words[receipt_base + 24u] = brain.alpha_offset;
        frame_payload_words[receipt_base + 25u] = weight_bases.lifetime;
        frame_payload_words[receipt_base + 26u] = weight_bases.fast;
        frame_payload_words[receipt_base + 27u] = family.family_raw;
        frame_payload_words[receipt_base + 28u] = brain.decoder_family_offset;
      }
      valid = finite_decode(logit);
    }
  }
  if (!valid || !finite_decode(logit)) {
    store_state_u32(brain.candidate_logit_offset + candidate, INVALID_LOGIT_BITS);
    atomicAdd(&mutable_state_words[brain.diagnostic_offset + 2u], 1u);
    return;
  }
  store_state_f32(brain.candidate_logit_offset + candidate, logit);
}

// Game-only bounded exploration, not the fixed-temperature PPO sampler.
// Provisional absolute logit units deliberately preserve strong preferences:
// each perturbation is within [-1, 1], so a gap > 2 cannot be overturned.
const GAME_EXPLORATION_MAX_SCALE:f32 = 0.5;
const GAME_EXPLORATION_NOISE_LIMIT:f32 = 2.0;
const GAME_EXPLORATION_CRITICAL_NEED:f32 = 0.65;
const GAME_EXPLORATION_LEARNING_HEADER_OFFSET:u32 = 272u;
const GAME_EXPLORATION_COGNITIVE_LANE_END:u32 = 54u;
const GAME_EXPLORATION_GAP_LANE:u32 = 50u;

struct GpuGameExplorationState {
  organism_id:vec2<u32>, tick:vec2<u32>,
  novelty:f32, curiosity:f32, urgency:f32,
}

fn game_exploration_enabled(header:GpuPerceptionHeader) -> bool {
  // The feature-composed training shader replaces this single checked hook.
  return true;
}

fn game_exploration_unit(value:f32) -> bool {
  return finite_decode(value) && value >= 0.0 && value <= 1.0;
}

fn game_exploration_mix(input:u32) -> u32 {
  var value = input;
  value = (value ^ (value >> 16u)) * 0x7feb352du;
  value = (value ^ (value >> 15u)) * 0x846ca68bu;
  return value ^ (value >> 16u);
}

fn game_exploration_noise(state:GpuGameExplorationState, identity:vec4<u32>) -> f32 {
  // Durable logical identity only. Slots, packed offsets, dispatch generation,
  // request order, and retry count must never enter this counter-based draw.
  var value = 0x6d2b79f5u;
  value = game_exploration_mix(value ^ state.organism_id.x);
  value = game_exploration_mix(value ^ state.organism_id.y);
  value = game_exploration_mix(value ^ state.tick.x);
  value = game_exploration_mix(value ^ state.tick.y);
  value = game_exploration_mix(value ^ identity.x);
  value = game_exploration_mix(value ^ identity.y);
  value = game_exploration_mix(value ^ identity.z);
  value = game_exploration_mix(value ^ identity.w);
  // 23-bit midpoints are strictly inside (0,1), including in f32.
  let uniform = (f32(value >> 9u) + 0.5) / 8388608.0;
  return GAME_EXPLORATION_NOISE_LIMIT * (2.0 * uniform - 1.0);
}

fn game_exploration_state(header:GpuPerceptionHeader, row_base:u32) -> GpuGameExplorationState {
  let learning = load_learning_header(row_base + GAME_EXPLORATION_LEARNING_HEADER_OFFSET);
  // Host validates these exact pending-template bytes before dispatch. Reuse
  // their durable organism identity; no new organism/RNG state or readback is added.
  let pending = learning.outcome_offset;
  let owner = vec2<u32>(frame_payload_words[pending + 12u], frame_payload_words[pending + 13u]);
  let novelty = bitcast<f32>(frame_payload_words[header.sensory_offset + 41u]);
  let hunger = bitcast<f32>(frame_payload_words[header.sensory_offset + 55u]);
  let fatigue = bitcast<f32>(frame_payload_words[header.sensory_offset + 56u]);
  let fear = bitcast<f32>(frame_payload_words[header.sensory_offset + 57u]);
  let pain = bitcast<f32>(frame_payload_words[header.sensory_offset + 58u]);
  let curiosity = bitcast<f32>(frame_payload_words[header.sensory_offset + 60u]);
  let temperature_stress = bitcast<f32>(frame_payload_words[header.sensory_offset + 62u]);
  let critical_need = clamp(
    (max(hunger, max(fatigue, temperature_stress)) - GAME_EXPLORATION_CRITICAL_NEED)
      / (1.0 - GAME_EXPLORATION_CRITICAL_NEED), 0.0, 1.0);
  return GpuGameExplorationState(owner, vec2<u32>(header.tick_lo, header.tick_hi),
    novelty, curiosity, max(max(fear, pain), critical_need));
}

fn game_exploration_state_valid(header:GpuPerceptionHeader, row_base:u32) -> bool {
  let learning = load_learning_header(row_base + GAME_EXPLORATION_LEARNING_HEADER_OFFSET);
  let count = arrayLength(&frame_payload_words);
  if (!span_within(learning.outcome_offset, 36u + header.candidate_count * 4u, count)
      || !span_within(header.sensory_offset, 77u, count)) { return false; }
  let pending = learning.outcome_offset;
  if (frame_payload_words[pending + 12u] == 0u && frame_payload_words[pending + 13u] == 0u) { return false; }
  if (frame_payload_words[pending + 16u] != header.tick_lo
      || frame_payload_words[pending + 17u] != header.tick_hi) { return false; }
  let lanes = array<u32,7>(41u,55u,56u,57u,58u,60u,62u);
  for (var index=0u; index<7u; index++) {
    if (!game_exploration_unit(bitcast<f32>(frame_payload_words[header.sensory_offset + lanes[index]]))) {
      return false;
    }
  }
  return true;
}

fn game_candidate_exploration_scale(state:GpuGameExplorationState, stride:u32, candidate:GpuCandidateRecord) -> f32 {
  var gap = 0.0;
  if (stride >= GAME_EXPLORATION_COGNITIVE_LANE_END) {
    gap = bitcast<f32>(frame_payload_words[candidate.feature_offset + GAME_EXPLORATION_GAP_LANE]);
    if (!game_exploration_unit(gap)) { return bitcast<f32>(INVALID_LOGIT_BITS); }
  }
  // This is the existing candidate/target-bound unresolved gap. The adjacent
  // legacy `prior_residual` lane is remembered outcome magnitude, not error.
  let evidence = max(state.novelty, gap);
  return GAME_EXPLORATION_MAX_SCALE * evidence * (0.6 + 0.4 * state.curiosity) * (1.0 - state.urgency);
}

fn game_candidate_arbitration_score(state:GpuGameExplorationState, stride:u32, identity_base:u32, candidate:GpuCandidateRecord, logit:f32) -> f32 {
  let scale = game_candidate_exploration_scale(state, stride, candidate);
  if (!finite_decode(scale)) { return bitcast<f32>(INVALID_LOGIT_BITS); }
  if (scale == 0.0) { return logit; }
  let base = identity_base + candidate.candidate_index * 4u;
  let identity = vec4<u32>(frame_payload_words[base], frame_payload_words[base + 1u],
    frame_payload_words[base + 2u], frame_payload_words[base + 3u]);
  var draw = state;
  if (candidate.kind == ACTION_KIND_MOVE) {
    // Shift the entire u64 clock, preserving the high word's low two bits.
    draw.tick = vec2<u32>((state.tick.x >> 2u) | (state.tick.y << 30u), state.tick.y >> 2u);
  }
  return logit + scale * game_exploration_noise(draw, identity);
}

const INVALID_BLOCKAGE_TAIL:u32 = 0xffffffffu;

fn preflight_blockage_tail(header:GpuPerceptionHeader, row_base:u32, identity_base:u32) -> u32 {
  let memory = load_memory_context_header(row_base + 292u);
  if (memory.schema_version == 0u) { return 0u; }

  // The host also checks the exact end of the packed row before queueing.
  let count = header.candidate_count;
  let limit = arrayLength(&frame_payload_words);
  if (memory.candidate_count != count || header.sensory_offset > identity_base
      || !span_within(identity_base, count * 4u, limit)) {
    return INVALID_BLOCKAGE_TAIL;
  }
  let memory_start = identity_base + count * 4u;
  // 16 candidate memory words, 24 cognitive words, then one 16-word receptor record.
  if (memory.memory_context_offset != memory_start
      || !span_within(memory_start, count * 40u + 16u + count, limit)
      || memory.neural_receptor_effects_offset != memory_start + count * 40u) {
    return INVALID_BLOCKAGE_TAIL;
  }
  let tail = memory.neural_receptor_effects_offset + 16u;
  var positive = false;
  for (var index = 0u; index < count; index++) {
    let p = bitcast<f32>(frame_payload_words[tail + index]);
    if (!finite_decode(p) || p < 0.0 || p > 1.0) { return INVALID_BLOCKAGE_TAIL; }
    positive = positive || p > 0.0;
  }
  return select(0u, tail, positive);
}

fn blockage_support(tail:u32, candidate:u32) -> f32 {
  if (tail == 0u) { return 0.0; }
  return bitcast<f32>(frame_payload_words[tail + candidate]);
}

struct ChoiceMargin {
  best:f32,
  second:f32,
  best_unblocked:f32,
  count:u32,
  has_blockage:bool,
  has_unblocked:bool,
}

fn extend_choice_margin(previous:ChoiceMargin, score:f32, p:f32) -> ChoiceMargin {
  var margin = previous;
  if (margin.count == 0u || score > margin.best) {
    margin.second = margin.best;
    margin.best = score;
  } else if (margin.count == 1u || score > margin.second) {
    margin.second = score;
  }
  if (p == 0.0 && (!margin.has_unblocked || score > margin.best_unblocked)) {
    margin.best_unblocked = score;
    margin.has_unblocked = true;
  }
  margin.count += 1u;
  margin.has_blockage = margin.has_blockage || p > 0.0;
  return margin;
}

fn choice_margin_gap(margin:ChoiceMargin) -> f32 {
  let raw = margin.best - margin.second;
  if (raw == 0.0 && margin.has_unblocked && margin.best > margin.best_unblocked) {
    return margin.best - margin.best_unblocked;
  }
  return raw;
}

fn adjusted_choice_score(score:f32, p:f32, gap:f32) -> f32 {
  return score - (2.0 * p) * gap;
}

fn tied_choice_precedes(candidate:u32, p:f32, winner:u32, winner_p:f32, gap:f32) -> bool {
  if (p != winner_p) { return p < winner_p; }
  return candidate < winner;
}

@compute @workgroup_size(1)
fn select_candidate(@builtin(global_invocation_id) gid:vec3<u32>) {
  let header = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  if (!activity_contract_prevalidated(header)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  var found = false;
  var selected_candidate = 0xffffffffu;
  var selected_logit = 0.0;
  var selected_score = 0.0;
  var selected_confidence = 0u;
  let exploratory = game_exploration_enabled(header);
  var exploration:GpuGameExplorationState;
  let stride = load_decoder_plan(brain.decoder_plan_offset).flattened_input_lane_count;
  let identity_base = load_learning_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS
    + GAME_EXPLORATION_LEARNING_HEADER_OFFSET).outcome_offset + 36u;
  var blockage_tail = 0u;
  if (exploratory) {
    blockage_tail = preflight_blockage_tail(header, gid.y * ACTIVE_DISPATCH_ROW_WORDS, identity_base);
    if (blockage_tail == INVALID_BLOCKAGE_TAIL
        || !game_exploration_state_valid(header, gid.y * ACTIVE_DISPATCH_ROW_WORDS)) {
      atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
      return;
    }
    exploration = game_exploration_state(header, gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  }
  var margin:ChoiceMargin;
  for (var candidate=0u; candidate<header.candidate_count; candidate++) {
    let bits = load_state_u32(brain.candidate_logit_offset + candidate);
    if (bits == INVALID_LOGIT_BITS) { continue; }
    let logit = bitcast<f32>(bits);
    if (!finite_decode(logit)) { continue; }
    let candidate_record = load_candidate(header.candidate_offset + candidate * 8u);
    var score = logit;
    if (exploratory) { score = game_candidate_arbitration_score(exploration, stride, identity_base, candidate_record, logit); }
    if (!finite_decode(score)) {
      atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
      return;
    }
    if (blockage_tail != 0u) {
      margin = extend_choice_margin(margin, score, blockage_support(blockage_tail, candidate));
    }
    if (!found || score > selected_score || (score == selected_score && candidate < selected_candidate)) {
      found = true;
      selected_candidate = candidate;
      selected_logit = logit;
      selected_score = score;
      selected_confidence = candidate_record.confidence_q16;
    }
  }
  if (margin.count > 1u && margin.has_blockage) {
    let gap = choice_margin_gap(margin);
    found = false;
    var selected_p = 0.0;
    for (var candidate = 0u; candidate < header.candidate_count; candidate++) {
      let bits = load_state_u32(brain.candidate_logit_offset + candidate);
      let logit = bitcast<f32>(bits);
      if (bits == INVALID_LOGIT_BITS || !finite_decode(logit)) { continue; }
      let record = load_candidate(header.candidate_offset + candidate * 8u);
      let raw_score = game_candidate_arbitration_score(exploration, stride, identity_base, record, logit);
      let p = blockage_support(blockage_tail, candidate);
      let score = adjusted_choice_score(raw_score, p, gap);
      if (!finite_decode(score)) {
        atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
        return;
      }
      if (!found || score > selected_score
          || (score == selected_score && tied_choice_precedes(candidate, p, selected_candidate, selected_p, gap))) {
        found = true;
        selected_candidate = candidate;
        selected_logit = logit;
        selected_score = score;
        selected_confidence = record.confidence_q16;
        selected_p = p;
      }
    }
  }
  let base = brain.selection_offset;
  atomicStore(&mutable_state_words[base], brain.slot);
  atomicStore(&mutable_state_words[base + 1u], brain.slot_generation);
  atomicStore(&mutable_state_words[base + 2u], select(0xffffffffu, selected_candidate, found));
  atomicStore(&mutable_state_words[base + 3u], select(0u, bitcast<u32>(selected_logit), found));
  atomicStore(&mutable_state_words[base + 4u], select(0u, selected_confidence, found));
  atomicStore(&mutable_state_words[base + 5u], select(2u, 1u, found));
  atomicStore(&mutable_state_words[base + 6u], atomicLoad(&mutable_state_words[brain.diagnostic_offset]));
  atomicStore(&mutable_state_words[base + 7u], atomicLoad(&mutable_state_words[brain.diagnostic_offset + 1u]));
  atomicStore(&mutable_state_words[base + 8u], atomicLoad(&mutable_state_words[brain.diagnostic_offset + 2u]));
  atomicStore(&mutable_state_words[base + 9u], header.dispatch_generation_lo);
  atomicStore(&mutable_state_words[base + 10u], header.dispatch_generation_hi);
  atomicStore(&mutable_state_words[base + 11u], atomicLoad(&mutable_state_words[brain.diagnostic_offset + 3u]));
}

const DECODER_HEAD_SPEECH_PAYLOAD:u32 = 3u;
const SPEECH_INPUT_WIDTH:u32 = 32u;
const SPEECH_OUTPUT_WIDTH:u32 = 32u;
const SPEECH_SOURCE_OFFSET:u32 = 128u;
const SPEECH_TARGET_OFFSET:u32 = 160u;
const SPEECH_SYNAPSE_COUNT:u32 = 1024u;
const MAX_SPEECH_TOKENS:u32 = 6u;

fn factorized_motor_slot(kind:u32) -> u32 {
  if (kind == ACTION_KIND_MOVE) { return 0u; }
  if (kind == ACTION_KIND_LOOK) { return 1u; }
  if (kind == ACTION_KIND_INTERACT || kind == ACTION_KIND_WRITE) { return 2u; }
  if (kind == ACTION_KIND_VOCALIZE) { return 3u; }
  if (kind == ACTION_KIND_HOLD || kind == ACTION_KIND_REST || kind == ACTION_KIND_INSPECT) {
    return 4u;
  }
  return 0xffffffffu;
}

fn load_speech_selection(base:u32) -> GpuSelectionRecord {
  return GpuSelectionRecord(
    load_state_u32(base),load_state_u32(base+1u),load_state_u32(base+2u),load_state_u32(base+3u),
    load_state_u32(base+4u),load_state_u32(base+5u),load_state_u32(base+6u),load_state_u32(base+7u),
    load_state_u32(base+8u),load_state_u32(base+9u),load_state_u32(base+10u),load_state_u32(base+11u),
    load_state_u32(base+12u),load_state_u32(base+13u),load_state_u32(base+14u),load_state_u32(base+15u)
  );
}

fn decode_and_store_speech_payload(
  brain:GpuBrainSlotRecord,
  extension:GpuBrainSlotExtensionRecord,
  selection:GpuSelectionRecord,
  output_base:u32,
) -> bool {
  let decoder = load_decoder_plan(extension.decoder_input_plan_offset);
  let source_start = decoder.motor_start + SPEECH_SOURCE_OFFSET;
  let target_start = decoder.motor_start + SPEECH_TARGET_OFFSET;
  if (!span_within(source_start, SPEECH_INPUT_WIDTH, brain.neuron_count)
      || !span_within(target_start, SPEECH_OUTPUT_WIDTH, brain.neuron_count)) { return false; }

  var speech_synapses = 0u;
  for (var local = 0u; local < extension.decoder_synapse_count; local++) {
    let metadata = load_decoder_eligibility_metadata(extension.decoder_metadata_offset + local * 8u);
    if (metadata.decoder_head == DECODER_HEAD_SPEECH_PAYLOAD) {
      speech_synapses += 1u;
    }
  }
  if (speech_synapses != SPEECH_SYNAPSE_COUNT) { return false; }

  let direct_weight_banks = load_weight_bank_pair_direct(brain);
  let weight_bases = direct_weight_banks.active_bases;
  let activation_base = select(
    brain.activation_a_offset,
    brain.activation_b_offset,
    selection.active_activation_side == 1u
  );
  var inputs:array<f32,32>;
  var outputs:array<f32,32>;
  var tokens:array<u32,6>;
  for (var lane = 0u; lane < SPEECH_INPUT_WIDTH; lane++) {
    inputs[lane] = load_state_f32(activation_base + source_start + lane);
  }

  var speech_act = 0u;
  var token_count = 0u;
  var confidence_byte = 0u;
  var valid = true;
  for (var step = 0u; step < MAX_SPEECH_TOKENS && valid; step++) {
    for (var output = 0u; output < SPEECH_OUTPUT_WIDTH; output++) {
      outputs[output] = 0.0;
    }
    for (var local = 0u; local < extension.decoder_synapse_count && valid; local++) {
      let metadata = load_decoder_eligibility_metadata(extension.decoder_metadata_offset + local * 8u);
      if (metadata.decoder_head != DECODER_HEAD_SPEECH_PAYLOAD) { continue; }
      let synapse = load_synapse_learning_metadata(
        extension.synapse_metadata_offset + metadata.global_synapse_id * 8u
      );
      if (metadata.reserved != 0u
          || metadata.input_lane >= SPEECH_INPUT_WIDTH
          || synapse.global_synapse_id != metadata.global_synapse_id
          || synapse.source_neuron != source_start + metadata.input_lane
          || synapse.target_neuron < target_start
          || synapse.target_neuron >= target_start + SPEECH_OUTPUT_WIDTH) {
        valid = false;
        continue;
      }
      let output = synapse.target_neuron - target_start;
      let genetic = bitcast<f32>(immutable_weight_words[brain.genetic_weight_offset + metadata.global_synapse_id]);
      let alpha = bitcast<f32>(immutable_weight_words[brain.alpha_offset + metadata.global_synapse_id]);
      let lifetime = load_state_f32(weight_bases.lifetime + metadata.global_synapse_id);
      let fast = load_state_f32(weight_bases.fast + metadata.global_synapse_id);
      outputs[output] += inputs[metadata.input_lane] * (genetic + lifetime + alpha * fast);
      valid = finite_decode(outputs[output]);
    }
    for (var output = 0u; output < SPEECH_OUTPUT_WIDTH && valid; output++) {
      outputs[output] = tanh(outputs[output]);
      valid = finite_decode(outputs[output]);
    }
    if (!valid) { break; }

    if (step == 0u) {
      var best = outputs[0];
      for (var act = 1u; act < 8u; act++) {
        if (outputs[act] > best) {
          best = outputs[act];
          speech_act = act;
        }
      }
      confidence_byte = u32(round(clamp(abs(best), 0.0, 1.0) * 255.0));
    }

    if (outputs[16] > 0.0) {
      var token = 0u;
      for (var bit = 0u; bit < 8u; bit++) {
        if (outputs[8u + bit] > 0.0) { token |= 1u << bit; }
      }
      if (token != 0u) {
        tokens[token_count] = token;
        token_count += 1u;
      }
    }
    if (outputs[17] > 0.0) { break; }
    for (var control = 0u; control < 14u; control++) {
      inputs[18u + control] = outputs[18u + control];
    }
  }

  if (!valid || token_count == 0u) { return false; }
  let word0 = 1u
    | (speech_act << 2u)
    | (token_count << 5u)
    | (tokens[0] << 8u)
    | (tokens[1] << 16u)
    | (tokens[2] << 24u);
  let word1 = tokens[3]
    | (tokens[4] << 8u)
    | (tokens[5] << 16u)
    | (confidence_byte << 24u);
  store_state_u32(output_base, word0);
  store_state_u32(output_base + 1u, word1);
  return true;
}

// Runs after candidate selection in the same authoritative command buffer.
// The host receives only the packed act/token receipt and never reads neural
// activations or authors creature speech.
@compute @workgroup_size(1)
fn decode_speech_payload(@builtin(global_invocation_id) gid:vec3<u32>) {
  let header = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  if (!activity_contract_prevalidated(header)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  let extension = load_slot_extension(brain);
  let output_base = extension.reserved0;
  if (!state_span_within(output_base, 4u)) { return; }
  store_state_u32(output_base, 0u);
  store_state_u32(output_base + 1u, 0u);
  store_state_u32(output_base + 2u, 0u);
  store_state_u32(output_base + 3u, 0u);

  var motor_words:array<u32,2>;
  var motor_found:array<bool,6>;
  var motor_candidates:array<u32,6>;
  var motor_scores:array<f32,6>;
  var margins:array<ChoiceMargin,6>;
  motor_words[0] = 0u;
  motor_words[1] = 0u;
  let joint_mode = brain.reserved[0] != 0u;
  let enabled_channels = brain.reserved[0] & 255u;
  let exploratory = game_exploration_enabled(header);
  var exploration:GpuGameExplorationState;
  let stride = load_decoder_plan(brain.decoder_plan_offset).flattened_input_lane_count;
  let identity_base = load_learning_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS
    + GAME_EXPLORATION_LEARNING_HEADER_OFFSET).outcome_offset + 36u;
  var blockage_tail = 0u;
  if (exploratory) {
    blockage_tail = preflight_blockage_tail(header, gid.y * ACTIVE_DISPATCH_ROW_WORDS, identity_base);
    if (blockage_tail == INVALID_BLOCKAGE_TAIL
        || !game_exploration_state_valid(header, gid.y * ACTIVE_DISPATCH_ROW_WORDS)) {
      atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
      return;
    }
    exploration = game_exploration_state(header, gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  }
  // One scan selects every factorized motor channel. The previous helper
  // rescanned the complete candidate list once for each of the six slots.
  for (var candidate = 0u; candidate < header.candidate_count; candidate++) {
    let record = load_candidate(header.candidate_offset + candidate * 8u);
    let slot = factorized_motor_slot(record.kind);
    if (slot >= FACTORIZED_MOTOR_CHANNEL_SLOT_COUNT) { continue; }
    if (joint_mode && (enabled_channels & (1u << slot)) == 0u) { continue; }
    let bits = load_state_u32(brain.candidate_logit_offset + candidate);
    if (bits == INVALID_LOGIT_BITS) { continue; }
    let logit = bitcast<f32>(bits);
    if (!finite_decode(logit)) { continue; }
    var score = logit;
    if (exploratory) { score = game_candidate_arbitration_score(exploration, stride, identity_base, record, logit); }
    if (!finite_decode(score)) {
      atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
      return;
    }
    if (blockage_tail != 0u) {
      margins[slot] = extend_choice_margin(margins[slot], score, blockage_support(blockage_tail, candidate));
    }
    if (!motor_found[slot]
        || score > motor_scores[slot]
        || (score == motor_scores[slot] && candidate < motor_candidates[slot])) {
      motor_found[slot] = true;
      motor_candidates[slot] = candidate;
      motor_scores[slot] = score;
    }
  }
  if (blockage_tail != 0u) {
    var rescore:array<bool,6>;
    var winning_support:array<f32,6>;
    for (var slot = 0u; slot < FACTORIZED_MOTOR_CHANNEL_SLOT_COUNT; slot++) {
      rescore[slot] = margins[slot].count > 1u && margins[slot].has_blockage;
      if (rescore[slot]) { motor_found[slot] = false; }
    }
    for (var candidate = 0u; candidate < header.candidate_count; candidate++) {
      let record = load_candidate(header.candidate_offset + candidate * 8u);
      let slot = factorized_motor_slot(record.kind);
      if (slot >= FACTORIZED_MOTOR_CHANNEL_SLOT_COUNT || !rescore[slot]) { continue; }
      let bits = load_state_u32(brain.candidate_logit_offset + candidate);
      let logit = bitcast<f32>(bits);
      if (bits == INVALID_LOGIT_BITS || !finite_decode(logit)) { continue; }
      let raw_score = game_candidate_arbitration_score(exploration, stride, identity_base, record, logit);
      let p = blockage_support(blockage_tail, candidate);
      let gap = choice_margin_gap(margins[slot]);
      let score = adjusted_choice_score(raw_score, p, gap);
      if (!finite_decode(score)) {
        atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
        return;
      }
      if (!motor_found[slot] || score > motor_scores[slot]
          || (score == motor_scores[slot]
              && tied_choice_precedes(candidate, p, motor_candidates[slot], winning_support[slot], gap))) {
        motor_found[slot] = true;
        motor_candidates[slot] = candidate;
        motor_scores[slot] = score;
        winning_support[slot] = p;
      }
    }
  }
  let selection = load_speech_selection(brain.selection_offset);
  if (selection.status == 1u && selection.candidate_index < header.candidate_count) {
    let selected = load_candidate(header.candidate_offset + selection.candidate_index * 8u);
    if (joint_mode) {
      var slot = factorized_motor_slot(selected.kind);
      if (selected.kind == ACTION_KIND_IDLE || selected.kind == ACTION_KIND_GESTURE) { slot = 4u; }
      if (slot < FACTORIZED_MOTOR_CHANNEL_SLOT_COUNT) {
        motor_found[slot] = true;
        motor_candidates[slot] = selection.candidate_index;
      }
      motor_words[1] = JOINT_SELECTION_V1_MARKER;
    }
    let vocal_selected = select(selected.kind == ACTION_KIND_VOCALIZE, motor_found[3], joint_mode);
    var speech_emitted = false;
    if (vocal_selected) {
      speech_emitted = decode_and_store_speech_payload(brain, extension, selection, output_base);
    }
    // Natural silence (zero emitted tokens) on an ancillary Vocal head emits no
    // vocal command and accumulates no ancillary vocal eligibility credit.
    if (joint_mode && selected.kind != ACTION_KIND_VOCALIZE && !speech_emitted) {
      motor_found[3] = false;
    }
  }
  for (var slot=0u; slot<FACTORIZED_MOTOR_CHANNEL_SLOT_COUNT; slot++) {
    if (motor_found[slot] && motor_candidates[slot] < 255u) {
      let encoded = motor_candidates[slot] + 1u;
      motor_words[slot / 4u] |= encoded << ((slot % 4u) * 8u);
    }
  }
  store_state_u32(output_base + 2u, motor_words[0]);
  store_state_u32(output_base + 3u, motor_words[1]);
}

@compute @workgroup_size(1)
fn consequence_rollout_top2(@builtin(global_invocation_id) gid:vec3<u32>) {
  let header = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  if (!activity_contract_prevalidated(header)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  if (brain.reserved[1] == 0u || brain.reserved[2] == 0u) { return; }
  let vnext_cfg = load_vnext_config(brain.reserved[1]);
  let scratch_base = brain.reserved[2] + GPU_VNEXT_KV_WORDS;
  if (!state_span_within(scratch_base, 16u)) { return; }

  var top0 = 0xffffffffu;
  var top1 = 0xffffffffu;
  var best0 = -3.402823466e+38;
  var best1 = -3.402823466e+38;
  for (var cand = 0u; cand < header.candidate_count; cand++) {
    let bits = load_state_u32(brain.candidate_logit_offset + cand);
    if (bits == INVALID_LOGIT_BITS) { continue; }
    let l = bitcast<f32>(bits);
    if (!finite_decode(l)) { continue; }
    if (top0 == 0xffffffffu || l > best0) {
      top1 = top0;
      best1 = best0;
      top0 = cand;
      best0 = l;
    } else if (top1 == 0xffffffffu || l > best1) {
      top1 = cand;
      best1 = l;
    }
  }
  let margin = select(999.0, best0 - best1, top1 != 0xffffffffu);
  store_state_f32(scratch_base, margin);
  store_state_u32(scratch_base + 1u, top0);
  store_state_u32(scratch_base + 2u, top1);
  store_state_f32(scratch_base + 3u, 0.0);
  store_state_f32(scratch_base + 4u, 0.0);

  if ((vnext_cfg.flags & VNEXT_FLAG_CONSEQUENCE_ROLLOUT) == 0u || brain.neuron_count < 968u) {
    return;
  }
  // A zero threshold preserves legacy unconditional rollout. If enabled,
  // compare the two actual logits, before either one has been adjusted.
  let threshold = bitcast<f32>(vnext_cfg.ponder_conflict_margin_bits);
  if (threshold > 0.0 && (top1 == 0xffffffffu || margin >= threshold)) { return; }
  let gain = bitcast<f32>(vnext_cfg.consequence_rollout_gain_bits);
  if (gain == 0.0 || !finite_decode(gain)) { return; }
  let final_side = atomicLoad(&mutable_state_words[brain.diagnostic_offset + 3u]);
  if (final_side > 1u) { return; }
  let act_base = select(brain.activation_a_offset, brain.activation_b_offset, final_side == 1u);
  let frame_words = arrayLength(&frame_payload_words);

  let predictive_start = select(896u, 1792u, brain.neuron_count == 4096u);
  var probe_indices = array<u32, 2>(top0, top1);
  for (var k = 0u; k < 2u; k++) {
    let cand = probe_indices[k];
    if (cand == 0xffffffffu) { continue; }
    let rec = load_candidate(header.candidate_offset + cand * 8u);
    if (!span_within(rec.feature_offset, 24u, frame_words)) { continue; }
    var dot_blocked = 0.0;
    var dot_pain = 0.0;
    var dot_valence = 0.0;
    for (var lane = 0u; lane < 24u; lane++) {
      let f = bitcast<f32>(frame_payload_words[rec.feature_offset + lane]);
      if (!finite_decode(f)) { continue; }
      dot_blocked += load_state_f32(act_base + predictive_start + lane) * f;
      dot_pain    += load_state_f32(act_base + predictive_start + 24u + lane) * f;
      dot_valence += load_state_f32(act_base + predictive_start + 48u + lane) * f;
    }
    let pred_blocked = tanh(dot_blocked * 0.25);
    let pred_pain = tanh(dot_pain * 0.25);
    let pred_valence = tanh(dot_valence * 0.25);
    let residual = gain * (pred_valence - pred_pain - pred_blocked);
    if (finite_decode(residual)) {
      let cur_logit = load_state_f32(brain.candidate_logit_offset + cand);
      let next_logit = cur_logit + residual;
      if (finite_decode(next_logit)) {
        store_state_f32(brain.candidate_logit_offset + cand, next_logit);
        store_state_f32(scratch_base + 3u + k, residual);
      }
    }
  }
}
