const ACTIVE_DISPATCH_ROW_WORDS:u32 = 332u;
const LEARNING_HEADER_WORD_OFFSET:u32 = 272u;
const SYNAPSE_KIND_RECURRENT:u32 = 1u;
const DECODER_HEAD_ACTION_CANDIDATE:u32 = 1u;
const DECODER_HEAD_MEMORY_CONTEXT:u32 = 2u;
const DECODER_HEAD_SPEECH_PAYLOAD:u32 = 3u;
const DECODER_HEAD_COGNITIVE_CONTEXT:u32 = 4u;
const CANDIDATE_FEATURE_COUNT:u32 = 24u;
const PENDING_ELIGIBILITY_WORDS:u32 = 36u;
const ELIGIBILITY_DIAGNOSTIC_LANE:u32 = 2u;
const ELIGIBILITY_DIAGNOSTIC_UNKNOWN_DECODER_HEAD:u32 = 0x80000000u;
const ELIGIBILITY_DIAGNOSTIC_INVALID_VALUE:u32 = 0x40000000u;
const ELIGIBILITY_DIAGNOSTIC_FAILURE_MASK:u32 =
  ELIGIBILITY_DIAGNOSTIC_UNKNOWN_DECODER_HEAD | ELIGIBILITY_DIAGNOSTIC_INVALID_VALUE;

fn finite_eligibility(value:f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

fn dispatch_span_within(start:u32, count:u32) -> bool {
  let limit = arrayLength(&dispatch_header_words);
  return start <= limit && count <= limit - start;
}

fn frame_span_within(start:u32, count:u32) -> bool {
  let limit = arrayLength(&frame_payload_words);
  return start <= limit && count <= limit - start;
}

fn load_selection_record(base:u32) -> GpuSelectionRecord {
  return GpuSelectionRecord(
    load_state_u32(base),load_state_u32(base+1u),load_state_u32(base+2u),load_state_u32(base+3u),
    load_state_u32(base+4u),load_state_u32(base+5u),load_state_u32(base+6u),load_state_u32(base+7u),
    load_state_u32(base+8u),load_state_u32(base+9u),load_state_u32(base+10u),load_state_u32(base+11u),
    load_state_u32(base+12u),load_state_u32(base+13u),load_state_u32(base+14u),load_state_u32(base+15u)
  );
}

fn pending_row_is_zero(base:u32) -> bool {
  if (!state_span_within(base, PENDING_ELIGIBILITY_WORDS)) { return false; }
  var index = 0u;
  loop {
    if (index >= PENDING_ELIGIBILITY_WORDS) { break; }
    if (load_state_u32(base + index) != 0u) { return false; }
    index += 1u;
  }
  return true;
}

fn replay_trace_clock_is_valid(learning:GpuSlotLearningStateRecord, tick:vec2<u32>) -> bool {
  if (learning.replay_event_capacity == 0u || learning.replay_event_capacity > 65536u
      || learning.replay_event_count > learning.replay_event_capacity
      || learning.replay_cursor >= learning.replay_event_capacity
      || (learning.replay_event_count < learning.replay_event_capacity
        && learning.replay_cursor != learning.replay_event_count)
      || !state_span_within(learning.replay_event_rows_offset, learning.replay_event_capacity * 28u)) {
    return false;
  }
  if (learning.replay_event_count == 0u) { return true; }
  let newest = select(learning.replay_cursor - 1u, learning.replay_event_capacity - 1u,
    learning.replay_cursor == 0u);
  let base = learning.replay_event_rows_offset + newest * 28u;
  let anchor = vec2<u32>(load_state_u32(base + 2u), load_state_u32(base + 3u));
  return !simulation_tick_less(tick, anchor);
}

fn trace_elapsed_ticks(brain:GpuBrainSlotRecord, header:GpuLearningHeader) -> vec2<u32> {
  let state_base = load_state_u32(brain.extension_record_offset + 15u);
  if (load_state_u32(state_base + 13u) == 0u) { return vec2<u32>(0u); }
  let cursor = load_state_u32(state_base + 12u);
  let capacity = load_state_u32(state_base + 14u);
  let newest = select(cursor - 1u, capacity - 1u, cursor == 0u);
  let base = load_state_u32(state_base + 17u) + newest * 28u;
  let anchor = vec2<u32>(load_state_u32(base + 2u), load_state_u32(base + 3u));
  let tick = vec2<u32>(frame_payload_words[header.outcome_offset + 16u],
    frame_payload_words[header.outcome_offset + 17u]);
  return simulation_tick_delta(tick, anchor);
}

fn trace_has_anchor(brain:GpuBrainSlotRecord) -> bool {
  let state_base = load_state_u32(brain.extension_record_offset + 15u);
  return load_state_u32(state_base + 13u) != 0u;
}

fn learning_contract_is_valid(
  header:GpuLearningHeader,
  brain:GpuBrainSlotRecord,
  extension:GpuBrainSlotExtensionRecord,
  learning:GpuSlotLearningStateRecord,
) -> bool {
  return header.schema_version == GPU_LEARNING_SCHEMA_VERSION
    && header.class_id == brain.class_id
    && header.slot == brain.slot
    && header.slot_generation == brain.slot_generation
    && header.brain_slot_index == brain.slot
    && header.active_activation_side <= 1u
    && (header.dispatch_generation_lo != 0u || header.dispatch_generation_hi != 0u)
    && header.candidate_count > 0u
    && header.decoder_input_stride >= CANDIDATE_FEATURE_COUNT
    && header.decoder_input_stride <= 64u
    && brain.recurrent_synapse_count <= brain.synapse_count
    && header.recurrent_synapse_count == brain.recurrent_synapse_count
    && header.decoder_synapse_count == brain.synapse_count - brain.recurrent_synapse_count
    && extension.decoder_synapse_local_start == brain.recurrent_synapse_count
    && extension.decoder_synapse_count == header.decoder_synapse_count
    && header.pending_eligibility_offset == extension.pending_eligibility_offset
    && header.pending_eligibility_offset == learning.pending_eligibility_offset
    && extension.replay_plan_identity_offset == learning.replay_plan_identity_offset
    && extension.replay_plan_identity_offset != 0xffffffffu
    && learning.active_eligibility_bank <= 1u
    && learning.pending_valid == 0u
    && state_span_within(header.pending_eligibility_offset, PENDING_ELIGIBILITY_WORDS)
    && pending_row_is_zero(header.pending_eligibility_offset)
    && dispatch_span_within(header.candidate_offset, header.candidate_count * 8u)
    && frame_span_within(
      header.decoder_learning_input_offset,
      header.candidate_count * (header.decoder_input_stride + 4u)
    )
    && frame_span_within(header.outcome_offset, PENDING_ELIGIBILITY_WORDS);
}

@compute @workgroup_size(1)
fn prevalidate_eligibility(@builtin(global_invocation_id) gid:vec3<u32>) {
  let learning_base = gid.y * ACTIVE_DISPATCH_ROW_WORDS + LEARNING_HEADER_WORD_OFFSET;
  let header = load_learning_header(learning_base);
  if (gid.x != 0u || header.brain_slot_index >= arrayLength(&brain_slots)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  if (!state_span_within(brain.extension_record_offset, 20u)) { return; }
  let extension = load_slot_extension(brain);
  if (!state_span_within(extension.learning_state_offset, 24u)) { return; }
  let learning = load_slot_learning_state(extension);
  if (!learning_contract_is_valid(header, brain, extension, learning)) { return; }
  let perception = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  let tick = vec2<u32>(perception.tick_lo, perception.tick_hi);
  let pending_tick = vec2<u32>(frame_payload_words[header.outcome_offset + 16u],
    frame_payload_words[header.outcome_offset + 17u]);
  if (!all(tick == pending_tick) || !replay_trace_clock_is_valid(learning, tick)) { return; }
  let activity = load_activity_header(
    gid.y * ACTIVE_DISPATCH_ROW_WORDS + ACTIVITY_HEADER_OFFSET
  );
  if (!validate_scheduled_work(header, activity)) { return; }
  let selection = load_selection_record(header.selection_offset);
  if (selection.slot != brain.slot
      || selection.slot_generation != brain.slot_generation
      || selection.status != 1u
      || selection.candidate_index >= header.candidate_count
      || selection.active_activation_side != header.active_activation_side) { return; }
  store_state_u32(header.selection_offset + 5u, 2u);
}

var<workgroup> wg_rec_header: GpuLearningHeader;
var<workgroup> wg_rec_brain: GpuBrainSlotRecord;
var<workgroup> wg_rec_bank_pair: GpuEligibilityBankPair;
var<workgroup> wg_rec_elapsed: vec2<u32>;
var<workgroup> wg_rec_has_anchor: u32;
var<workgroup> wg_rec_meta_base: u32;
var<workgroup> wg_rec_receptor_base: u32;
var<workgroup> wg_rec_route_mask: array<u32, 8>;
var<workgroup> wg_rec_valid: u32;

@compute @workgroup_size(64)
fn accumulate_recurrent_eligibility(
  @builtin(global_invocation_id) gid:vec3<u32>,
  @builtin(local_invocation_id) lid:vec3<u32>,
) {
  if (lid.x == 0u) {
    wg_rec_valid = 0u;
    let row_base = gid.y * ACTIVE_DISPATCH_ROW_WORDS;
    let header = load_learning_header(row_base + LEARNING_HEADER_WORD_OFFSET);
    if (header.brain_slot_index < arrayLength(&brain_slots)) {
      let brain = brain_slots[header.brain_slot_index];
      let status = load_state_u32(header.selection_offset + 5u);
      if (status == 2u) {
        wg_rec_header = header;
        wg_rec_brain = brain;
        wg_rec_bank_pair = load_eligibility_bank_pair_direct(brain);
        wg_rec_elapsed = trace_elapsed_ticks(brain, header);
        wg_rec_has_anchor = select(0u, 1u, trace_has_anchor(brain));
        let ext = brain.extension_record_offset;
        wg_rec_meta_base = load_state_u32(ext + 7u);
        wg_rec_receptor_base = load_state_u32(ext + 4u);
        let mask_base = row_base + ACTIVITY_HEADER_OFFSET + 8u;
        for (var i = 0u; i < 8u; i++) {
          wg_rec_route_mask[i] = dispatch_header_words[mask_base + i];
        }
        wg_rec_valid = 1u;
      }
    }
  }
  workgroupBarrier();
  if (wg_rec_valid == 0u) { return; }
  let header = wg_rec_header;
  let local_synapse = gid.x;
  if (local_synapse >= header.recurrent_synapse_count) { return; }
  let brain = wg_rec_brain;
  let active_bases = wg_rec_bank_pair.active_bases;
  let staging_bases = wg_rec_bank_pair.staging_bases;
  let has_anchor = wg_rec_has_anchor != 0u;
  let route_index = immutable_plan_words[brain.route_indices_offset + local_synapse];
  let route_on = route_index < 256u
    && (wg_rec_route_mask[route_index >> 5u] & (1u << (route_index & 31u))) != 0u;
  let mbase = wg_rec_meta_base + local_synapse * 8u;
  let receptor_index = immutable_plan_words[mbase + 4u];
  let meta_reserved = immutable_plan_words[mbase + 7u];
  let reference_decay = bitcast<f32>(immutable_plan_words[wg_rec_receptor_base + receptor_index * 16u]);
  let eligibility_decay = eligibility_decay_for_ticks(reference_decay, wg_rec_elapsed);
  if (meta_reserved != 0u || !route_on) {
    let previous = load_state_f32(active_bases.recurrent + local_synapse);
    let next = eligibility_decay * previous;
    if (!finite_eligibility(previous) || !finite_eligibility(next)
        || (!has_anchor && previous != 0.0)) {
      atomicOr(
        &mutable_state_words[brain.diagnostic_offset + ELIGIBILITY_DIAGNOSTIC_LANE],
        ELIGIBILITY_DIAGNOSTIC_INVALID_VALUE
      );
      return;
    }
    store_state_f32(staging_bases.recurrent + local_synapse, canonicalize_state_zero(next));
    return;
  }
  let post_activation_offset = select(
    brain.activation_a_offset,
    brain.activation_b_offset,
    header.active_activation_side == 1u
  );
  let pre_activation_offset = select(
    brain.activation_b_offset,
    brain.activation_a_offset,
    header.active_activation_side == 1u
  );
  let source = pre_activation_offset + immutable_plan_words[mbase + 2u];
  let target_index = post_activation_offset + immutable_plan_words[mbase + 3u];
  let elig_local = immutable_plan_words[mbase + 5u];
  let active_index = active_bases.recurrent + elig_local;
  let staging_index = staging_bases.recurrent + elig_local;
  let local = load_state_f32(source) * load_state_f32(target_index);
  let previous = load_state_f32(active_index);
  let next = eligibility_decay * previous + local;
  if (!finite_eligibility(local) || !finite_eligibility(previous) || !finite_eligibility(next)
      || (!has_anchor && previous != 0.0)) {
    atomicOr(
      &mutable_state_words[brain.diagnostic_offset + ELIGIBILITY_DIAGNOSTIC_LANE],
      ELIGIBILITY_DIAGNOSTIC_INVALID_VALUE
    );
    return;
  }
  store_state_f32(staging_index, canonicalize_state_zero(clamp(next, -1.0, 1.0)));
}

var<workgroup> wg_dec_header: GpuLearningHeader;
var<workgroup> wg_dec_brain: GpuBrainSlotRecord;
var<workgroup> wg_dec_selection: GpuSelectionRecord;
var<workgroup> wg_dec_bank_pair: GpuEligibilityBankPair;
var<workgroup> wg_dec_elapsed: vec2<u32>;
var<workgroup> wg_dec_has_anchor: u32;
var<workgroup> wg_dec_meta_base: u32;
var<workgroup> wg_dec_receptor_base: u32;
var<workgroup> wg_dec_syn_base: u32;
var<workgroup> wg_dec_packed: vec2<u32>;
var<workgroup> wg_dec_speech_flags: u32;
var<workgroup> wg_dec_selected_kind: u32;
var<workgroup> wg_dec_valid: u32;

@compute @workgroup_size(64)
fn accumulate_decoder_eligibility(
  @builtin(global_invocation_id) gid:vec3<u32>,
  @builtin(local_invocation_id) lid:vec3<u32>,
) {
  if (lid.x == 0u) {
    wg_dec_valid = 0u;
    let learning_base = gid.y * ACTIVE_DISPATCH_ROW_WORDS + LEARNING_HEADER_WORD_OFFSET;
    let header = load_learning_header(learning_base);
    if (header.brain_slot_index < arrayLength(&brain_slots)) {
      let brain = brain_slots[header.brain_slot_index];
      let selection = load_selection_record(header.selection_offset);
      if (selection.status == 2u
          && selection.candidate_index < header.candidate_count
          && selection.active_activation_side == header.active_activation_side) {
        let ext = brain.extension_record_offset;
        let reserved0 = load_state_u32(ext + 18u);
        wg_dec_header = header;
        wg_dec_brain = brain;
        wg_dec_selection = selection;
        wg_dec_bank_pair = load_eligibility_bank_pair_direct(brain);
        wg_dec_elapsed = trace_elapsed_ticks(brain, header);
        wg_dec_has_anchor = select(0u, 1u, trace_has_anchor(brain));
        wg_dec_meta_base = load_state_u32(ext + 6u);
        wg_dec_receptor_base = load_state_u32(ext + 4u);
        wg_dec_syn_base = load_state_u32(ext + 7u);
        wg_dec_packed = vec2<u32>(load_state_u32(reserved0 + 2u), load_state_u32(reserved0 + 3u));
        wg_dec_speech_flags = load_state_u32(reserved0);
        wg_dec_selected_kind = dispatch_header_words[header.candidate_offset + selection.candidate_index * 8u + 1u];
        wg_dec_valid = 1u;
      }
    }
  }
  workgroupBarrier();
  if (wg_dec_valid == 0u) { return; }
  let header = wg_dec_header;
  let local_synapse = gid.x;
  if (local_synapse >= header.decoder_synapse_count) { return; }
  let brain = wg_dec_brain;
  let selection = wg_dec_selection;
  let metadata = load_decoder_eligibility_metadata(wg_dec_meta_base + local_synapse * 8u);
  let reference_decay = bitcast<f32>(immutable_plan_words[wg_dec_receptor_base + metadata.receptor_index * 16u]);
  let eligibility_decay = eligibility_decay_for_ticks(reference_decay, wg_dec_elapsed);
  let active_bases = wg_dec_bank_pair.active_bases;
  let staging_bases = wg_dec_bank_pair.staging_bases;
  let active_index = active_bases.decoder + metadata.eligibility_local_index;
  let staging_index = staging_bases.decoder + metadata.eligibility_local_index;
  let packed = wg_dec_packed;
  let joint_mode = (packed.y & 0xffff0000u) == JOINT_SELECTION_V1_MARKER;
  let activation_offset = select(brain.activation_a_offset, brain.activation_b_offset,
    header.active_activation_side == 1u);
  var local = 0.0;
  if (metadata.decoder_head == DECODER_HEAD_ACTION_CANDIDATE
      || metadata.decoder_head == DECODER_HEAD_MEMORY_CONTEXT
      || metadata.decoder_head == DECODER_HEAD_COGNITIVE_CONTEXT) {
    let count = select(1u, 6u, joint_mode);
    for (var slot = 0u; slot < count; slot++) {
      var candidate_index = selection.candidate_index;
      if (joint_mode) {
        let encoded = (packed[slot / 4u] >> ((slot % 4u) * 8u)) & 255u;
        if (encoded == 0u) { continue; }
        candidate_index = encoded - 1u;
        var duplicate = false;
        for (var prior = 0u; prior < slot; prior++) {
          let previous_encoded = (packed[prior / 4u] >> ((prior % 4u) * 8u)) & 255u;
          duplicate = duplicate || previous_encoded == encoded;
        }
        if (duplicate) { continue; }
      }
      if (candidate_index >= header.candidate_count) { return; }
      let cand_family = dispatch_header_words[header.candidate_offset + candidate_index * 8u + 2u];
      if (metadata.family != cand_family) { continue; }
      let feature_index = header.decoder_learning_input_offset
        + candidate_index * header.decoder_input_stride + metadata.input_lane;
      if (metadata.decoder_head == DECODER_HEAD_ACTION_CANDIDATE) {
        if (metadata.input_lane >= CANDIDATE_FEATURE_COUNT) { return; }
        local += load_state_f32(activation_offset + metadata.motor_index)
          * bitcast<f32>(frame_payload_words[feature_index]);
      } else {
        if (metadata.input_lane < CANDIDATE_FEATURE_COUNT
            || metadata.input_lane >= header.decoder_input_stride) { return; }
        local += bitcast<f32>(frame_payload_words[feature_index]);
      }
    }
  } else if (metadata.decoder_head == DECODER_HEAD_SPEECH_PAYLOAD) {
    let vocal_selected = select(wg_dec_selected_kind == 6u, (packed.x >> 24u) != 0u, joint_mode);
    // An absent speech receipt does not authorize speech-specific credit.
    if (vocal_selected && (wg_dec_speech_flags & 1u) != 0u) {
      let synapse = load_synapse_learning_metadata(wg_dec_syn_base + metadata.global_synapse_id * 8u);
      if (synapse.global_synapse_id != metadata.global_synapse_id
          || synapse.source_neuron != metadata.motor_index
          || synapse.target_neuron >= brain.neuron_count) { return; }
      local = load_state_f32(activation_offset + synapse.source_neuron)
        * load_state_f32(activation_offset + synapse.target_neuron);
    }
  } else {
    atomicOr(
      &mutable_state_words[brain.diagnostic_offset + ELIGIBILITY_DIAGNOSTIC_LANE],
      ELIGIBILITY_DIAGNOSTIC_UNKNOWN_DECODER_HEAD
    );
    return;
  }
  let previous = load_state_f32(active_index);
  let next = eligibility_decay * previous + local;
  if (!finite_eligibility(local) || !finite_eligibility(previous) || !finite_eligibility(next)
      || (wg_dec_has_anchor == 0u && previous != 0.0)) {
    atomicOr(
      &mutable_state_words[brain.diagnostic_offset + ELIGIBILITY_DIAGNOSTIC_LANE],
      ELIGIBILITY_DIAGNOSTIC_INVALID_VALUE
    );
    return;
  }
  store_state_f32(staging_index, canonicalize_state_zero(clamp(next, -1.0, 1.0)));
}

// Barrier-free staging preserves the original rejection/load/write order.
// Return only publication addresses; rejected invocations publish nothing.
fn prepare_pending_eligibility(gid:vec3<u32>) -> vec3<u32> {
  let learning_base = gid.y * ACTIVE_DISPATCH_ROW_WORDS + LEARNING_HEADER_WORD_OFFSET;
  let header = load_learning_header(learning_base);
  if (header.brain_slot_index >= arrayLength(&brain_slots)) { return vec3<u32>(0u); }
  let brain = brain_slots[header.brain_slot_index];
  if (!state_span_within(brain.extension_record_offset, 20u)) { return vec3<u32>(0u); }
  let extension = load_slot_extension(brain);
  if (!state_span_within(extension.learning_state_offset, 24u)) { return vec3<u32>(0u); }
  let learning = load_slot_learning_state(extension);
  let selection = load_selection_record(header.selection_offset);
  if (selection.status != 2u) { return vec3<u32>(0u); }
  if ((atomicLoad(&mutable_state_words[brain.diagnostic_offset + ELIGIBILITY_DIAGNOSTIC_LANE])
      & ELIGIBILITY_DIAGNOSTIC_FAILURE_MASK) != 0u) { return vec3<u32>(0u); }
  if (selection.status != 2u || selection.candidate_index >= header.candidate_count
      || selection.active_activation_side != header.active_activation_side) { return vec3<u32>(0u); }
  let selected = load_candidate(header.candidate_offset + selection.candidate_index * 8u);
  if (selected.candidate_index != selection.candidate_index || selected.family >= 8u) { return vec3<u32>(0u); }
  let template_base = header.outcome_offset;
  if (frame_payload_words[template_base] != GPU_LEARNING_SCHEMA_VERSION
      || frame_payload_words[template_base+1u] != brain.slot
      || frame_payload_words[template_base+2u] != brain.slot_generation
      || frame_payload_words[template_base+3u] != header.active_activation_side
      || frame_payload_words[template_base+14u] != header.dispatch_generation_lo
      || frame_payload_words[template_base+15u] != header.dispatch_generation_hi
      || frame_payload_words[template_base+26u] != 0xffffffffu
      || frame_payload_words[template_base+27u] != 0u) { return vec3<u32>(0u); }
  var identity_index = 0u;
  loop {
    if (identity_index >= 8u) { break; }
    if (frame_payload_words[template_base+4u+identity_index]
        != phenotype_identities[header.brain_slot_index].phenotype_hash[identity_index]) { return vec3<u32>(0u); }
    identity_index += 1u;
  }
  let active_generation_lo = learning.active_eligibility_generation_lo;
  let active_generation_hi = learning.active_eligibility_generation_hi;
  let next_generation_lo = active_generation_lo + 1u;
  let carry = select(0u, 1u, next_generation_lo == 0u);
  let next_generation_hi = active_generation_hi + carry;
  if (next_generation_lo == 0u && next_generation_hi == 0u
      || frame_payload_words[template_base+32u] != active_generation_lo
      || frame_payload_words[template_base+33u] != active_generation_hi
      || frame_payload_words[template_base+34u] != next_generation_lo
      || frame_payload_words[template_base+35u] != next_generation_hi) { return vec3<u32>(0u); }
  let transaction_lo = learning.transaction_generation_lo + 1u;
  let transaction_carry = select(0u, 1u, transaction_lo == 0u);
  let transaction_hi = learning.transaction_generation_hi + transaction_carry;
  if (transaction_lo == 0u && transaction_hi == 0u) { return vec3<u32>(0u); }
  let digest_base = header.decoder_learning_input_offset
    + header.candidate_count * header.decoder_input_stride
    + selection.candidate_index * 4u;
  if (!frame_span_within(digest_base, 4u)) { return vec3<u32>(0u); }
  var copy_index = 0u;
  loop {
    if (copy_index >= 26u) { break; }
    store_state_u32(header.pending_eligibility_offset + copy_index, frame_payload_words[template_base + copy_index]);
    copy_index += 1u;
  }
  store_state_u32(
    header.pending_eligibility_offset + 26u,
    selection.candidate_index | (selected.family << 16u)
  );
  store_state_u32(header.pending_eligibility_offset + 27u, selected.action_id);
  for (var digest_index = 0u; digest_index < 4u; digest_index += 1u) {
    store_state_u32(
      header.pending_eligibility_offset + 28u + digest_index,
      frame_payload_words[digest_base + digest_index]
    );
  }
  for (var generation_index = 32u; generation_index < 36u; generation_index += 1u) {
    store_state_u32(
      header.pending_eligibility_offset + generation_index,
      frame_payload_words[template_base + generation_index]
    );
  }
  let state_base = extension.learning_state_offset;
  store_state_u32(state_base + 8u, next_generation_lo);
  store_state_u32(state_base + 9u, next_generation_hi);
  store_state_u32(state_base + 22u, transaction_lo);
  store_state_u32(state_base + 23u, transaction_hi);
  return vec3<u32>(1u, state_base, header.selection_offset);
}

@compute @workgroup_size(1)
fn finalize_pending_eligibility(@builtin(global_invocation_id) gid:vec3<u32>) {
  let publication = prepare_pending_eligibility(gid);
  // Both barriers are reached by every invocation, including rejected rows.
  // Each workgroup still contains exactly one invocation. Only successful rows
  // perform the original pending-valid and winner-status publication stores.
  storageBarrier();
  if (publication.x != 0u) { store_state_u32(publication.y + 3u, 1u); }
  storageBarrier();
  // Status 3 proves that the GPU completed eligibility after winner selection.
  // The host validates this proof and normalizes the public winner record back
  // to status 1; the 36-word pending identity remains resident on the GPU.
  if (publication.x != 0u) { store_state_u32(publication.z + 5u, 3u); }
}

fn discard_contract_is_valid(
  header:GpuLearningHeader,
  brain:GpuBrainSlotRecord,
  extension:GpuBrainSlotExtensionRecord,
  learning:GpuSlotLearningStateRecord,
) -> bool {
  if (header.schema_version != GPU_LEARNING_SCHEMA_VERSION
      || header.class_id != brain.class_id
      || header.slot != brain.slot
      || header.slot_generation != brain.slot_generation
      || header.brain_slot_index != brain.slot
      || header.active_activation_side > 1u
      || (header.dispatch_generation_lo == 0u && header.dispatch_generation_hi == 0u)
      || brain.recurrent_synapse_count > brain.synapse_count
      || header.recurrent_synapse_count != brain.recurrent_synapse_count
      || header.decoder_synapse_count != brain.synapse_count - brain.recurrent_synapse_count
      || extension.decoder_synapse_local_start != brain.recurrent_synapse_count
      || extension.decoder_synapse_count != header.decoder_synapse_count
      || header.pending_eligibility_offset != extension.pending_eligibility_offset
      || header.pending_eligibility_offset != learning.pending_eligibility_offset
      || learning.active_eligibility_bank > 1u
      || learning.pending_valid != 1u
      || header.scheduled_tile_visits != 0u
      || header.scheduled_synapse_ops != 0u
      || header.scheduled_work_checksum != 0u
      || !state_span_within(header.pending_eligibility_offset, PENDING_ELIGIBILITY_WORDS)
      || !state_span_within(header.selection_offset, GPU_SELECTION_RECORD_WORDS)
      || !frame_span_within(header.outcome_offset, PENDING_ELIGIBILITY_WORDS)) {
    return false;
  }
  let expected_base = header.outcome_offset;
  if (frame_payload_words[expected_base] != GPU_LEARNING_SCHEMA_VERSION
      || frame_payload_words[expected_base + 1u] != brain.slot
      || frame_payload_words[expected_base + 2u] != brain.slot_generation
      || frame_payload_words[expected_base + 3u] != header.active_activation_side
      || frame_payload_words[expected_base + 14u] != header.dispatch_generation_lo
      || frame_payload_words[expected_base + 15u] != header.dispatch_generation_hi
      || frame_payload_words[expected_base + 32u] != learning.active_eligibility_generation_lo
      || frame_payload_words[expected_base + 33u] != learning.active_eligibility_generation_hi
      || frame_payload_words[expected_base + 34u] != learning.inactive_eligibility_generation_lo
      || frame_payload_words[expected_base + 35u] != learning.inactive_eligibility_generation_hi) {
    return false;
  }
  for (var index = 0u; index < PENDING_ELIGIBILITY_WORDS; index += 1u) {
    if (load_state_u32(header.pending_eligibility_offset + index)
        != frame_payload_words[expected_base + index]) {
      return false;
    }
  }
  return true;
}

@compute @workgroup_size(64)
fn discard_pending_eligibility_arrays(@builtin(global_invocation_id) gid:vec3<u32>) {
  let header = load_learning_header(LEARNING_HEADER_WORD_OFFSET);
  if (header.brain_slot_index >= arrayLength(&brain_slots)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  if (!state_span_within(brain.extension_record_offset, 20u)) { return; }
  let extension = load_slot_extension(brain);
  if (!state_span_within(extension.learning_state_offset, 24u)) { return; }
  let learning = load_slot_learning_state(extension);
  if (!discard_contract_is_valid(header, brain, extension, learning)) { return; }
  let local_synapse = gid.x;
  let total = header.recurrent_synapse_count + header.decoder_synapse_count;
  if (local_synapse >= total) { return; }
  let staging_bases = inactive_eligibility_bases(brain, extension, learning);
  if (local_synapse < header.recurrent_synapse_count) {
    let index = staging_bases.recurrent + local_synapse;
    if (state_span_within(index, 1u)) { store_state_u32(index, 0u); }
    return;
  }
  let decoder_local = local_synapse - header.recurrent_synapse_count;
  let index = staging_bases.decoder + decoder_local;
  if (state_span_within(index, 1u)) { store_state_u32(index, 0u); }
}

// Original ordered preflight/staging; no barriers or success publication on failure.
fn prepare_finalize_discard_pending_eligibility(gid:vec3<u32>) -> vec3<u32> {
  let header = load_learning_header(LEARNING_HEADER_WORD_OFFSET);
  if (gid.x != 0u || header.brain_slot_index >= arrayLength(&brain_slots)) { return vec3<u32>(0u); }
  let brain = brain_slots[header.brain_slot_index];
  if (!state_span_within(brain.extension_record_offset, 20u)) { return vec3<u32>(0u); }
  let extension = load_slot_extension(brain);
  if (!state_span_within(extension.learning_state_offset, 24u)) { return vec3<u32>(0u); }
  let learning = load_slot_learning_state(extension);
  if (!discard_contract_is_valid(header, brain, extension, learning)) { return vec3<u32>(0u); }
  let staging_bases = inactive_eligibility_bases(brain, extension, learning);
  for (var recurrent = 0u; recurrent < header.recurrent_synapse_count; recurrent += 1u) {
    let index = staging_bases.recurrent + recurrent;
    if (!state_span_within(index, 1u) || load_state_u32(index) != 0u) { return vec3<u32>(0u); }
  }
  for (var decoder = 0u; decoder < header.decoder_synapse_count; decoder += 1u) {
    let index = staging_bases.decoder + decoder;
    if (!state_span_within(index, 1u) || load_state_u32(index) != 0u) { return vec3<u32>(0u); }
  }
  let transaction_lo = learning.transaction_generation_lo + 1u;
  let transaction_carry = select(0u, 1u, transaction_lo == 0u);
  let transaction_hi = learning.transaction_generation_hi + transaction_carry;
  if (transaction_lo == 0u && transaction_hi == 0u) { return vec3<u32>(0u); }
  let receipt = header.selection_offset;
  for (var word = 0u; word < 12u; word += 1u) {
    store_state_u32(receipt + word, 0u);
  }
  store_state_u32(receipt, GPU_LEARNING_SCHEMA_VERSION);
  store_state_u32(receipt + 1u, brain.slot);
  store_state_u32(receipt + 2u, brain.slot_generation);
  store_state_u32(receipt + 4u, learning.active_eligibility_bank);
  store_state_u32(receipt + 6u, learning.active_eligibility_generation_lo);
  store_state_u32(receipt + 7u, learning.active_eligibility_generation_hi);
  store_state_u32(receipt + 8u, learning.inactive_eligibility_generation_lo);
  store_state_u32(receipt + 9u, learning.inactive_eligibility_generation_hi);
  store_state_u32(receipt + 10u, transaction_lo);
  store_state_u32(receipt + 11u, transaction_hi);
  for (var pending_word = 0u; pending_word < PENDING_ELIGIBILITY_WORDS; pending_word += 1u) {
    store_state_u32(header.pending_eligibility_offset + pending_word, 0u);
  }
  let state_base = extension.learning_state_offset;
  store_state_u32(state_base + 8u, 0u);
  store_state_u32(state_base + 9u, 0u);
  store_state_u32(state_base + 22u, transaction_lo);
  store_state_u32(state_base + 23u, transaction_hi);
  return vec3<u32>(1u, state_base, receipt);
}

@compute @workgroup_size(1)
fn finalize_discard_pending_eligibility(@builtin(global_invocation_id) gid:vec3<u32>) {
  let publication = prepare_finalize_discard_pending_eligibility(gid);
  // Every invocation reaches each barrier; workgroup size remains one.
  storageBarrier();
  if (publication.x != 0u) { store_state_u32(publication.y + 3u, 0u); }
  storageBarrier();
  if (publication.x != 0u) { store_state_u32(publication.z + 3u, 1u); }
}
