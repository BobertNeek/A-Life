
const ACTIVE_DISPATCH_ROW_WORDS:u32 = 332u;
const MEMORY_HEADER_ROW_OFFSET:u32 = 292u;
override microstep_index:u32 = 0u;

fn is_finite(value:f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

fn route_fires(cadence_raw:u32, step:u32) -> bool {
  switch cadence_raw {
    case 0u: { return true; }
    case 1u, 2u: { return step % 2u == 0u; }
    case 3u, 4u: { return step == 0u; }
    case 5u, 6u: { return false; }
    default: { return false; }
  }
}

fn apply_activation(value:f32, activation_raw:u32) -> f32 {
  switch activation_raw {
    case 0u: { return value; }
    case 1u: { return max(value, 0.0); }
    case 2u: { return tanh(value); }
    case 3u: { return 1.0 / (1.0 + exp(-value)); }
    default: { return 0.0; }
  }
}

const MAX_DENDRITIC_BRANCHES_GPU:u32 = 4096u;
const MAX_DENDRITIC_INPUTS_GPU:u32 = 32u;
const DENDRITIC_BRANCH_WORDS_GPU:u32 = 8u;
const DENDRITIC_INPUT_WORDS_GPU:u32 = 4u;

struct GpuDendriticInvocationResult {
  sum:f32, branches:u32, inputs:u32, gated:u32,
}

@compute @workgroup_size(1)
fn clear_v11_work(@builtin(global_invocation_id) gid:vec3<u32>) {
  let header = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  if (!activity_contract_prevalidated(header)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  if (!state_span_within(brain.selection_offset, GPU_SELECTION_RECORD_WORDS)) { return; }
  atomicStore(&mutable_state_words[brain.selection_offset + 12u], 0u);
  atomicStore(&mutable_state_words[brain.selection_offset + 13u], 0u);
  atomicStore(&mutable_state_words[brain.selection_offset + 14u], 0u);
  atomicStore(&mutable_state_words[brain.selection_offset + 15u], 0u);
}

fn apply_dendritic_branches(
  brain:GpuBrainSlotRecord,
  dendritic_plan_offset:u32,
  source_base:u32,
  target_index:u32,
  gated_only_atp:bool,
) -> GpuDendriticInvocationResult {
  let branch_count = immutable_plan_words[dendritic_plan_offset];
  let target_offset_count = brain.neuron_count + 1u;
  let target_offset_base = dendritic_plan_offset + 1u;
  let descriptor_base = target_offset_base + target_offset_count;
  let branch_limit = select(MAX_DENDRITIC_BRANCHES_GPU, 2u * MAX_DENDRITIC_BRANCHES_GPU, brain.neuron_count == 4096u);
  if (branch_count > branch_limit
      || !plan_span_within(target_offset_base, target_offset_count)
      || !plan_span_within(descriptor_base, branch_count * DENDRITIC_BRANCH_WORDS_GPU)) {
    atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
    return GpuDendriticInvocationResult(0.0, 0u, 0u, 0u);
  }
  let begin = immutable_plan_words[target_offset_base + target_index];
  let end = immutable_plan_words[target_offset_base + target_index + 1u];
  if (begin > end || end > branch_count) {
    atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
    return GpuDendriticInvocationResult(0.0, 0u, 0u, 0u);
  }
  var dendritic_sum = 0.0;
  var branches_evaluated = 0u;
  var inputs_evaluated = 0u;
  var gated_branches = 0u;
  for (var branch_index = begin; branch_index < end; branch_index++) {
    let branch = load_dendritic_branch(descriptor_base + branch_index * DENDRITIC_BRANCH_WORDS_GPU);
    if (branch.target_neuron != target_index) {
      atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
      return GpuDendriticInvocationResult(0.0, 0u, 0u, 0u);
    }
    if (branch.input_count == 0u || branch.input_count > MAX_DENDRITIC_INPUTS_GPU
        || !plan_span_within(branch.input_offset, branch.input_count * DENDRITIC_INPUT_WORDS_GPU)) {
      atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
      return GpuDendriticInvocationResult(0.0, 0u, 0u, 0u);
    }
    var weighted_sum = 0.0;
    for (var input_index = 0u; input_index < branch.input_count; input_index++) {
      let input = load_dendritic_input(branch.input_offset + input_index * DENDRITIC_INPUT_WORDS_GPU);
      if (input.source >= brain.neuron_count) {
        atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
        return GpuDendriticInvocationResult(0.0, 0u, 0u, 0u);
      }
      weighted_sum += load_state_f32(source_base + input.source) * bitcast<f32>(input.weight_bits);
    }
    let excess = max(weighted_sum - bitcast<f32>(branch.threshold_bits), 0.0);
    if (excess > 0.0) {
      gated_branches += 1u;
    }
    if (!gated_only_atp || excess > 0.0) {
      branches_evaluated += 1u;
      inputs_evaluated += branch.input_count;
    }
    dendritic_sum += tanh(excess) * bitcast<f32>(branch.output_gain_bits);
  }
  return GpuDendriticInvocationResult(
    dendritic_sum,
    branches_evaluated,
    inputs_evaluated,
    gated_branches
  );
}

fn apply_vnext_sparse_edges(
  brain:GpuBrainSlotRecord,
  vnext_cfg:GpuVNextConfigRecord,
  source_base:u32,
  target_index:u32,
) -> f32 {
  if ((vnext_cfg.flags & VNEXT_FLAG_SPARSE_EDGES) == 0u || vnext_cfg.sparse_edge_count == 0u) {
    return 0.0;
  }
  let offsets_base = brain.reserved[1] + GPU_VNEXT_CONFIG_WORDS;
  let edges_base = offsets_base + brain.neuron_count + 1u;
  let edge_limit = select(GPU_VNEXT_MAX_SPARSE_EDGES, 2u * GPU_VNEXT_MAX_SPARSE_EDGES, brain.neuron_count == 4096u);
  if (vnext_cfg.sparse_edge_count > edge_limit
      || !plan_span_within(offsets_base, brain.neuron_count + 1u)
      || !plan_span_within(edges_base, vnext_cfg.sparse_edge_count * GPU_VNEXT_SPARSE_EDGE_WORDS)) {
    return 0.0;
  }
  let begin = immutable_plan_words[offsets_base + target_index];
  let end = immutable_plan_words[offsets_base + target_index + 1u];
  if (begin > end || end > vnext_cfg.sparse_edge_count) { return 0.0; }
  var sum = 0.0;
  for (var idx = begin; idx < end; idx++) {
    let edge = load_vnext_sparse_edge(edges_base + idx * GPU_VNEXT_SPARSE_EDGE_WORDS);
    if (edge.source < brain.neuron_count) {
      sum += load_state_f32(source_base + edge.source) * bitcast<f32>(edge.weight_bits);
    }
  }
  return sum;
}

var<workgroup> wg_header: GpuPerceptionHeader;
var<workgroup> wg_brain: GpuBrainSlotRecord;
var<workgroup> wg_weight_bases: GpuWeightBankBases;
var<workgroup> wg_vnext_cfg: GpuVNextConfigRecord;
var<workgroup> wg_proj_gain: f32;
var<workgroup> wg_thresh_shift: f32;
var<workgroup> wg_dendritic_plan_offset: u32;
var<workgroup> wg_synapse_metadata_base: u32;
var<workgroup> wg_valid: u32;
var<workgroup> wg_route_state: array<u32, 256>;
var<workgroup> wg_v11_work: array<vec4<u32>, 64>;

@compute @workgroup_size(64)
fn recurrent_microstep(
  @builtin(global_invocation_id) gid:vec3<u32>,
  @builtin(local_invocation_id) lid:vec3<u32>,
) {
  // Contract notation: brain.neuron_dynamics_offset+target*8u,
  // brain.neuron_homeostasis_offset+target*2u, and
  // brain.encoded_input_offset+target. WGSL reserves `target`, so executable
  // code below names the same target-major index `target_index`.
  let row_base = gid.y * ACTIVE_DISPATCH_ROW_WORDS;
  if (lid.x == 0u) {
    wg_valid = 0u;
    let header = load_perception_header(row_base);
    if (activity_contract_prevalidated(header)) {
      let memory = load_memory_context_header(row_base + MEMORY_HEADER_ROW_OFFSET);
      if (memory.neural_receptor_effects_offset != 0u) {
        let receptors = load_neural_receptor_effects(memory.neural_receptor_effects_offset);
        if (receptors.schema_version == 1u
            && receptors.tick_lo == header.tick_lo
            && receptors.tick_hi == header.tick_hi
            && is_finite(receptors.projection_gain)
            && is_finite(receptors.local_threshold_shift)) {
          let brain = brain_slots[header.brain_slot_index];
          let vnext_cfg = load_vnext_config(brain.reserved[1]);
          let max_steps = max(brain.microstep_count, vnext_cfg.max_ponder_microsteps);
          if (microstep_index < max_steps && microstep_index < header.microstep_count) {
            wg_header = header;
            wg_brain = brain;
            wg_weight_bases = direct_active_weight_bases(brain);
            wg_vnext_cfg = vnext_cfg;
            wg_proj_gain = receptors.projection_gain;
            wg_thresh_shift = receptors.local_threshold_shift;
            wg_dendritic_plan_offset = load_state_u32(brain.extension_record_offset + 19u);
            wg_synapse_metadata_base = load_state_u32(brain.extension_record_offset + 7u);
            wg_valid = 1u;
          }
        }
      }
    }
  }
  workgroupBarrier();

  let valid = wg_valid != 0u;
  if (valid) {
    let route_mask_base = row_base + ACTIVITY_HEADER_OFFSET + 8u;
    let route_meta_base = wg_brain.route_metadata_offset;
    for (var k = 0u; k < 4u; k++) {
      let r = lid.x + k * 64u;
      var state = 0u;
      if (route_enabled_at(route_mask_base, r)) {
        let rbase = route_meta_base + r * 12u;
        if (plan_span_within(rbase, 12u)) {
          let delay = immutable_plan_words[rbase + 5u];
          if (delay != 0u) {
            state = 4u;
          } else {
            let cadence = immutable_plan_words[rbase + 3u];
            if (route_fires(cadence, microstep_index)) {
              state = select(1u, 3u, immutable_plan_words[rbase + 10u] != 0u);
            }
          }
        }
      }
      wg_route_state[r] = state;
    }
  }
  workgroupBarrier();

  var v11_local = vec4<u32>(0u);
  if (valid) {
    let header = wg_header;
    let brain = wg_brain;
    let target_index = gid.x;
    if (target_index < brain.neuron_count) {
      let weight_bases = wg_weight_bases;
      let dendritic_plan_offset = wg_dendritic_plan_offset;
      let vnext_cfg = wg_vnext_cfg;
      let synapse_metadata_base = wg_synapse_metadata_base;
      let source_side = header.active_activation_side ^ (microstep_index & 1u);
      let target_side = source_side ^ 1u;
      let source_base = select(brain.activation_a_offset, brain.activation_b_offset, source_side == 1u);
      let target_base = select(brain.activation_a_offset, brain.activation_b_offset, target_side == 1u);
      let begin = immutable_plan_words[brain.target_offsets_offset + target_index];
      let end = immutable_plan_words[brain.target_offsets_offset + target_index + 1u];
      var recurrent_sum = 0.0;
      var structural_edges_evaluated = 0u;
      var abort_neuron = false;
      for (var cursor = begin; cursor < end; cursor++) {
        let route_index = immutable_plan_words[brain.route_indices_offset + cursor];
        let rstate = select(0u, wg_route_state[route_index], route_index < 256u);
        if (rstate == 0u) { continue; }
        if (rstate == 4u) {
          atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
          abort_neuron = true;
          break;
        }
        if (rstate == 3u && immutable_plan_words[synapse_metadata_base + cursor * 8u + 7u] != 0u) { continue; }
        let source = immutable_plan_words[brain.source_indices_offset + cursor];
        let alpha_bits = immutable_weight_words[brain.alpha_offset + cursor];
        if (alpha_bits == 0x80000000u) {
          structural_edges_evaluated += 1u;
        }
        let genetic = bitcast<f32>(immutable_weight_words[brain.genetic_weight_offset + cursor]);
        let alpha = bitcast<f32>(alpha_bits);
        let lifetime = load_state_f32(weight_bases.lifetime + cursor);
        let fast = load_state_f32(weight_bases.fast + cursor);
        let effective = genetic + lifetime + alpha * fast;
        recurrent_sum += load_state_f32(source_base + source) * effective;
      }

      if (!abort_neuron) {
        let dynamics = load_neuron_dynamics(brain.neuron_dynamics_offset + target_index * 8u);
        let old_activity_ema = load_state_f32(brain.neuron_homeostasis_offset + target_index * 2u);
        let metabolic_load = load_state_f32(brain.neuron_homeostasis_offset + target_index * 2u + 1u);
        let encoded = load_state_f32(brain.encoded_input_offset + target_index);
        let bias = bitcast<f32>(dynamics.bias_bits);
        let leak = bitcast<f32>(dynamics.leak_bits);
        let homeostatic_gain = bitcast<f32>(dynamics.homeostatic_gain_bits);
        let gated_only_atp = (vnext_cfg.flags & VNEXT_FLAG_GATED_ONLY_ATP) != 0u;
        let dendritic = apply_dendritic_branches(
          brain,
          dendritic_plan_offset,
          source_base,
          target_index,
          gated_only_atp,
        );
        // Research growth doubles lobe starts, never within-lobe offsets.
        let lobe_scale = select(1u, 2u, brain.neuron_count == 4096u);
        let query_start = 1600u * lobe_scale + 32u;
        let readout_start = 1600u * lobe_scale + 64u;
        let vocal_start = 1728u * lobe_scale + 128u;
        recurrent_sum += apply_vnext_sparse_edges(brain, vnext_cfg, source_base, target_index);
        if ((vnext_cfg.flags & VNEXT_FLAG_SILENT_INNER_SPEECH) != 0u
            && microstep_index >= 1u
            && microstep_index + 1u < header.microstep_count
            && target_index >= query_start
            && target_index < query_start + 16u
            && brain.neuron_count >= query_start + 16u) {
          let lane = target_index - query_start;
          var social_sum = 0.0;
          for (var k = 0u; k < 16u; k++) {
            social_sum += load_state_f32(source_base + 384u * lobe_scale + lane * 16u + k);
          }
          recurrent_sum += bitcast<f32>(vnext_cfg.inner_speech_gain_bits) * (social_sum * 0.0625);
        }
        if ((vnext_cfg.flags & VNEXT_FLAG_LEXICAL_MIRROR) != 0u
            && microstep_index >= 1u
            && microstep_index + 1u < header.microstep_count
            && brain.neuron_count >= vocal_start + 16u) {
          let mirror_gain = bitcast<f32>(vnext_cfg.lexical_mirror_gain_bits);
          if (target_index >= query_start && target_index < query_start + 16u) {
            let lane = target_index - query_start;
            let vocal_excess = max(load_state_f32(source_base + vocal_start + lane) - 0.55, 0.0);
            recurrent_sum -= mirror_gain * vocal_excess;
          } else if (target_index >= (vocal_start + 8u) && target_index < vocal_start + 16u) {
            var vocal_gate = 0.0;
            for (var k = 0u; k < 8u; k++) {
              vocal_gate = max(vocal_gate, max(load_state_f32(source_base + vocal_start + k) - 0.55, 0.0));
            }
            if (vocal_gate > 0.0) {
              let lane = target_index - (vocal_start + 8u);
              let readout = 0.5 * (
                load_state_f32(source_base + readout_start + lane * 2u)
                + load_state_f32(source_base + readout_start + lane * 2u + 1u)
              );
              recurrent_sum += mirror_gain * vocal_gate * readout;
            }
          }
        }
        if ((vnext_cfg.flags & VNEXT_FLAG_KV_SCRATCHPAD) != 0u
            && brain.reserved[2] != 0u
            && target_index >= readout_start
            && target_index < readout_start + 16u
            && brain.neuron_count >= readout_start + 16u) {
          let row_i = target_index - readout_start;
          let kv_row_base = brain.reserved[2] + row_i * 16u;
          var kv_dot = 0.0;
          for (var col_j = 0u; col_j < 16u; col_j++) {
            let m_ij = load_state_f32(kv_row_base + col_j);
            let q_j = load_state_f32(source_base + query_start + col_j);
            kv_dot += m_ij * q_j;
          }
          recurrent_sum += bitcast<f32>(vnext_cfg.kv_read_gain_bits) * kv_dot;
        }
        v11_local = vec4<u32>(dendritic.branches, dendritic.inputs, dendritic.gated, structural_edges_evaluated);
        let pre_activation = bias + encoded
          + wg_proj_gain * (recurrent_sum + dendritic.sum)
          - homeostatic_gain * metabolic_load
          - wg_thresh_shift;
        let prior = load_state_f32(source_base + target_index);
        var output = (1.0 - leak) * prior + leak * apply_activation(pre_activation, dynamics.activation_raw);
        var activity_ema = bitcast<f32>(dynamics.activity_ema_decay_bits) * old_activity_ema
          + (1.0 - bitcast<f32>(dynamics.activity_ema_decay_bits)) * abs(output);
        var next_metabolic_load = bitcast<f32>(dynamics.metabolic_decay_bits) * metabolic_load
          + (1.0 - bitcast<f32>(dynamics.metabolic_decay_bits)) * output * output;
        if (!is_finite(output) || !is_finite(activity_ema) || !is_finite(next_metabolic_load)) {
          atomicOr(&mutable_state_words[brain.diagnostic_offset + 2u], CONTRACT_INVALID_DIAGNOSTIC_BIT);
          output = 0.0;
          activity_ema = 0.0;
          next_metabolic_load = 0.0;
        }
        store_state_f32(target_base + target_index, output);
        store_state_f32(brain.neuron_homeostasis_offset + target_index * 2u, clamp(activity_ema, 0.0, 1.0));
        store_state_f32(brain.neuron_homeostasis_offset + target_index * 2u + 1u, clamp(next_metabolic_load, 0.0, 1.0));
        if (target_index == 0u) {
          atomicStore(&mutable_state_words[brain.diagnostic_offset + 3u], target_side);
        }
      }
    }
  }

  wg_v11_work[lid.x] = v11_local;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid.x < stride) {
      wg_v11_work[lid.x] += wg_v11_work[lid.x + stride];
    }
    workgroupBarrier();
  }
  if (valid && lid.x == 0u) {
    let totals = wg_v11_work[0];
    if (totals.x != 0u) {
      atomicAdd(&mutable_state_words[wg_brain.selection_offset + 12u], totals.x);
    }
    if (totals.y != 0u) {
      atomicAdd(&mutable_state_words[wg_brain.selection_offset + 13u], totals.y);
    }
    if (totals.z != 0u) {
      atomicAdd(&mutable_state_words[wg_brain.selection_offset + 14u], totals.z);
    }
    if (totals.w != 0u) {
      atomicAdd(&mutable_state_words[wg_brain.selection_offset + 15u], totals.w);
    }
  }
}

@compute @workgroup_size(64)
fn update_kv_scratchpad(@builtin(global_invocation_id) gid:vec3<u32>) {
  let idx = gid.x;
  if (idx >= GPU_VNEXT_KV_WORDS) { return; }
  let header = load_perception_header(gid.y * ACTIVE_DISPATCH_ROW_WORDS);
  if (!activity_contract_prevalidated(header)) { return; }
  let brain = brain_slots[header.brain_slot_index];
  if (brain.reserved[1] == 0u || brain.reserved[2] == 0u || brain.neuron_count < 1680u) { return; }
  let vnext_cfg = load_vnext_config(brain.reserved[1]);
  if ((vnext_cfg.flags & VNEXT_FLAG_KV_SCRATCHPAD) == 0u) { return; }
  let final_side = atomicLoad(&mutable_state_words[brain.diagnostic_offset + 3u]);
  if (final_side > 1u) { return; }
  let act_base = select(brain.activation_a_offset, brain.activation_b_offset, final_side == 1u);
  let row_i = idx >> 4u;
  let col_j = idx & 15u;
  let kv_offset = brain.reserved[2] + idx;
  let reset_gate = load_state_f32(act_base + vnext_cfg.kv_reset_gate_neuron);
  if (reset_gate > 0.5) {
    store_state_f32(kv_offset, 0.0);
    return;
  }
  let old_m = load_state_f32(kv_offset);
  let write_act = load_state_f32(act_base + vnext_cfg.kv_write_gate_neuron);
  let write_g = max(write_act - 0.25, 0.0) * bitcast<f32>(vnext_cfg.kv_write_gain_bits);
  let executive_start = select(1600u, 3200u, brain.neuron_count == 4096u);
  let v_i = load_state_f32(act_base + executive_start + 16u + row_i);
  let k_j = load_state_f32(act_base + executive_start + col_j);
  let decayed = old_m * bitcast<f32>(vnext_cfg.kv_decay_bits);
  let updated = clamp(decayed + write_g * v_i * k_j, -2.0, 2.0);
  if (is_finite(updated)) {
    store_state_f32(kv_offset, updated);
  }
}
