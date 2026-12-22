// Offline-only exact sparse-graph truncated BPTT and AdamW.

struct TrainingHeader {
  words: array<vec4<u32>, 32>,
}

@group(0) @binding(0) var<uniform> header: TrainingHeader;
@group(0) @binding(1) var<storage, read> meta_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> weight_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> optimizer_words: array<u32>;
@group(0) @binding(4) var<storage, read> training_words: array<u32>;
@group(0) @binding(5) var<storage, read_write> state_words: array<u32>;
@group(0) @binding(6) var<storage, read_write> gradient_words: array<u32>;
@group(0) @binding(7) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(8) var<storage, read> trainable_mask: array<u32>;

const SYNAPSE_STRIDE:u32 = 8u;
const DYNAMICS_STRIDE:u32 = 8u;
const CANDIDATE_RECORD_WORDS:u32 = 64u;
const CANDIDATE_FEATURE_COUNT:u32 = 24u;
const SYNAPSE_RECURRENT:u32 = 1u;
const SYNAPSE_DECODER:u32 = 2u;
const DECODER_ACTION_CANDIDATE:u32 = 1u;
const DECODER_SPEECH_PAYLOAD:u32 = 3u;
const VNEXT_FLAG_SILENT_INNER_SPEECH:u32 = 2u;
const VNEXT_FLAG_KV_SCRATCHPAD:u32 = 4u;
const VNEXT_FLAG_CONSEQUENCE_ROLLOUT:u32 = 8u;
const VNEXT_FLAG_SPARSE_EDGES:u32 = 16u;
const VNEXT_FLAG_LEXICAL_MIRROR:u32 = 64u;
const VNEXT_KV_LEN:u32 = 256u;

fn h(index:u32) -> u32 {
  return header.words[index / 4u][index % 4u];
}

fn load_training_f32(index:u32) -> f32 {
  return bitcast<f32>(training_words[index]);
}

fn load_weight_f32(index:u32) -> f32 {
  return bitcast<f32>(weight_words[index]);
}

fn store_weight_f32(index:u32, value:f32) {
  weight_words[index] = bitcast<u32>(value);
}

fn load_optimizer_f32(index:u32) -> f32 {
  return bitcast<f32>(optimizer_words[index]);
}

fn store_optimizer_f32(index:u32, value:f32) {
  optimizer_words[index] = bitcast<u32>(value);
}

fn load_state_f32(index:u32) -> f32 {
  return bitcast<f32>(state_words[index]);
}

fn store_state_f32(index:u32, value:f32) {
  state_words[index] = bitcast<u32>(value);
}

fn load_gradient_f32(index:u32) -> f32 {
  return bitcast<f32>(gradient_words[index]);
}

fn store_gradient_f32(index:u32, value:f32) {
  gradient_words[index] = bitcast<u32>(value);
}

fn load_output_f32(index:u32) -> f32 {
  return bitcast<f32>(output_words[index]);
}

fn store_output_f32(index:u32, value:f32) {
  output_words[index] = bitcast<u32>(value);
}

fn finite(value:f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

fn route_fires(cadence_raw:u32, step:u32) -> bool {
  switch cadence_raw {
    case 0u: { return true; }
    case 1u, 2u: { return step % 2u == 0u; }
    case 3u, 4u: { return step == 0u; }
    default: { return false; }
  }
}

fn activation(value:f32, kind:u32) -> f32 {
  switch kind {
    case 0u: { return value; }
    case 1u: { return max(value, 0.0); }
    case 2u: { return tanh(value); }
    case 3u: { return 1.0 / (1.0 + exp(-value)); }
    default: { return 0.0; }
  }
}

fn activation_derivative(output:f32, kind:u32) -> f32 {
  switch kind {
    case 0u: { return 1.0; }
    case 1u: { return select(0.0, 1.0, output > 0.0); }
    case 2u: { return max(0.0, 1.0 - output * output); }
    case 3u: { return output * (1.0 - output); }
    default: { return 0.0; }
  }
}

fn synapse_word(synapse:u32, field:u32) -> u32 {
  let value = meta_words[h(16u) + synapse * SYNAPSE_STRIDE + field];
  return select(value, value & 255u, field == 2u);
}

fn batch_size() -> u32 { return max(h(79u), 1u); }
fn room_ticks(b:u32) -> u32 {
  if (h(82u) == 0u) { return h(5u); }
  return training_words[h(82u) + b * 3u];
}
fn room_burn_in_steps(b:u32) -> u32 {
  if (h(82u) == 0u) { return h(57u); }
  return training_words[h(82u) + b * 3u + 1u];
}
fn room_row_offset(b:u32) -> u32 {
  if (h(82u) == 0u) { return 0u; }
  return training_words[h(82u) + b * 3u + 2u];
}
fn speech_deltas_base() -> u32 {
  if (h(87u) != 0u) { return h(87u); }
  return h(60u) + h(2u);
}

fn candidate_word(tick:u32, field:u32) -> u32 { return candidate_field(0u, tick, 0u, field); }
fn candidate_field(b:u32, tick:u32, candidate:u32, field:u32) -> u32 {
  return training_words[b * h(86u) + h(21u) + (tick * h(51u) + candidate) * CANDIDATE_RECORD_WORDS + field];
}
fn candidate_input(b:u32, tick:u32, candidate:u32, lane:u32) -> f32 {
  let field = select(32u + lane - 24u, 4u + lane, lane < 24u);
  return bitcast<f32>(candidate_field(b, tick, candidate, field));
}
fn context_tick_stride() -> u32 {
  if (h(80u) != 0u) { return 4u + h(43u) + 64u * 5u; }
  return 4u + h(43u) + h(2u) + 64u * 5u;
}
fn context_base(b:u32, tick:u32) -> u32 {
  return b * h(86u) + h(42u) + tick * context_tick_stride();
}
fn structural_edge_base(b:u32, tick:u32) -> u32 {
  if (h(80u) != 0u) { return context_base(b, tick) + 4u + h(43u); }
  return context_base(b, tick) + 4u + h(43u) + h(2u);
}
fn structural_edge_count(b:u32, tick:u32) -> u32 { return training_words[context_base(b, tick) + 3u]; }
fn projection_gain(b:u32, tick:u32) -> f32 {
  if (h(41u) == 0u) { return 1.0; }
  return load_training_f32(context_base(b, tick));
}
fn microstep_active(b:u32, tick:u32, step:u32) -> bool {
  if (h(41u) == 0u) { return true; }
  return step < training_words[context_base(b, tick) + 2u];
}
fn tick_microsteps(b:u32, tick:u32) -> u32 {
  if (h(41u) == 0u) { return h(4u); }
  return min(training_words[context_base(b, tick) + 2u], h(4u));
}
fn vnext_flags() -> u32 { return h(64u); }
fn route_enabled(b:u32, tick:u32, synapse:u32) -> bool {
  if (h(41u) == 0u) { return true; }
  let route = meta_words[h(16u) + synapse * SYNAPSE_STRIDE + 2u] >> 8u;
  return training_words[context_base(b, tick) + 4u + route] != 0u;
}
fn effective_weight(b:u32, tick:u32, synapse:u32) -> f32 {
  if (h(41u) == 0u) { return load_weight_f32(synapse); }
  if (h(80u) != 0u) {
    return load_weight_f32(synapse) + load_training_f32(b * h(86u) + h(81u) + synapse);
  }
  return load_weight_f32(synapse) + load_training_f32(context_base(b, tick) + 4u + h(43u) + synapse);
}
fn dendritic_excess(b:u32, branch:u32, previous_state:u32) -> f32 {
  let base = h(45u) + branch * 5u;
  let start = meta_words[base + 3u];
  let count = meta_words[base + 4u];
  let act_base = b * h(83u) + h(22u) + previous_state;
  var sum = 0.0;
  for (var i = 0u; i < count; i++) {
    let input = h(46u) + (start + i) * 2u;
    sum += load_state_f32(act_base + meta_words[input]) * bitcast<f32>(meta_words[input + 1u]);
  }
  return max(sum - bitcast<f32>(meta_words[base + 1u]), 0.0);
}
fn candidate_adjoint(b:u32, tick:u32, candidate:u32) -> f32 {
  if (h(52u) != 0u) {
    if (tick >= room_ticks(b)) { return 0.0; }
    let burn_in_ticks = room_burn_in_steps(b) / h(4u);
    if (tick < burn_in_ticks) { return 0.0; }
    let flat_row = room_row_offset(b) + (tick - burn_in_ticks);
    return load_gradient_f32(h(53u) + flat_row * h(51u) + candidate);
  }
  let expected = bitcast<f32>(candidate_field(b, tick, candidate, 2u));
  let weight = bitcast<f32>(candidate_field(b, tick, candidate, 3u));
  return 2.0 * weight * (load_output_f32(b * h(85u) + h(28u) + tick * h(51u) + candidate) - expected) / loss_denominator();
}
// Header one preserves the legacy shared bound, including no-channel zero.
// Header two is admitted only for an explicit memory-plan-v2 phenotype.
fn cognitive_limit() -> f32 {
  return select(bitcast<f32>(h(56u)), 0.5, h(0u) == 2u);
}
fn auxiliary_gate(b:u32, tick:u32, candidate:u32, head:u32) -> f32 {
  let offset = b * h(85u) + select(h(58u), h(59u), head == 4u);
  let raw = load_output_f32(offset + tick * h(51u) + candidate);
  let limit = select(bitcast<f32>(h(56u)), cognitive_limit(), head == 4u);
  return select(0.0, 1.0, raw > -limit && raw < limit);
}
@compute @workgroup_size(64)
fn initialize_replay_state(@builtin(global_invocation_id) gid:vec3<u32>) {
  let n = gid.x;
  let b = gid.y;
  if (n >= h(1u) || b >= batch_size() || h(41u) == 0u) { return; }
  let s_off = b * h(83u);
  let t_off = b * h(86u);
  store_state_f32(s_off + h(22u) + n, load_training_f32(t_off + h(49u) + n));
  store_state_f32(s_off + h(23u) + n, load_training_f32(t_off + h(49u) + h(1u) + n));
  store_state_f32(s_off + h(50u) + n, load_training_f32(t_off + h(49u) + 2u * h(1u) + n));
  if ((vnext_flags() & VNEXT_FLAG_KV_SCRATCHPAD) != 0u && n < VNEXT_KV_LEN) {
    store_state_f32(s_off + h(76u) + n, load_training_f32(t_off + h(77u) + n));
  }
}

fn loss_denominator() -> f32 {
  return max(load_output_f32(h(29u) + 1u), 1.0);
}

@compute @workgroup_size(64)
fn forward_microstep(@builtin(global_invocation_id) gid:vec3<u32>) {
  let neuron = gid.x;
  let b = gid.y;
  let neuron_count = h(1u);
  if (neuron >= neuron_count || b >= batch_size()) { return; }
  let step = h(7u);
  let local_step = h(8u);
  let tick = h(9u);
  if (tick >= room_ticks(b)) { return; }
  let s_off = b * h(83u);
  let t_off = b * h(86u);
  let previous_state = step * neuron_count;
  let next_state = (step + 1u) * neuron_count;
  if (!microstep_active(b, tick, local_step)) {
    store_state_f32(s_off + h(22u) + next_state + neuron, load_state_f32(s_off + h(22u) + previous_state + neuron));
    store_state_f32(s_off + h(23u) + next_state + neuron, load_state_f32(s_off + h(23u) + previous_state + neuron));
    store_state_f32(s_off + h(50u) + next_state + neuron, load_state_f32(s_off + h(50u) + previous_state + neuron));
    return;
  }
  let begin = meta_words[h(12u) + neuron];
  let end = meta_words[h(12u) + neuron + 1u];
  var recurrent_sum = 0.0;
  for (var cursor = begin; cursor < end; cursor++) {
    let synapse = meta_words[h(13u) + cursor];
    if (synapse_word(synapse, 2u) != SYNAPSE_RECURRENT
        || !route_enabled(b, tick, synapse)
        || !route_fires(synapse_word(synapse, 3u), local_step)) { continue; }
    let source = synapse_word(synapse, 0u);
    recurrent_sum += load_state_f32(s_off + h(22u) + previous_state + source)
      * effective_weight(b, tick, synapse);
  }
  if (h(41u) != 0u) {
    for (var edge = 0u; edge < structural_edge_count(b, tick); edge++) {
      let at = structural_edge_base(b, tick) + edge * 5u;
      if (training_words[at + 1u] != neuron) { continue; }
      let route = training_words[at + 2u];
      if (training_words[context_base(b, tick) + 4u + route] == 0u
          || !route_fires(training_words[at + 3u], local_step)) { continue; }
      recurrent_sum += load_state_f32(s_off + h(22u) + previous_state + training_words[at])
        * bitcast<f32>(training_words[at + 4u]);
    }
    let vf = vnext_flags();
    if (vf != 0u) {
      if ((vf & VNEXT_FLAG_SPARSE_EDGES) != 0u) {
        let s_begin = meta_words[h(72u) + neuron];
        let s_end = meta_words[h(72u) + neuron + 1u];
        for (var cursor = s_begin; cursor < s_end; cursor++) {
          let src = meta_words[h(73u) + cursor * 2u];
          let w = bitcast<f32>(meta_words[h(73u) + cursor * 2u + 1u]);
          recurrent_sum += load_state_f32(s_off + h(22u) + previous_state + src) * w;
        }
      }
      let t_steps = tick_microsteps(b, tick);
      if ((vf & VNEXT_FLAG_SILENT_INNER_SPEECH) != 0u
          && local_step >= 1u
          && local_step + 1u < t_steps
          && neuron >= 1632u
          && neuron < 1648u
          && neuron_count >= 1648u) {
        let lane = neuron - 1632u;
        var social_sum = 0.0;
        for (var k = 0u; k < 16u; k++) {
          social_sum += load_state_f32(s_off + h(22u) + previous_state + 384u + lane * 16u + k);
        }
        recurrent_sum += bitcast<f32>(h(65u)) * (social_sum * 0.0625);
      }
      if ((vf & VNEXT_FLAG_LEXICAL_MIRROR) != 0u
          && local_step >= 1u
          && local_step + 1u < t_steps
          && neuron_count >= 1872u) {
        let mirror_gain = bitcast<f32>(h(66u));
        if (neuron >= 1632u && neuron < 1648u) {
          let lane = neuron - 1632u;
          let vocal_excess = max(load_state_f32(s_off + h(22u) + previous_state + 1856u + lane) - 0.55, 0.0);
          recurrent_sum -= mirror_gain * vocal_excess;
        } else if (neuron >= 1864u && neuron < 1872u) {
          var vocal_gate = 0.0;
          for (var k = 0u; k < 8u; k++) {
            vocal_gate = max(vocal_gate, max(load_state_f32(s_off + h(22u) + previous_state + 1856u + k) - 0.55, 0.0));
          }
          if (vocal_gate > 0.0) {
            let lane = neuron - 1864u;
            let readout = 0.5 * (
              load_state_f32(s_off + h(22u) + previous_state + 1664u + lane * 2u)
              + load_state_f32(s_off + h(22u) + previous_state + 1664u + lane * 2u + 1u)
            );
            recurrent_sum += mirror_gain * vocal_gate * readout;
          }
        }
      }
      if ((vf & VNEXT_FLAG_KV_SCRATCHPAD) != 0u
          && neuron >= 1664u
          && neuron < 1680u
          && neuron_count >= 1680u) {
        let row_i = neuron - 1664u;
        let kv_base = s_off + h(76u) + tick * VNEXT_KV_LEN + row_i * 16u;
        var kv_dot = 0.0;
        for (var col_j = 0u; col_j < 16u; col_j++) {
          kv_dot += load_state_f32(kv_base + col_j) * load_state_f32(s_off + h(22u) + previous_state + 1632u + col_j);
        }
        recurrent_sum += bitcast<f32>(h(69u)) * kv_dot;
      }
    }
  }
  var dendritic_sum = 0.0;
  for (var branch = meta_words[h(44u) + neuron]; branch < meta_words[h(44u) + neuron + 1u]; branch++) {
    dendritic_sum += tanh(dendritic_excess(b, branch, previous_state)) * bitcast<f32>(meta_words[h(45u) + branch * 5u + 2u]);
  }
  let dynamics = h(17u) + neuron * DYNAMICS_STRIDE;
  let bias = bitcast<f32>(meta_words[dynamics]);
  let leak = bitcast<f32>(meta_words[dynamics + 1u]);
  let activation_kind = meta_words[dynamics + 2u];
  let homeostatic_gain = bitcast<f32>(meta_words[dynamics + 3u]);
  let metabolic_decay = bitcast<f32>(meta_words[dynamics + 4u]);
  let prior = load_state_f32(s_off + h(22u) + previous_state + neuron);
  let metabolic = load_state_f32(s_off + h(23u) + previous_state + neuron);
  let encoded = load_training_f32(t_off + h(18u) + tick * neuron_count + neuron);
  var threshold = 0.0;
  if (h(41u) != 0u) { threshold = load_training_f32(context_base(b, tick) + 1u); }
  let activated = activation(bias + encoded + projection_gain(b, tick) * (recurrent_sum + dendritic_sum)
    - homeostatic_gain * metabolic - threshold, activation_kind);
  var output = (1.0 - leak) * prior + leak * activated;
  var next_metabolic = clamp(
    metabolic_decay * metabolic + (1.0 - metabolic_decay) * output * output,
    0.0,
    1.0
  );
  store_state_f32(s_off + h(22u) + next_state + neuron, output);
  store_state_f32(s_off + h(23u) + next_state + neuron, next_metabolic);
  let ema_decay = bitcast<f32>(meta_words[dynamics + 5u]);
  let ema = ema_decay * load_state_f32(s_off + h(50u) + previous_state + neuron) + (1.0 - ema_decay) * abs(output);
  store_state_f32(s_off + h(50u) + next_state + neuron, clamp(ema, 0.0, 1.0));
}

@compute @workgroup_size(64)
fn forward_kv_tick_update(@builtin(global_invocation_id) gid:vec3<u32>) {
  let idx = gid.x;
  let b = gid.y;
  let tick = h(9u);
  if (idx >= VNEXT_KV_LEN || b >= batch_size() || (vnext_flags() & VNEXT_FLAG_KV_SCRATCHPAD) == 0u || tick >= room_ticks(b)) { return; }
  let s_off = b * h(83u);
  let final_state = (tick + 1u) * h(4u) * h(1u);
  let reset_act = load_state_f32(s_off + h(22u) + final_state + h(71u));
  let dst = s_off + h(76u) + (tick + 1u) * VNEXT_KV_LEN + idx;
  if (reset_act > 0.5) {
    store_state_f32(dst, 0.0);
    return;
  }
  let row_i = idx / 16u;
  let col_j = idx % 16u;
  let write_g = max(load_state_f32(s_off + h(22u) + final_state + h(70u)) - 0.25, 0.0) * bitcast<f32>(h(68u));
  let v_i = load_state_f32(s_off + h(22u) + final_state + 1616u + row_i);
  let k_j = load_state_f32(s_off + h(22u) + final_state + 1600u + col_j);
  let prev_kv = load_state_f32(s_off + h(76u) + tick * VNEXT_KV_LEN + idx);
  let next_kv = clamp(prev_kv * bitcast<f32>(h(67u)) + write_g * v_i * k_j, -2.0, 2.0);
  store_state_f32(dst, next_kv);
}

@compute @workgroup_size(32)
fn forward_candidate_logits(@builtin(global_invocation_id) gid:vec3<u32>) {
  let candidate = gid.x;
  let tick = gid.y;
  let b = gid.z;
  if (b >= batch_size() || tick >= room_ticks(b) || candidate >= h(51u)) { return; }
  let s_off = b * h(83u);
  let o_off = b * h(85u);
  let output_index = tick * h(51u) + candidate;
  if (candidate_field(b, tick, candidate, 0u) == 0u) { return; }
  let family = candidate_field(b, tick, candidate, 1u);
  let final_state = (tick + 1u) * h(4u) * h(1u);
  var logit = bitcast<f32>(meta_words[h(38u) + family]);
  if (h(41u) != 0u) {
    logit += bitcast<f32>(candidate_field(b, tick, candidate, 2u));
  }
  var memory = 0.0;
  var cognitive = 0.0;
  let begin = meta_words[h(54u) + family];
  let end = meta_words[h(54u) + family + 1u];
  for (var cursor = begin; cursor < end; cursor++) {
    let synapse = meta_words[h(55u) + cursor];
    let head = synapse_word(synapse, 4u);
    let lane = synapse_word(synapse, 6u);
    let feature = candidate_input(b, tick, candidate, lane);
    let eff = effective_weight(b, tick, synapse);
    if (head == 1u) {
      logit += load_state_f32(s_off + h(22u) + final_state + synapse_word(synapse, 0u)) * feature * eff;
    } else if (h(41u) != 0u && head == 2u) { memory += feature * eff;
    } else if (h(41u) != 0u && head == 4u) { cognitive += feature * eff; }
  }
  let limit = bitcast<f32>(h(56u));
  store_output_f32(o_off + h(58u) + output_index, memory);
  store_output_f32(o_off + h(59u) + output_index, cognitive);
  if (h(0u) == 2u) {
    let with_memory = logit + clamp(memory, -limit, limit);
    let composed = with_memory + clamp(cognitive, -cognitive_limit(), cognitive_limit());
    if (!finite(logit) || !finite(memory) || !finite(cognitive) || !finite(with_memory) || !finite(composed)) {
      // Sticky failure is visible to readback AND pre-write optimizer validation.
      store_output_f32(o_off + h(28u) + output_index, bitcast<f32>(0x7fc00000u));
      return;
    }
    store_output_f32(o_off + h(28u) + output_index, composed);
  } else {
    store_output_f32(o_off + h(28u) + output_index, logit + clamp(memory, -limit, limit) + clamp(cognitive, -cognitive_limit(), cognitive_limit()));
  }
}

// Two four-word records per tick after the room's cognitive readouts.
// Zero is the empty candidate sentinel. The output buffer starts cleared.
fn consequence_base(b:u32, tick:u32) -> u32 {
  return b * h(85u) + h(59u) + h(5u) * h(51u) + tick * 8u;
}

@compute @workgroup_size(1)
fn forward_consequence_rollout(@builtin(global_invocation_id) gid:vec3<u32>) {
  let tick = gid.x;
  let b = gid.y;
  let gain = bitcast<f32>(h(88u));
  if (b >= batch_size() || tick >= room_ticks(b) || gain == 0.0 || h(1u) < 968u) { return; }
  let logits = b * h(85u) + h(28u) + tick * h(51u);
  var best = 0xffffffffu;
  var second = 0xffffffffu;
  var first_score = 0.0;
  var second_score = 0.0;
  for (var c = 0u; c < h(51u); c++) {
    if (candidate_field(b, tick, c, 0u) == 0u) { continue; }
    let score = load_output_f32(logits + c);
    if (!finite(score)) { return; }
    if (best == 0xffffffffu || score > first_score) {
      second = best;
      second_score = first_score;
      best = c;
      first_score = score;
    } else if (second == 0xffffffffu || score > second_score) {
      second = c;
      second_score = score;
    }
  }
  let threshold = bitcast<f32>(h(89u));
  if (threshold > 0.0 && (second == 0xffffffffu || first_score - second_score >= threshold)) { return; }
  let act = b * h(83u) + h(22u) + (tick + 1u) * h(4u) * h(1u);
  for (var k = 0u; k < 2u; k++) {
    let c = select(best, second, k == 1u);
    if (c == 0xffffffffu) { continue; }
    var dots = vec3<f32>(0.0);
    for (var lane = 0u; lane < 24u; lane++) {
      let f = candidate_input(b, tick, c, lane);
      dots += vec3<f32>(load_state_f32(act + 896u + lane), load_state_f32(act + 920u + lane),
                        load_state_f32(act + 944u + lane)) * f;
    }
    let predictions = tanh(dots * 0.25);
    let delta = gain * (predictions.z - predictions.y - predictions.x);
    let adjusted = load_output_f32(logits + c) + delta;
    if (!finite(adjusted)) { continue; }
    store_output_f32(logits + c, adjusted);
    let base = consequence_base(b, tick) + k * 4u;
    output_words[base] = c + 1u;
    let slopes = vec3<f32>(-0.25, -0.25, 0.25) * gain * (vec3<f32>(1.0) - predictions * predictions);
    for (var group = 0u; group < 3u; group++) {
      store_output_f32(base + 1u + group, slopes[group]);
    }
  }
}

@compute @workgroup_size(1)
fn forward_speech_logits(@builtin(global_invocation_id) gid:vec3<u32>) {
  let tick = gid.x;
  let b = gid.z;
  if (b >= batch_size() || tick >= room_ticks(b)) { return; }
  let s_off = b * h(83u);
  let o_off = b * h(85u);
  if (h(52u) == 1u) {
    if (gid.y != 0u) { return; }
    for (var step=0u; step<6u; step++) {
      for (var output=0u; output<32u; output++) {
        var logit = 0.0;
        let final_state = (tick + 1u) * h(4u) * h(1u);
        for (var cursor=meta_words[h(11u)+output]; cursor<meta_words[h(11u)+output+1u]; cursor++) {
          let synapse=meta_words[h(11u)+33u+cursor];
          if (synapse_word(synapse, 2u) == SYNAPSE_DECODER
              && synapse_word(synapse, 4u) == DECODER_SPEECH_PAYLOAD
              && synapse_word(synapse, 1u) == h(37u) + output) {
            let lane = synapse_word(synapse, 0u) - (h(37u) - 32u);
            var input = load_state_f32(s_off + h(22u) + final_state + synapse_word(synapse, 0u));
            if (step>0u && lane>=18u) { input=tanh(load_output_f32(o_off + h(40u)+(tick*6u+step-1u)*32u+lane)); }
            logit += input * effective_weight(b, tick, synapse);
          }
        }
        store_output_f32(o_off + h(40u)+(tick*6u+step)*32u+output, logit);
      }
    }
    return;
  }
  if (candidate_word(tick, 28u) == 0u) {
    store_output_f32(h(40u) + tick, 0.0);
    return;
  }
  let output_index = candidate_word(tick, 29u);
  let target_neuron = h(37u) + output_index;
  let final_state = (tick + 1u) * h(4u) * h(1u);
  var logit = 0.0;
  for (var synapse = 0u; synapse < h(2u); synapse++) {
    if (synapse_word(synapse, 2u) != SYNAPSE_DECODER
        || synapse_word(synapse, 4u) != DECODER_SPEECH_PAYLOAD
        || synapse_word(synapse, 1u) != target_neuron) { continue; }
    let source = synapse_word(synapse, 0u);
    logit += load_state_f32(h(22u) + final_state + source)
      * effective_weight(0u, tick, synapse);
  }
  store_output_f32(h(40u) + tick, logit);
}

var<workgroup> loss_partial:array<f32,64>;
var<workgroup> count_partial:array<f32,64>;
@compute @workgroup_size(64)
fn reduce_loss(@builtin(local_invocation_index) lane:u32) {
  let neurons = h(1u);
  var total = 0.0;
  var count = 0.0;
  for (var tick = 0u; tick < h(5u); tick++) {
    let final_state = (tick + 1u) * h(4u) * neurons;
    for (var neuron = lane; neuron < neurons; neuron += 64u) {
      let weight = load_training_f32(h(20u) + tick * neurons + neuron);
      if (weight <= 0.0) { continue; }
      let observed = load_state_f32(h(22u) + final_state + neuron);
      let expected = load_training_f32(h(19u) + tick * neurons + neuron);
      let error = observed - expected;
      total += weight * error * error;
      count += weight;
    }
    if (lane == 0u && candidate_word(tick, 0u) != 0u) {
      let weight = bitcast<f32>(candidate_word(tick, 3u));
      let expected = bitcast<f32>(candidate_word(tick, 2u));
      let observed = load_output_f32(h(28u) + tick);
      let error = observed - expected;
      total += weight * error * error;
      count += weight;
    }
    if (lane == 0u && candidate_word(tick, 28u) != 0u) {
      let weight = bitcast<f32>(candidate_word(tick, 31u));
      let expected = bitcast<f32>(candidate_word(tick, 30u));
      let observed = load_output_f32(h(40u) + tick);
      let error = observed - expected;
      total += weight * error * error;
      count += weight;
    }
  }
  loss_partial[lane] = total;
  count_partial[lane] = count;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      loss_partial[lane] += loss_partial[lane + stride];
      count_partial[lane] += count_partial[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    store_output_f32(h(29u), loss_partial[0] / max(count_partial[0], 1.0));
    store_output_f32(h(29u) + 1u, count_partial[0]);
  }
}

@compute @workgroup_size(64)
fn seed_candidate_activation_gradients(@builtin(global_invocation_id) gid:vec3<u32>) {
  let neuron = gid.x;
  let tick = gid.y;
  let b = gid.z;
  if (neuron >= h(1u) || b >= batch_size() || tick >= room_ticks(b) || tick * h(4u) < room_burn_in_steps(b)) { return; }
  var gradient = 0.0;
  let begin = meta_words[h(14u) + neuron];
  let end = meta_words[h(14u) + neuron + 1u];
  for (var cursor = begin; cursor < end; cursor++) {
    let synapse = meta_words[h(15u) + cursor];
    if (synapse_word(synapse, 2u) != SYNAPSE_DECODER || synapse_word(synapse, 4u) != DECODER_ACTION_CANDIDATE) { continue; }
    for (var candidate = 0u; candidate < h(51u); candidate++) {
      if (candidate_field(b, tick, candidate, 0u) == 0u || candidate_field(b, tick, candidate, 1u) != synapse_word(synapse, 5u)) { continue; }
      gradient += candidate_adjoint(b, tick, candidate) * candidate_input(b, tick, candidate, synapse_word(synapse, 6u)) * effective_weight(b, tick, synapse);
    }
  }
  if ((vnext_flags() & VNEXT_FLAG_CONSEQUENCE_ROLLOUT) != 0u && neuron >= 896u && neuron < 968u) {
    let group = (neuron - 896u) / 24u;
    let lane = (neuron - 896u) % 24u;
    for (var k = 0u; k < 2u; k++) {
      let base = consequence_base(b, tick) + k * 4u;
      let stored = output_words[base];
      if (stored == 0u) { continue; }
      let candidate = stored - 1u;
      gradient += candidate_adjoint(b, tick, candidate) * load_output_f32(base + 1u + group)
          * candidate_input(b, tick, candidate, lane);
    }
  }
  let index = b * h(84u) + h(24u) + (tick + 1u) * h(4u) * h(1u) + neuron;
  store_gradient_f32(index, load_gradient_f32(index) + gradient);
}

@compute @workgroup_size(64)
fn seed_speech_activation_gradients(@builtin(global_invocation_id) gid:vec3<u32>) {
  let neuron = gid.x;
  let tick = gid.y;
  let b = gid.z;
  if (h(52u) == 1u) {
    if (neuron != 0u || b >= batch_size() || tick >= room_ticks(b)) { return; }
    let g_off = b * h(84u);
    let o_off = b * h(85u);
    let t_off = b * h(86u);
    let sd_base = g_off + speech_deltas_base();
    var future:array<f32,32>;
    var initial:array<f32,32>;
    for (var reverse=0u; reverse<6u; reverse++) {
      let step=5u-reverse;
      var deltas:array<f32,32>;
      for (var output=0u; output<32u; output++) {
        let label=t_off+h(63u)+tick*384u+step*64u+output*2u;
        let raw=load_output_f32(o_off+h(40u)+(tick*6u+step)*32u+output);
        let weight=bitcast<f32>(training_words[label+1u]);
        let activation=tanh(raw);
        deltas[output]=2.0*weight*(raw-bitcast<f32>(training_words[label]));
        if (output>=18u) { deltas[output]+=future[output]*(1.0-activation*activation); }
        store_gradient_f32(sd_base+(tick*6u+step)*32u+output,deltas[output]);
      }
      var input_gradient:array<f32,32>;
      for (var lane=0u;lane<32u;lane++) {input_gradient[lane]=0.0;}
      for (var output=0u; output<32u; output++) {
        for (var cursor=meta_words[h(11u)+output]; cursor<meta_words[h(11u)+output+1u]; cursor++) {
          let synapse=meta_words[h(11u)+33u+cursor];
          let lane=synapse_word(synapse,0u)-(h(37u)-32u);
          input_gradient[lane]+=deltas[output]*effective_weight(b,tick,synapse);
        }
      }
      for (var lane=0u; lane<32u; lane++) {
        if (step==0u || lane<18u) { initial[lane]+=input_gradient[lane]; }
        future[lane]=input_gradient[lane];
      }
    }
    for (var lane=0u; lane<32u; lane++) {
      let at=g_off+h(24u)+(tick+1u)*h(4u)*h(1u)+h(37u)-32u+lane;
      store_gradient_f32(at,load_gradient_f32(at)+initial[lane]);
    }
    return;
  }
  if (neuron >= h(1u) || tick >= h(5u) || candidate_word(tick, 28u) == 0u) { return; }
  let target_neuron = h(37u) + candidate_word(tick, 29u);
  let observed = load_output_f32(h(40u) + tick);
  let expected = bitcast<f32>(candidate_word(tick, 30u));
  let loss_weight = bitcast<f32>(candidate_word(tick, 31u));
  let logit_gradient = 2.0 * loss_weight * (observed - expected) / loss_denominator();
  var gradient = 0.0;
  let begin = meta_words[h(14u) + neuron];
  let end = meta_words[h(14u) + neuron + 1u];
  for (var cursor = begin; cursor < end; cursor++) {
    let synapse = meta_words[h(15u) + cursor];
    if (synapse_word(synapse, 2u) != SYNAPSE_DECODER
        || synapse_word(synapse, 4u) != DECODER_SPEECH_PAYLOAD
        || synapse_word(synapse, 1u) != target_neuron) { continue; }
    gradient += logit_gradient * effective_weight(0u, tick, synapse);
  }
  let final_state = (tick + 1u) * h(4u) * h(1u);
  let index = h(24u) + final_state + neuron;
  store_gradient_f32(index, load_gradient_f32(index) + gradient);
}

@compute @workgroup_size(64)
fn backward_local(@builtin(global_invocation_id) gid:vec3<u32>) {
  let neuron = gid.x;
  let b = gid.y;
  let neurons = h(1u);
  if (neuron >= neurons || b >= batch_size()) { return; }
  let step = h(7u);
  let tick = h(9u);
  if (tick >= room_ticks(b) || step < room_burn_in_steps(b)) { return; }
  let s_off = b * h(83u);
  let g_off = b * h(84u);
  let current_state = (step + 1u) * neurons;
  let previous_state = step * neurons;
  if (!microstep_active(b, tick, h(8u))) {
    let ga = g_off + h(24u) + previous_state + neuron;
    let gm = g_off + h(25u) + previous_state + neuron;
    store_gradient_f32(ga, load_gradient_f32(ga) + load_gradient_f32(g_off + h(24u) + current_state + neuron));
    store_gradient_f32(gm, load_gradient_f32(gm) + load_gradient_f32(g_off + h(25u) + current_state + neuron));
    return;
  }
  let current = load_state_f32(s_off + h(22u) + current_state + neuron);
  let prior = load_state_f32(s_off + h(22u) + previous_state + neuron);
  let previous_metabolic = load_state_f32(s_off + h(23u) + previous_state + neuron);
  let current_metabolic_gradient = load_gradient_f32(g_off + h(25u) + current_state + neuron);
  let dynamics = h(17u) + neuron * DYNAMICS_STRIDE;
  let leak = bitcast<f32>(meta_words[dynamics + 1u]);
  let activation_kind = meta_words[dynamics + 2u];
  let homeostatic_gain = bitcast<f32>(meta_words[dynamics + 3u]);
  let metabolic_decay = bitcast<f32>(meta_words[dynamics + 4u]);
  var activation_gradient = load_gradient_f32(g_off + h(24u) + current_state + neuron);
  if (h(41u) == 0u && h(8u) + 1u == h(4u)) {
    let target_weight = load_training_f32(h(20u) + tick * neurons + neuron);
    if (target_weight > 0.0) {
      let expected = load_training_f32(h(19u) + tick * neurons + neuron);
      activation_gradient += 2.0 * target_weight * (current - expected) / loss_denominator();
    }
  }
  let metabolic_raw = metabolic_decay * previous_metabolic
    + (1.0 - metabolic_decay) * current * current;
  let metabolic_gate = select(0.0, 1.0, metabolic_raw > 0.0 && metabolic_raw < 1.0);
  let total_output_gradient = activation_gradient
    + current_metabolic_gradient * metabolic_gate * 2.0 * (1.0 - metabolic_decay) * current;
  let activated = select(
    0.0,
    (current - (1.0 - leak) * prior) / leak,
    leak > 1.0e-8
  );
  let delta = total_output_gradient * leak * activation_derivative(activated, activation_kind);
  store_gradient_f32(g_off + h(26u) + step * neurons + neuron, delta);
  let previous_activation_index = g_off + h(24u) + previous_state + neuron;
  store_gradient_f32(
    previous_activation_index,
    load_gradient_f32(previous_activation_index) + total_output_gradient * (1.0 - leak)
  );
  let previous_metabolic_index = g_off + h(25u) + previous_state + neuron;
  store_gradient_f32(
    previous_metabolic_index,
    load_gradient_f32(previous_metabolic_index)
      + current_metabolic_gradient * metabolic_gate * metabolic_decay
      - delta * homeostatic_gain
  );
}

@compute @workgroup_size(64)
fn backward_recurrent_sources(@builtin(global_invocation_id) gid:vec3<u32>) {
  let source = gid.x;
  let b = gid.y;
  let neurons = h(1u);
  if (source >= neurons || b >= batch_size()) { return; }
  let step = h(7u);
  let tick = h(9u);
  if (tick >= room_ticks(b) || step < room_burn_in_steps(b) || !microstep_active(b, tick, h(8u))) { return; }
  let s_off = b * h(83u);
  let g_off = b * h(84u);
  let pgain = projection_gain(b, tick);
  var gradient = 0.0;
  let begin = meta_words[h(14u) + source];
  let end = meta_words[h(14u) + source + 1u];
  for (var cursor = begin; cursor < end; cursor++) {
    let synapse = meta_words[h(15u) + cursor];
    if (synapse_word(synapse, 2u) != SYNAPSE_RECURRENT
        || !route_enabled(b, tick, synapse)
        || !route_fires(synapse_word(synapse, 3u), h(8u))) { continue; }
    let target_index = synapse_word(synapse, 1u);
    gradient += load_gradient_f32(g_off + h(26u) + step * neurons + target_index)
      * effective_weight(b, tick, synapse) * pgain;
  }
  if (h(41u) != 0u) {
    let local_step = h(8u);
    for (var edge = 0u; edge < structural_edge_count(b, tick); edge++) {
      let at = structural_edge_base(b, tick) + edge * 5u;
      if (training_words[at] != source) { continue; }
      let route = training_words[at + 2u];
      if (training_words[context_base(b, tick) + 4u + route] == 0u
          || !route_fires(training_words[at + 3u], local_step)) { continue; }
      gradient += load_gradient_f32(g_off + h(26u) + step * neurons + training_words[at + 1u])
        * bitcast<f32>(training_words[at + 4u]) * pgain;
    }
    let vf = vnext_flags();
    if (vf != 0u) {
      if ((vf & VNEXT_FLAG_SPARSE_EDGES) != 0u) {
        let s_begin = meta_words[h(74u) + source];
        let s_end = meta_words[h(74u) + source + 1u];
        for (var cursor = s_begin; cursor < s_end; cursor++) {
          let tgt = meta_words[h(75u) + cursor * 2u];
          let w = bitcast<f32>(meta_words[h(75u) + cursor * 2u + 1u]);
          gradient += load_gradient_f32(g_off + h(26u) + step * neurons + tgt) * w * pgain;
        }
      }
      let t_steps = tick_microsteps(b, tick);
      if ((vf & VNEXT_FLAG_SILENT_INNER_SPEECH) != 0u
          && local_step >= 1u
          && local_step + 1u < t_steps
          && source >= 384u
          && source < 640u
          && neurons >= 1648u) {
        let lane = (source - 384u) / 16u;
        gradient += load_gradient_f32(g_off + h(26u) + step * neurons + 1632u + lane)
          * bitcast<f32>(h(65u)) * 0.0625 * pgain;
      }
      if ((vf & VNEXT_FLAG_LEXICAL_MIRROR) != 0u
          && local_step >= 1u
          && local_step + 1u < t_steps
          && neurons >= 1872u) {
        let mirror_gain = bitcast<f32>(h(66u));
        let prev_state = step * neurons;
        if (source >= 1856u && source < 1872u) {
          let lane = source - 1856u;
          if (load_state_f32(s_off + h(22u) + prev_state + source) > 0.55) {
            gradient -= load_gradient_f32(g_off + h(26u) + step * neurons + 1632u + lane)
              * mirror_gain * pgain;
          }
          if (source < 1864u) {
            var best_val = 0.0;
            var best_k = 8u;
            for (var k = 0u; k < 8u; k++) {
              let ve = max(load_state_f32(s_off + h(22u) + prev_state + 1856u + k) - 0.55, 0.0);
              if (ve > best_val) {
                best_val = ve;
                best_k = k;
              }
            }
            if (best_val > 0.0 && source == 1856u + best_k) {
              var mirror_adj = 0.0;
              for (var ml = 0u; ml < 8u; ml++) {
                let readout = 0.5 * (
                  load_state_f32(s_off + h(22u) + prev_state + 1664u + ml * 2u)
                  + load_state_f32(s_off + h(22u) + prev_state + 1664u + ml * 2u + 1u)
                );
                mirror_adj += load_gradient_f32(g_off + h(26u) + step * neurons + 1864u + ml) * readout;
              }
              gradient += mirror_adj * mirror_gain * pgain;
            }
          }
        } else if (source >= 1664u && source < 1680u) {
          var vocal_gate = 0.0;
          for (var k = 0u; k < 8u; k++) {
            vocal_gate = max(vocal_gate, max(load_state_f32(s_off + h(22u) + prev_state + 1856u + k) - 0.55, 0.0));
          }
          if (vocal_gate > 0.0) {
            let ml = (source - 1664u) / 2u;
            gradient += load_gradient_f32(g_off + h(26u) + step * neurons + 1864u + ml)
              * mirror_gain * vocal_gate * 0.5 * pgain;
          }
        }
      }
      if ((vf & VNEXT_FLAG_KV_SCRATCHPAD) != 0u
          && source >= 1632u
          && source < 1648u
          && neurons >= 1680u) {
        let col_j = source - 1632u;
        let kv_tick_base = s_off + h(76u) + tick * VNEXT_KV_LEN;
        var kv_grad_q = 0.0;
        for (var row_i = 0u; row_i < 16u; row_i++) {
          kv_grad_q += load_gradient_f32(g_off + h(26u) + step * neurons + 1664u + row_i)
            * load_state_f32(kv_tick_base + row_i * 16u + col_j);
        }
        gradient += kv_grad_q * bitcast<f32>(h(69u)) * pgain;
      }
    }
  }
  let branch_begin = meta_words[h(47u) + source];
  let branch_end = meta_words[h(47u) + source + 1u];
  for (var cursor = branch_begin; cursor < branch_end; cursor++) {
    let branch = meta_words[h(48u) + cursor * 2u];
    let weight = bitcast<f32>(meta_words[h(48u) + cursor * 2u + 1u]);
    let excess = dendritic_excess(b, branch, step * neurons);
    if (excess <= 0.0) { continue; }
    let output = tanh(excess);
    let base = h(45u) + branch * 5u;
    let target_index = meta_words[base];
    gradient += load_gradient_f32(g_off + h(26u) + step * neurons + target_index)
      * pgain * bitcast<f32>(meta_words[base + 2u]) * (1.0 - output * output) * weight;
  }
  let index = g_off + h(24u) + step * neurons + source;
  store_gradient_f32(index, load_gradient_f32(index) + gradient);
}

@compute @workgroup_size(64)
fn backward_kv_reads(@builtin(global_invocation_id) gid:vec3<u32>) {
  let idx = gid.x;
  let b = gid.y;
  if (idx >= VNEXT_KV_LEN || b >= batch_size() || (vnext_flags() & VNEXT_FLAG_KV_SCRATCHPAD) == 0u) { return; }
  let step = h(7u);
  let tick = h(9u);
  if (tick >= room_ticks(b) || step < room_burn_in_steps(b) || !microstep_active(b, tick, h(8u))) { return; }
  let s_off = b * h(83u);
  let g_off = b * h(84u);
  let neurons = h(1u);
  let row_i = idx / 16u;
  let col_j = idx % 16u;
  let delta_i = load_gradient_f32(g_off + h(26u) + step * neurons + 1664u + row_i);
  let q_j = load_state_f32(s_off + h(22u) + step * neurons + 1632u + col_j);
  let g_idx = g_off + h(78u) + tick * VNEXT_KV_LEN + idx;
  let contrib = delta_i * bitcast<f32>(h(69u)) * q_j * projection_gain(b, tick);
  store_gradient_f32(g_idx, load_gradient_f32(g_idx) + contrib);
}

var<workgroup> kv_v_grad:array<f32,16>;
var<workgroup> kv_k_grad:array<f32,16>;
@compute @workgroup_size(64)
fn backward_kv_tick_update(
  @builtin(local_invocation_index) lane:u32,
  @builtin(workgroup_id) wid:vec3<u32>
) {
  let b = wid.y;
  if ((vnext_flags() & VNEXT_FLAG_KV_SCRATCHPAD) == 0u || b >= batch_size()) { return; }
  let step = h(7u);
  let tick = h(9u);
  if (tick + 1u >= room_ticks(b) || step < room_burn_in_steps(b)) { return; }
  let s_off = b * h(83u);
  let g_off = b * h(84u);
  let neurons = h(1u);
  let final_state = (tick + 1u) * h(4u) * neurons;
  let reset_act = load_state_f32(s_off + h(22u) + final_state + h(71u));
  if (reset_act > 0.5) { return; }
  let kv_decay = bitcast<f32>(h(67u));
  let kv_write_gain = bitcast<f32>(h(68u));
  let wg_act = load_state_f32(s_off + h(22u) + final_state + h(70u));
  let write_g = max(wg_act - 0.25, 0.0) * kv_write_gain;

  // Step 1: propagate dL/dKV[tick+1] -> dL/dKV[tick] across all 256 entries (64 lanes x 4)
  for (var m = 0u; m < 4u; m++) {
    let idx = lane + m * 64u;
    let row_i = idx / 16u;
    let col_j = idx % 16u;
    let prev_kv = load_state_f32(s_off + h(76u) + tick * VNEXT_KV_LEN + idx);
    let v_i = load_state_f32(s_off + h(22u) + final_state + 1616u + row_i);
    let k_j = load_state_f32(s_off + h(22u) + final_state + 1600u + col_j);
    let raw = prev_kv * kv_decay + write_g * v_i * k_j;
    if (raw > -2.0 && raw < 2.0) {
      let g_next = load_gradient_f32(g_off + h(78u) + (tick + 1u) * VNEXT_KV_LEN + idx);
      let g_prev_idx = g_off + h(78u) + tick * VNEXT_KV_LEN + idx;
      store_gradient_f32(g_prev_idx, load_gradient_f32(g_prev_idx) + g_next * kv_decay);
    }
  }
  workgroupBarrier();

  // Step 2: compute activation gradients for values (1616..1632) and keys (1600..1616)
  if (lane < 16u) {
    let row_i = lane;
    let v_i = load_state_f32(s_off + h(22u) + final_state + 1616u + row_i);
    var acc_v = 0.0;
    for (var col_j = 0u; col_j < 16u; col_j++) {
      let idx = row_i * 16u + col_j;
      let prev_kv = load_state_f32(s_off + h(76u) + tick * VNEXT_KV_LEN + idx);
      let k_j = load_state_f32(s_off + h(22u) + final_state + 1600u + col_j);
      let raw = prev_kv * kv_decay + write_g * v_i * k_j;
      if (raw > -2.0 && raw < 2.0) {
        let g_next = load_gradient_f32(g_off + h(78u) + (tick + 1u) * VNEXT_KV_LEN + idx);
        acc_v += g_next * write_g * k_j;
      }
    }
    kv_v_grad[row_i] = acc_v;
  } else if (lane < 32u) {
    let col_j = lane - 16u;
    let k_j = load_state_f32(s_off + h(22u) + final_state + 1600u + col_j);
    var acc_k = 0.0;
    for (var row_i = 0u; row_i < 16u; row_i++) {
      let idx = row_i * 16u + col_j;
      let prev_kv = load_state_f32(s_off + h(76u) + tick * VNEXT_KV_LEN + idx);
      let v_i = load_state_f32(s_off + h(22u) + final_state + 1616u + row_i);
      let raw = prev_kv * kv_decay + write_g * v_i * k_j;
      if (raw > -2.0 && raw < 2.0) {
        let g_next = load_gradient_f32(g_off + h(78u) + (tick + 1u) * VNEXT_KV_LEN + idx);
        acc_k += g_next * write_g * v_i;
      }
    }
    kv_k_grad[col_j] = acc_k;
  }
  workgroupBarrier();

  // Step 3: deterministic race-free scatter-add into activation gradients (handles arbitrary write_gate ID!)
  if (lane == 0u) {
    for (var i = 0u; i < 16u; i++) {
      let av_idx = g_off + h(24u) + final_state + 1616u + i;
      store_gradient_f32(av_idx, load_gradient_f32(av_idx) + kv_v_grad[i]);
      let ak_idx = g_off + h(24u) + final_state + 1600u + i;
      store_gradient_f32(ak_idx, load_gradient_f32(ak_idx) + kv_k_grad[i]);
    }
    if (wg_act > 0.25) {
      var acc_wg = 0.0;
      for (var row_i = 0u; row_i < 16u; row_i++) {
        let v_i = load_state_f32(s_off + h(22u) + final_state + 1616u + row_i);
        for (var col_j = 0u; col_j < 16u; col_j++) {
          let idx = row_i * 16u + col_j;
          let prev_kv = load_state_f32(s_off + h(76u) + tick * VNEXT_KV_LEN + idx);
          let k_j = load_state_f32(s_off + h(22u) + final_state + 1600u + col_j);
          let raw = prev_kv * kv_decay + write_g * v_i * k_j;
          if (raw > -2.0 && raw < 2.0) {
            let g_next = load_gradient_f32(g_off + h(78u) + (tick + 1u) * VNEXT_KV_LEN + idx);
            acc_wg += g_next * kv_write_gain * v_i * k_j;
          }
        }
      }
      let awg_idx = g_off + h(24u) + final_state + h(70u);
      store_gradient_f32(awg_idx, load_gradient_f32(awg_idx) + acc_wg);
    }
  }
}

@compute @workgroup_size(64)
fn recurrent_weight_gradients(@builtin(global_invocation_id) gid:vec3<u32>) {
  let synapse = gid.x;
  if (synapse >= h(2u) || synapse_word(synapse, 2u) != SYNAPSE_RECURRENT) { return; }
  let source = synapse_word(synapse, 0u);
  let target_index = synapse_word(synapse, 1u);
  let cadence = synapse_word(synapse, 3u);
  let bs = batch_size();
  var gradient = 0.0;
  for (var b = 0u; b < bs; b++) {
    let s_off = b * h(83u);
    let g_off = b * h(84u);
    let start_step = room_burn_in_steps(b);
    let end_step = room_ticks(b) * h(4u);
    var room_gradient = 0.0;
    for (var step = start_step; step < end_step; step++) {
      let tick = step / h(4u);
      let local_step = step % h(4u);
      if (!microstep_active(b, tick, local_step) || !route_enabled(b, tick, synapse) || !route_fires(cadence, local_step)) { continue; }
      room_gradient += load_gradient_f32(g_off + h(26u) + step * h(1u) + target_index)
        * load_state_f32(s_off + h(22u) + step * h(1u) + source) * projection_gain(b, tick);
    }
    gradient += room_gradient;
  }
  store_gradient_f32(h(27u) + synapse, gradient);
}

@compute @workgroup_size(64)
fn candidate_weight_gradients(@builtin(global_invocation_id) gid:vec3<u32>) {
  let synapse = gid.x;
  if (synapse >= h(2u) || synapse_word(synapse, 2u) != SYNAPSE_DECODER) { return; }
  let head = synapse_word(synapse, 4u);
  if (head != 1u && head != 2u && head != 4u) { return; }
  let source = synapse_word(synapse, 0u);
  let family = synapse_word(synapse, 5u);
  let lane = synapse_word(synapse, 6u);
  let bs = batch_size();
  var gradient = 0.0;
  for (var b = 0u; b < bs; b++) {
    let s_off = b * h(83u);
    let start_tick = room_burn_in_steps(b) / h(4u);
    let end_tick = room_ticks(b);
    var room_gradient = 0.0;
    for (var tick = start_tick; tick < end_tick; tick++) {
      let final_state = (tick + 1u) * h(4u) * h(1u);
      for (var candidate = 0u; candidate < h(51u); candidate++) {
        if (candidate_field(b, tick, candidate, 0u) == 0u || candidate_field(b, tick, candidate, 1u) != family) { continue; }
        if (head == 1u) {
          room_gradient += candidate_adjoint(b, tick, candidate) * load_state_f32(s_off + h(22u) + final_state + source) * candidate_input(b, tick, candidate, lane);
        } else if (h(41u) != 0u) {
          room_gradient += candidate_adjoint(b, tick, candidate) * auxiliary_gate(b, tick, candidate, head) * candidate_input(b, tick, candidate, lane);
        }
      }
    }
    gradient += room_gradient;
  }
  store_gradient_f32(h(27u) + synapse, gradient);
}

@compute @workgroup_size(64)
fn speech_weight_gradients(@builtin(global_invocation_id) gid:vec3<u32>) {
  let synapse = gid.x;
  if (synapse >= h(2u)
      || synapse_word(synapse, 2u) != SYNAPSE_DECODER
      || synapse_word(synapse, 4u) != DECODER_SPEECH_PAYLOAD) { return; }
  let source = synapse_word(synapse, 0u);
  let target_neuron = synapse_word(synapse, 1u);
  var gradient = 0.0;
  if (h(52u) == 1u) {
    let output = target_neuron - h(37u);
    let bs = batch_size();
    for (var b = 0u; b < bs; b++) {
      let s_off = b * h(83u);
      let g_off = b * h(84u);
      let o_off = b * h(85u);
      let sd_base = g_off + speech_deltas_base();
      let end_tick = room_ticks(b);
      var room_gradient = 0.0;
      for (var tick = 0u; tick < end_tick; tick++) {
        for (var step=0u; step<6u; step++) {
          let lane=source-(h(37u)-32u);
          var input=load_state_f32(s_off+h(22u)+(tick+1u)*h(4u)*h(1u)+source);
          if (step>0u && lane>=18u) { input=tanh(load_output_f32(o_off+h(40u)+(tick*6u+step-1u)*32u+lane)); }
          room_gradient+=load_gradient_f32(sd_base+(tick*6u+step)*32u+output)*input;
        }
      }
      gradient += room_gradient;
    }
    store_gradient_f32(h(27u) + synapse, gradient);
    return;
  }
  for (var tick = 0u; tick < h(5u); tick++) {
    if (candidate_word(tick, 28u) == 0u
        || h(37u) + candidate_word(tick, 29u) != target_neuron) { continue; }
    let observed = load_output_f32(h(40u) + tick);
    let expected = bitcast<f32>(candidate_word(tick, 30u));
    let loss_weight = bitcast<f32>(candidate_word(tick, 31u));
    let logit_gradient = 2.0 * loss_weight * (observed - expected) / loss_denominator();
    let final_state = (tick + 1u) * h(4u) * h(1u);
    gradient += logit_gradient * load_state_f32(h(22u) + final_state + source);
  }
  store_gradient_f32(h(27u) + synapse, gradient);
}

var<workgroup> norm_partial:array<f32,64>;
@compute @workgroup_size(64)
fn reduce_gradient_norm(@builtin(local_invocation_index) lane:u32) {
  var squared = 0.0;
  for (var synapse = lane; synapse < h(2u); synapse += 64u) {
    if (trainable_mask[synapse] == 0u) { continue; }
    let gradient = load_gradient_f32(h(27u) + synapse);
    squared += gradient * gradient;
  }
  norm_partial[lane] = squared;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) { norm_partial[lane] += norm_partial[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) { store_output_f32(h(29u) + 2u, sqrt(max(norm_partial[0], 0.0))); }
}

fn adam_proposal(synapse:u32) -> vec3<f32> {
  let learning_rate = bitcast<f32>(h(31u));
  let beta1 = bitcast<f32>(h(32u));
  let beta2 = bitcast<f32>(h(33u));
  let epsilon = bitcast<f32>(h(34u));
  let weight_decay = bitcast<f32>(h(35u));
  let gradient_clip = bitcast<f32>(h(36u));
  let norm = load_output_f32(h(29u) + 2u);
  let scale = select(1.0, gradient_clip / norm, norm > gradient_clip && norm > 0.0);
  let gradient = load_gradient_f32(h(27u) + synapse) * scale;
  let old_m = load_optimizer_f32(synapse);
  let old_v = load_optimizer_f32(h(30u) + synapse);
  let next_m = beta1 * old_m + (1.0 - beta1) * gradient;
  let next_v = beta2 * old_v + (1.0 - beta2) * gradient * gradient;
  // Frozen weights retain both their moments and their own update age.
  // Global optimizer steps count batches, not participation in those batches.
  let step = f32(min(optimizer_words[h(62u) + synapse], 0xfffffffeu) + 1u);
  let corrected_m = next_m / (1.0 - pow(beta1, step));
  let corrected_v = next_v / (1.0 - pow(beta2, step));
  let old_weight = load_weight_f32(synapse);
  var next_weight = old_weight - learning_rate
    * (corrected_m / (sqrt(corrected_v) + epsilon) + weight_decay * old_weight);
  let sign_policy = synapse_word(synapse, 7u);
  if (sign_policy == 1u && next_weight >= 0.0) { next_weight = -0.0001; }
  if (sign_policy == 2u && next_weight < 0.0) { next_weight = 0.0001; }
  return vec3<f32>(next_weight, next_m, next_v);
}

// Each workgroup lane scans a disjoint subset of active candidate records.
// Do not rely on finite gradients: saturation can hide an invalid raw sum.
fn plan_two_forward_invalid(lane:u32) -> bool {
  if (h(0u) != 2u) { return false; }
  let bs = batch_size();
  for (var b = 0u; b < bs; b++) {
    let o_off = b * h(85u);
    let limit = room_ticks(b) * h(51u);
    for (var index = lane; index < limit; index += 64u) {
      let tick = index / h(51u);
      let candidate = index % h(51u);
      if (candidate_field(b, tick, candidate, 0u) == 0u) { continue; }
      if (!finite(load_output_f32(o_off + h(28u) + index))
          || !finite(load_output_f32(o_off + h(58u) + index))
          || !finite(load_output_f32(o_off + h(59u) + index))) { return true; }
    }
  }
  return false;
}

var<workgroup> adam_invalid:array<u32,64>;
@compute @workgroup_size(64)
fn validate_accumulation(@builtin(local_invocation_index) lane:u32) {
  var invalid = select(0u, 1u, plan_two_forward_invalid(lane));
  if (!finite(load_output_f32(h(29u) + 2u))) { invalid = 1u; }
  for (var synapse = lane; synapse < h(2u); synapse += 64u) {
    if (trainable_mask[synapse] == 0u) { continue; }
    let next = load_gradient_f32(h(60u) + synapse)
      + bitcast<f32>(h(61u)) * load_gradient_f32(h(27u) + synapse);
    if (!finite(next)) { invalid = 1u; }
  }
  adam_invalid[lane] = invalid;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) { adam_invalid[lane] |= adam_invalid[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) { store_output_f32(h(29u) + 3u, select(1.0, 0.0, adam_invalid[0] != 0u)); }
}

@compute @workgroup_size(64)
fn accumulate_weight_gradients(@builtin(global_invocation_id) gid:vec3<u32>) {
  let synapse = gid.x;
  if (synapse >= h(2u) || trainable_mask[synapse] == 0u || load_output_f32(h(29u) + 3u) != 1.0) { return; }
  store_gradient_f32(h(60u) + synapse, load_gradient_f32(h(60u) + synapse)
    + bitcast<f32>(h(61u)) * load_gradient_f32(h(27u) + synapse));
}

@compute @workgroup_size(64)
fn validate_adamw(@builtin(local_invocation_index) lane:u32) {
  var invalid = select(0u, 1u, plan_two_forward_invalid(lane));
  if (!finite(load_output_f32(h(29u) + 2u))) { invalid = 1u; }
  for (var synapse = lane; synapse < h(2u); synapse += 64u) {
    if (trainable_mask[synapse] == 0u) { continue; }
    if (optimizer_words[h(62u) + synapse] == 0xffffffffu) { invalid = 1u; }
    let next = adam_proposal(synapse);
    if (!finite(next.x) || !finite(next.y) || !finite(next.z)) { invalid = 1u; }
  }
  adam_invalid[lane] = invalid;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) { adam_invalid[lane] |= adam_invalid[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) { store_output_f32(h(29u) + 3u, select(1.0, 0.0, adam_invalid[0] != 0u)); }
}

@compute @workgroup_size(64)
fn apply_adamw(@builtin(global_invocation_id) gid:vec3<u32>) {
  let synapse = gid.x;
  if (synapse >= h(2u) || trainable_mask[synapse] == 0u || load_output_f32(h(29u) + 3u) != 1.0) { return; }
  let next = adam_proposal(synapse);
  store_optimizer_f32(synapse, next.y);
  store_optimizer_f32(h(30u) + synapse, next.z);
  store_weight_f32(synapse, next.x);
  optimizer_words[h(62u) + synapse] += 1u;
}
