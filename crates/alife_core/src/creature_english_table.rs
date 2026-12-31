//! Static 256-codebook Creature English vocabulary and 8-bit directive/polarity role masks.

// Position is the token ABI. The gap between ranges belongs to learned dialect aliases.
const ROOTS: [&str; 128] = [
    "food", "toy", "creature", "obstacle", "look", "approach", "retreat", "eat", "get", "rest", "hungry", "tired",
    "play", "ball", "root", "fruit", "seed", "activity", "stay", "come", "take", "give", "stop", "drop", "safe",
    "bell", "button", "table", "key", "bridge", "door", "rattle", "sharp", "stone", "thorn", "block", "gate", "box",
    "tunnel", "lantern", "drum", "rope", "stick", "trap", "lever", "burn", "fire", "smoke", "toxin", "poison", "bad",
    "hot", "wall", "bed", "danger", "pain", "fish", "grain", "leaf", "cup", "grass", "mushroom", "warm", "cold",
    "dark", "hurt", "sick", "plant", "juice", "meat", "milk", "bright", "herb", "water", "shelter", "honey", "sweet",
    "nectar", "egg", "nut", "bread", "berry", "cheese", "apple", "meal", "bowl", "flower", "nest", "full", "calm",
    "brave", "strong", "bored", "shy", "curious", "weak", "scared", "excited", "angry", "sad", "thirsty", "happy",
    "healthy", "sleepy", "outside", "right", "forward", "inside", "slow", "near", "there", "here", "fast", "back",
    "left", "down", "far", "up", "big", "small", "where", "not", "no", "yes", "why", "what", "who", "good",
];
const EXTENDED: [&str; 63] = [
    "love", "me", "you", "teacher", "friend", "they", "we", "share", "hold", "find", "carry", "follow", "peer",
    "close", "open", "touch", "pull", "push", "fear", "stranger", "hide", "trust", "wait", "help", "awake", "alive",
    "parent", "bring", "speak", "learn", "seek", "baby", "yellow", "all", "now", "again", "more", "less", "later",
    "which", "go", "light", "blue", "heavy", "jump", "turn", "white", "hard", "ouch", "none", "catch", "sniff",
    "black", "red", "purple", "orange", "green", "soft", "how", "sleep", "new", "drink", "buddy",
];

pub const CREATURE_ENGLISH_VOCABULARY_V2: &[(&str, u16)] = &{
    let mut words = [("", 0); ROOTS.len() + EXTENDED.len()];
    let mut i = 0;
    while i < words.len() {
        words[i] = if i < ROOTS.len() {
            (ROOTS[i], 1 + i as u16)
        } else {
            let offset = i - ROOTS.len();
            (EXTENDED[offset], 193 + offset as u16)
        };
        i += 1;
    }
    words
};

/// 8-bit shift-invariant directive/polarity role mask per token ID (`0..256`).
pub const CREATURE_ENGLISH_ROLE_MASKS: [u8; 256] = [
    0, 0, 0, 0, 0, 2, 4, 8, 32, 1, 128, 0, 128, 32, 0, 0, 0, 0, 0, 128, 4, 1, 64, 16, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 0, 8, 8, 16, 8, 0, 0, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 4, 0, 0, 4,
    0, 4, 0, 8, 0, 0, 8, 0, 0, 0, 2, 16, 16, 0, 128, 2, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64, 1, 1, 1, 4, 0, 32, 32, 32, 32, 32, 0, 0, 8, 0, 128, 0, 0, 0, 0, 1,
    0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 128, 4, 0, 0, 0, 32, 0, 0, 0, 8, 16, 1, 2, 0, 0, 0, 0, 0, 0, 128, 128, 0, 32, 0,
];
