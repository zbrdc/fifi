#pragma once

// Host-only launch and polling policies for peer_ring.cu; callers validate
// payload bounds and 16-byte alignment before launching.
namespace fifi_ring {

constexpr int kValuesPerBlock = 256 * 8;
constexpr int kMaxBlocks = 64;

enum class MultiblockMode : int {
    Off = 0,
    On = 1,
    Auto = 2,
};

enum class PollMode : int {
    Spin = 0,
    Adaptive = 1,
};

constexpr char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

constexpr bool str_eq_exact(const char *value, const char *target) {
    if (value == nullptr || target == nullptr) {
        return false;
    }
    while (*target != '\0') {
        if (*value != *target) {
            return false;
        }
        ++value;
        ++target;
    }
    return *value == '\0';
}

constexpr bool str_eq_trimmed_ci(const char *value, const char *target_lower) {
    if (value == nullptr || target_lower == nullptr) {
        return false;
    }
    while (*value != '\0' && is_ascii_space(*value)) {
        ++value;
    }
    while (*target_lower != '\0') {
        if (*value == '\0' || ascii_lower(*value) != *target_lower) {
            return false;
        }
        ++value;
        ++target_lower;
    }
    while (*value != '\0' && is_ascii_space(*value)) {
        ++value;
    }
    return *value == '\0';
}

// Opt-in vectorized copy/sum (`1`/`true`/`on`/`yes`); unset or rollback stays scalar baseline.
constexpr bool vec_enabled(const char *value) {
    return str_eq_trimmed_ci(value, "1") || str_eq_trimmed_ci(value, "true") ||
           str_eq_trimmed_ci(value, "on") || str_eq_trimmed_ci(value, "yes");
}

// Opt-in adaptive polling (`1`/`adaptive`/`true`/`on`/`yes`); unset/rollback stays Spin baseline.
constexpr PollMode parse_poll_mode(const char *value) {
    return (str_eq_trimmed_ci(value, "1") ||
            str_eq_trimmed_ci(value, "adaptive") ||
            str_eq_trimmed_ci(value, "true") ||
            str_eq_trimmed_ci(value, "on") || str_eq_trimmed_ci(value, "yes"))
               ? PollMode::Adaptive
               : PollMode::Spin;
}

// Opt-in multiblock execution (`1` uncapped up to kMaxBlocks, `auto` SM-capped); unset/0 is Off.
// Preserves the historical exact-"1" gate so stray whitespace/booleans never enable multiblock.
constexpr MultiblockMode parse_multiblock_mode(const char *value) {
    if (str_eq_exact(value, "1")) {
        return MultiblockMode::On;
    }
    if (str_eq_trimmed_ci(value, "auto")) {
        return MultiblockMode::Auto;
    }
    return MultiblockMode::Off;
}

constexpr bool multiblock_enabled(const char *value) {
    return parse_multiblock_mode(value) != MultiblockMode::Off;
}

constexpr int payload_blocks_for_device(int count, int sm_count,
                                        MultiblockMode mode) {
    if (mode == MultiblockMode::Off || count <= kValuesPerBlock) {
        return 1;
    }
    const int blocks = (count + kValuesPerBlock - 1) / kValuesPerBlock;
    if (mode == MultiblockMode::Auto && sm_count > 0 && sm_count < kMaxBlocks) {
        return blocks < sm_count ? blocks : sm_count;
    }
    return blocks < kMaxBlocks ? blocks : kMaxBlocks;
}

constexpr int payload_blocks(int count, bool enabled) {
    return payload_blocks_for_device(
        count, 0, enabled ? MultiblockMode::On : MultiblockMode::Off);
}

// Align the second region of a paired exchange to 8 values (16 B in f16, 32 B
// in f32) so both regions inside one mailbox slot keep 16-byte alignment.
constexpr int pair_b_offset(int count_a) {
    return (count_a + 7) & ~7;
}

constexpr bool pair_payload_fits(int count_a, int count_b, int max_values) {
    return count_a > 0 && count_b > 0 && count_a <= max_values &&
           count_b <= max_values && pair_b_offset(count_a) <= max_values - count_b;
}

constexpr int pair_payload_values(int count_a, int count_b) {
    return pair_b_offset(count_a) + count_b;
}

static_assert(pair_b_offset(1) == 8 && (pair_b_offset(17) & 7) == 0,
              "second region offset stays 8-element aligned");
static_assert(pair_payload_values(16384, 2048) == 18432,
              "Qwen3.6 top_k=8 expert_down + shared_out fits without gap");
static_assert(!pair_payload_fits((1 << 20), 1, (1 << 20)),
              "pair payload rejects boundary overflow cleanly");

static_assert(!vec_enabled(nullptr) && vec_enabled("1") && vec_enabled(" YES ") &&
                  !vec_enabled("0") && !vec_enabled("false") && !vec_enabled("off"),
              "vectorization stays opt-in default-off with explicit rollback");
static_assert(parse_poll_mode(nullptr) == PollMode::Spin &&
                  parse_poll_mode("spin") == PollMode::Spin &&
                  parse_poll_mode("0") == PollMode::Spin &&
                  parse_poll_mode("1") == PollMode::Adaptive &&
                  parse_poll_mode(" adaptive ") == PollMode::Adaptive,
              "poll mode preserves spin baseline and adaptive opt-in");
static_assert(parse_multiblock_mode(nullptr) == MultiblockMode::Off &&
                  parse_multiblock_mode("0") == MultiblockMode::Off &&
                  parse_multiblock_mode("1") == MultiblockMode::On &&
                  parse_multiblock_mode(" auto ") == MultiblockMode::Auto,
              "multiblock parser covers off, on, and capability-aware auto");
static_assert(payload_blocks_for_device(2048, 28, MultiblockMode::On) == 1,
              "single block up to kValuesPerBlock");
static_assert(payload_blocks_for_device(2049, 28, MultiblockMode::Off) == 1,
              "baseline off keeps single block");
static_assert(payload_blocks_for_device(262144, 28, MultiblockMode::Auto) == 28,
              "RTX 3060 (28 SMs) caps blocks at SM count");
static_assert(payload_blocks_for_device(262144, 68, MultiblockMode::Auto) == 64,
              "RTX 3080 (68 SMs) caps blocks at kMaxBlocks");
static_assert(payload_blocks_for_device(262144, 28, MultiblockMode::On) == 64,
              "exact=1 mode scales up to kMaxBlocks without SM cap");
static_assert(payload_blocks_for_device(8192, 68, MultiblockMode::On) == 4,
              "small multiblock payload scales linearly");

} // namespace fifi_ring
