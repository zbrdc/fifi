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

constexpr bool str_eq(const char *a, const char *b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}

constexpr bool vec_enabled(const char *value) {
    return str_eq(value, "1");
}

constexpr PollMode parse_poll_mode(const char *value) {
    return (str_eq(value, "1") || str_eq(value, "adaptive"))
               ? PollMode::Adaptive
               : PollMode::Spin;
}

constexpr MultiblockMode parse_multiblock_mode(const char *value) {
    if (str_eq(value, "1")) {
        return MultiblockMode::On;
    }
    if (str_eq(value, "auto")) {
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
    const int sm_cap =
        (sm_count > 0 && sm_count < kMaxBlocks) ? sm_count : kMaxBlocks;
    return blocks < sm_cap ? blocks : sm_cap;
}

constexpr int payload_blocks(int count, bool enabled) {
    return payload_blocks_for_device(
        count, 0, enabled ? MultiblockMode::On : MultiblockMode::Off);
}

static_assert(!vec_enabled(nullptr) && !vec_enabled("0") && vec_enabled("1"),
              "vectorization remains opt-in for controlled baseline A/B");
static_assert(parse_poll_mode(nullptr) == PollMode::Spin &&
                  parse_poll_mode("spin") == PollMode::Spin &&
                  parse_poll_mode("0") == PollMode::Spin &&
                  parse_poll_mode("1") == PollMode::Adaptive &&
                  parse_poll_mode("adaptive") == PollMode::Adaptive,
              "poll mode preserves spin baseline and adaptive opt-in");
static_assert(parse_multiblock_mode(nullptr) == MultiblockMode::Off &&
                  parse_multiblock_mode("0") == MultiblockMode::Off &&
                  parse_multiblock_mode("1") == MultiblockMode::On &&
                  parse_multiblock_mode("auto") == MultiblockMode::Auto,
              "multiblock parser covers off, on, and capability-aware auto");
static_assert(payload_blocks_for_device(2048, 28, MultiblockMode::On) == 1,
              "single block up to kValuesPerBlock");
static_assert(payload_blocks_for_device(2049, 28, MultiblockMode::Off) == 1,
              "baseline off keeps single block");
static_assert(payload_blocks_for_device(262144, 28, MultiblockMode::Auto) == 28,
              "RTX 3060 (28 SMs) caps blocks at SM count");
static_assert(payload_blocks_for_device(262144, 68, MultiblockMode::Auto) == 64,
              "RTX 3080 (68 SMs) caps blocks at kMaxBlocks");
static_assert(payload_blocks_for_device(8192, 68, MultiblockMode::On) == 4,
              "small multiblock payload scales linearly");

} // namespace fifi_ring
