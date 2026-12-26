#pragma once

#include <cstdio>
#include <cstdlib>

namespace fifi_cuda_env {

inline bool eq_ascii_ci(const char *s, const char *lit) {
    while (*s != '\0' && *lit != '\0') {
        char a = *s++;
        char b = *lit++;
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + ('a' - 'A'));
        if (a != b) return false;
    }
    return *s == '\0' && *lit == '\0';
}

constexpr bool eq_ascii_ci_trimmed(const char *s, const char *lit) {
    int i = 0;
    while (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') ++i;
    int j = 0;
    while (s[i] != '\0' && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r' &&
           lit[j] != '\0') {
        char a = s[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + ('a' - 'A'));
        if (a != lit[j]) return false;
        ++i;
        ++j;
    }
    if (lit[j] != '\0') return false;
    while (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') ++i;
    return s[i] == '\0';
}

// Pure constexpr tri-state selector for capability-scoped sm_80+ CUDA paths
// (mirrors parse_tri_state_named without stderr I/O):
// - cc_major < 8 -> false (explicit opt-in never bypasses architecture floor)
// - nullptr -> cc_major == 8 && cc_minor == 6
// - trimmed ASCII case-insensitive "1"/"true"/"on" -> true
// - trimmed ASCII case-insensitive "0"/"false"/"off" -> false
// - any other set value (empty, whitespace, unknown) -> false (fail closed).
constexpr bool tri_state_sm86_default_selected(const char *raw, int cc_major, int cc_minor) {
    if (cc_major < 8) return false;
    if (raw == nullptr) return cc_major == 8 && cc_minor == 6;
    if (eq_ascii_ci_trimmed(raw, "1") || eq_ascii_ci_trimmed(raw, "true") ||
        eq_ascii_ci_trimmed(raw, "on")) {
        return true;
    }
    return false;
}

// Fail-safe default-on rollback switch matching engine/src/env_switch.rs::env_allows_value
// plus strict recognized disable tokens ("0", "false", "off") per env_switch_vectors.json:
// - nullptr / genuinely unset -> true (automatic default), no diagnostic
// - trimmed ASCII case-insensitive "1", "true", or "on" -> true, no diagnostic
// - trimmed ASCII case-insensitive "0", "false", or "off" -> false, no diagnostic
// - any other set value (empty, whitespace, "yes", multi-word, unknown word, or overlong >= 16 B)
//   -> emits a stderr diagnostic naming `name` and rolls back fail-safe (returns false).
inline bool parse_default_on_named(const char *name, const char *raw) {
    if (raw == nullptr) return true;
    const char *p = raw;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    char buf[16];
    int n = 0;
    bool malformed = false;
    while (p[n] != '\0' && p[n] != ' ' && p[n] != '\t' && p[n] != '\n' && p[n] != '\r') {
        if (n + 1 >= (int)sizeof(buf)) {
            malformed = true;
            break;
        }
        buf[n] = p[n];
        ++n;
    }
    buf[n] = '\0';
    if (!malformed) {
        const char *tail = p + n;
        while (*tail == ' ' || *tail == '\t' || *tail == '\n' || *tail == '\r') ++tail;
        if (*tail != '\0') {
            malformed = true;
        }
    }
    if (!malformed && (eq_ascii_ci(buf, "1") || eq_ascii_ci(buf, "true") || eq_ascii_ci(buf, "on"))) {
        return true;
    }
    if (!malformed && (eq_ascii_ci(buf, "0") || eq_ascii_ci(buf, "false") ||
                       eq_ascii_ci(buf, "off"))) {
        return false;
    }
    std::fprintf(
        stderr,
        "fifi: warning: %s: unrecognized switch value \"%s\" (expected 1/true/on or 0/false/off); rolling back fail-safe\n",
        name != nullptr ? name : "FIFI_CUDA_SWITCH",
        raw);
    return false;
}

inline bool parse_default_on(const char *raw) {
    return parse_default_on_named("FIFI_CUDA_SWITCH", raw);
}

// Fail-closed opt-in switch for experimental CUDA kernel paths:
// - nullptr / genuinely unset -> false (default-off until qualified), no diagnostic
// - trimmed ASCII case-insensitive "1", "true", or "on" -> true, no diagnostic
// - trimmed ASCII case-insensitive "0", "false", or "off" -> false, no diagnostic
// - any other set value -> emits a stderr diagnostic naming `name` and fails closed (false).
inline bool parse_default_off_named(const char *name, const char *raw) {
    if (raw == nullptr) return false;
    return parse_default_on_named(name, raw);
}

enum class SwitchOverride : int {
    ForceOff = -1,
    Unset = 0,
    ForceOn = 1,
};

// Tri-state override for capability-scoped automatic CUDA switches (`env_override.unwrap_or(default)`):
// - nullptr / genuinely unset -> SwitchOverride::Unset (caller applies hardware-qualified default)
// - trimmed ASCII case-insensitive "1", "true", or "on" -> SwitchOverride::ForceOn
// - trimmed ASCII case-insensitive "0", "false", or "off" -> SwitchOverride::ForceOff
// - any other set value -> emits a stderr diagnostic naming `name` and fails closed (ForceOff).
inline SwitchOverride parse_tri_state_named(const char *name, const char *raw) {
    if (raw == nullptr) return SwitchOverride::Unset;
    return parse_default_on_named(name, raw) ? SwitchOverride::ForceOn : SwitchOverride::ForceOff;
}


// Read-once-per-call-site helper enforcing once-only evaluation and diagnostic reporting.
struct DefaultOnSwitchCache {
    bool initialized = false;
    bool value = true;

    bool eval_once(const char *name, const char *raw) {
        if (!initialized) {
            value = parse_default_on_named(name, raw);
            initialized = true;
        }
        return value;
    }
};

}  // namespace fifi_cuda_env
