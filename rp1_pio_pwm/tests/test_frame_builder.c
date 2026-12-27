#include "../rp1_servo_pwm.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint64_t total_cycles(const uint32_t *words, size_t nwords) {
    assert(nwords >= 2 && (nwords % 2) == 0);
    uint64_t sum = 0;
    for (size_t i = 0; i < nwords; i += 2) {
        sum += (uint64_t)words[i + 1] + RP1_PWM_EVENT_OVERHEAD;
    }
    return sum;
}

static uint64_t high_cycles_for_pin(const uint32_t *words, size_t nwords, uint32_t pin) {
    uint64_t sum = 0;
    for (size_t i = 0; i < nwords; i += 2) {
        if (words[i] & (1u << pin)) {
            sum += (uint64_t)words[i + 1] + RP1_PWM_EVENT_OVERHEAD;
        }
    }
    return sum;
}

static void check_invariants(const uint32_t *words, size_t nwords, uint32_t allowed_mask, uint64_t expected_period_cycles) {
    assert(nwords >= 2 && (nwords % 2) == 0);
    /* Total period must be exact */
    assert(total_cycles(words, nwords) == expected_period_cycles);
    /* Final event must drive all pins LOW */
    assert(words[nwords - 2] == 0u);
    /* Never drive any pin outside allowed_mask */
    for (size_t i = 0; i < nwords; i += 2) {
        assert((words[i] & ~allowed_mask) == 0u);
    }
}

int main(void) {
    const uint32_t mask = RP1_PWM_PRINTPUPPER_PIN_MASK;
    const uint32_t pins[12] = {5, 6, 16, 17, 19, 20, 21, 22, 23, 24, 25, 27};
    const uint32_t period_us = 10000;
    const uint32_t ticks_per_us = RP1_PWM_TICKS_PER_US;
    const uint64_t period_cycles = (uint64_t)period_us * ticks_per_us;

    uint32_t pulses[RP1_PWM_MAX_GPIO];
    uint32_t words[RP1_PWM_MAX_FRAME_WORDS];
    uint64_t clamps = 0;

    /* Test 1: All zeros (disabled) */
    memset(pulses, 0, sizeof(pulses));
    size_t n = rp1_pwm_build_frame(pulses, mask, period_us, 500, 2500, ticks_per_us, words, RP1_PWM_MAX_FRAME_WORDS, &clamps);
    assert(n == 2);
    check_invariants(words, n, mask, period_cycles);
    assert(clamps == 0);

    /* Test 2: All 12 channels identical (1500 us neutral) -> merged into 2 events (4 words) */
    for (int i = 0; i < 12; i++) pulses[pins[i]] = 1500;
    n = rp1_pwm_build_frame(pulses, mask, period_us, 500, 2500, ticks_per_us, words, RP1_PWM_MAX_FRAME_WORDS, &clamps);
    assert(n == 4);
    check_invariants(words, n, mask, period_cycles);
    for (int i = 0; i < 12; i++) {
        assert(high_cycles_for_pin(words, n, pins[i]) == 1500u * ticks_per_us);
    }

    /* Test 3: All 12 channels distinct, including 1 us adjacent steps */
    uint32_t test_widths[12] = {500, 501, 502, 1000, 1499, 1500, 1501, 1800, 2000, 2498, 2499, 2500};
    memset(pulses, 0, sizeof(pulses));
    for (int i = 0; i < 12; i++) pulses[pins[i]] = test_widths[i];
    n = rp1_pwm_build_frame(pulses, mask, period_us, 500, 2500, ticks_per_us, words, RP1_PWM_MAX_FRAME_WORDS, &clamps);
    assert(n == 26); /* 12 distinct falling edges + 1 tail = 13 events = 26 words */
    check_invariants(words, n, mask, period_cycles);
    for (int i = 0; i < 12; i++) {
        assert(high_cycles_for_pin(words, n, pins[i]) == test_widths[i] * ticks_per_us);
    }

    /* Test 4: Out-of-range clamping and forbidden pins (GPIO 0, 1 LED pins) ignored */
    memset(pulses, 0, sizeof(pulses));
    clamps = 0;
    pulses[0] = 1500;  /* LED_GREEN - must be ignored */
    pulses[1] = 1500;  /* LED_BLUE  - must be ignored */
    pulses[5] = 100;   /* Below min -> clamped to 500 */
    pulses[6] = 499;   /* Below min -> clamped to 500 */
    pulses[16] = 2501; /* Above max -> clamped to 2500 */
    pulses[17] = 9000; /* Above max -> clamped to 2500 */
    n = rp1_pwm_build_frame(pulses, mask, period_us, 500, 2500, ticks_per_us, words, RP1_PWM_MAX_FRAME_WORDS, &clamps);
    check_invariants(words, n, mask, period_cycles);
    assert(clamps == 4);
    assert(high_cycles_for_pin(words, n, 0) == 0);
    assert(high_cycles_for_pin(words, n, 1) == 0);
    assert(high_cycles_for_pin(words, n, 5) == 500u * ticks_per_us);
    assert(high_cycles_for_pin(words, n, 6) == 500u * ticks_per_us);
    assert(high_cycles_for_pin(words, n, 16) == 2500u * ticks_per_us);
    assert(high_cycles_for_pin(words, n, 17) == 2500u * ticks_per_us);

    /* Test 5: 50 Hz (20000 us period) */
    memset(pulses, 0, sizeof(pulses));
    for (int i = 0; i < 12; i++) pulses[pins[i]] = 1000 + i * 100;
    n = rp1_pwm_build_frame(pulses, mask, 20000, 500, 2500, ticks_per_us, words, RP1_PWM_MAX_FRAME_WORDS, &clamps);
    check_invariants(words, n, mask, 20000ULL * ticks_per_us);

    printf("ALL FRAME BUILDER UNIT TESTS PASSED!\n");
    return 0;
}
