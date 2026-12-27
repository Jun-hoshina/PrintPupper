#define _GNU_SOURCE
#include "../rp1_servo_pwm.h"
#include "pulse_capture.pio.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <piolib.h>
#include <hardware/clocks.h>

static const uint32_t SERVO_PINS[12] = {
    23, 24, 25, /* FR */
    17, 27, 22, /* FL */
    16, 20, 21, /* BR */
     5,  6, 19  /* BL */
};

typedef struct {
    double mean_high_us;
    double min_high_us;
    double max_high_us;
    double mean_period_us;
    double min_period_us;
    double max_period_us;
    int    samples;
} capture_result_t;

static int capture_pin_pulses(PIO pio, uint cap_sm, uint cap_offset, uint32_t gpio, int num_samples, capture_result_t *res) {
    pio_select(pio);
    pio_sm_set_enabled(pio, cap_sm, false);
    pio_sm_clear_fifos(pio, cap_sm);

    pio_sm_config c = pulse_capture_program_get_default_config(cap_offset);
    sm_config_set_in_pins(&c, gpio);
    sm_config_set_jmp_pin(&c, gpio);
    sm_config_set_fifo_join(&c, PIO_FIFO_JOIN_RX);

    /* 200 MHz / 10 = 20 MHz (50 ns per cycle, 0.1 us per 2-cycle loop) */
    uint32_t sys_clk = clock_get_hz(clk_sys);
    if (sys_clk == 0) sys_clk = 200000000u;
    float div = (float)sys_clk / 20000000.0f;
    sm_config_set_clkdiv(&c, div);

    pio_sm_init(pio, cap_sm, cap_offset, &c);
    pio_sm_set_enabled(pio, cap_sm, true);

    double sum_h = 0, min_h = 1e9, max_h = 0;
    double sum_p = 0, min_p = 1e9, max_p = 0;
    int collected = 0;

    /* Discard first sample after sync, collect num_samples */
    for (int i = -1; i < num_samples; i++) {
        /* Poll with timeout (~100 ms per word) */
        int waited_ms = 0;
        while (pio_sm_is_rx_fifo_empty(pio, cap_sm)) {
            usleep(500);
            if (++waited_ms > 200) {
                pio_sm_set_enabled(pio, cap_sm, false);
                return -1;
            }
        }
        uint32_t h_cnt = pio_sm_get(pio, cap_sm);

        waited_ms = 0;
        while (pio_sm_is_rx_fifo_empty(pio, cap_sm)) {
            usleep(500);
            if (++waited_ms > 200) {
                pio_sm_set_enabled(pio, cap_sm, false);
                return -1;
            }
        }
        uint32_t l_cnt = pio_sm_get(pio, cap_sm);

        if (i < 0) continue;

        double high_us   = (2.0 * (double)h_cnt + 4.0) * 0.05;
        double low_us    = (2.0 * (double)l_cnt + 5.0) * 0.05;
        double period_us = high_us + low_us;

        sum_h += high_us;
        if (high_us < min_h) min_h = high_us;
        if (high_us > max_h) max_h = high_us;

        sum_p += period_us;
        if (period_us < min_p) min_p = period_us;
        if (period_us > max_p) max_p = period_us;
        collected++;
    }

    pio_sm_set_enabled(pio, cap_sm, false);

    res->mean_high_us = sum_h / collected;
    res->min_high_us = min_h;
    res->max_high_us = max_h;
    res->mean_period_us = sum_p / collected;
    res->min_period_us = min_p;
    res->max_period_us = max_p;
    res->samples = collected;
    return 0;
}

int main(void) {
    printf("=== RP1 PIO 12ch Servo PWM Hardware Self-Verification ===\n");
    printf("NOTE: Ensure servos are DISCONNECTED before running.\n\n");

    rp1_servo_pwm_t *pwm = rp1_servo_pwm_open(RP1_PWM_PRINTPUPPER_PIN_MASK, 100, 500, 2500);
    if (!pwm) {
        fprintf(stderr, "FAIL: rp1_servo_pwm_open() failed\n");
        return 1;
    }

    /* Reuse the active PIO0 instance opened by rp1_servo_pwm_open() */
    PIO cap_pio = pio_get_current();
    if (!cap_pio || PIO_IS_ERR(cap_pio)) {
        fprintf(stderr, "FAIL: pio_get_current() failed\n");
        rp1_servo_pwm_close(pwm);
        return 1;
    }

    int cap_sm = pio_claim_unused_sm(cap_pio, false);
    if (cap_sm < 0) {
        fprintf(stderr, "FAIL: could not claim capture SM\n");
        rp1_servo_pwm_close(pwm);
        return 1;
    }
    uint cap_offset = pio_add_program(cap_pio, &pulse_capture_program);
    if (pio_get_error(cap_pio)) {
        fprintf(stderr, "FAIL: could not add pulse_capture program\n");
        pio_sm_unclaim(cap_pio, (uint)cap_sm);
        rp1_servo_pwm_close(pwm);
        return 1;
    }

    /* Set 12 distinct pulse widths across all 12 PrintPupper servo pins (including 500, 1500, 2500 and 1us delta) */
    const uint32_t targets[12] = {
         500,  750, 1000, /* FR */
        1250, 1499, 1500, /* FL */
        1501, 1750, 2000, /* BR */
        2250, 2499, 2500  /* BL */
    };
    for (int i = 0; i < 12; i++) {
        if (rp1_servo_pwm_set_pulse_us(pwm, SERVO_PINS[i], targets[i]) != 0) {
            fprintf(stderr, "FAIL: set_pulse_us failed for GPIO %u\n", SERVO_PINS[i]);
            return 1;
        }
    }
    usleep(50000); /* Let 5 frames settle */

    int failures = 0;
    printf("[Test 1] 12ch Simultaneous Distinct Pulse Widths (20 samples/ch at 100 Hz)\n");
    printf("  GPIO | Target(us) | Mean(us) | Err(us) | Jitter_pp(us) | Period(us) | Freq(Hz) | Result\n");
    printf("  -----+------------+----------+---------+---------------+------------+----------+-------\n");

    for (int i = 0; i < 12; i++) {
        capture_result_t r;
        if (capture_pin_pulses(cap_pio, (uint)cap_sm, cap_offset, SERVO_PINS[i], 20, &r) != 0) {
            printf("  %4u | %10u | TIMEOUT (no pulses detected)\n", SERVO_PINS[i], targets[i]);
            failures++;
            continue;
        }
        double err = r.mean_high_us - (double)targets[i];
        double jitter = r.max_high_us - r.min_high_us;
        double freq = 1e6 / r.mean_period_us;
        int ok = (fabs(err) <= 1.0 && jitter <= 1.0 && fabs(r.mean_period_us - 10000.0) <= 5.0);
        if (!ok) failures++;
        printf("  %4u | %10u | %8.2f | %+7.2f | %13.2f | %10.2f | %8.3f | %s\n",
               SERVO_PINS[i], targets[i], r.mean_high_us, err, jitter, r.mean_period_us, freq,
               ok ? "PASS" : "FAIL");
    }

    /* Test 2: Safety clamp verification on live hardware */
    printf("\n[Test 2] Live Hardware Clamping (100us -> 500us, 4000us -> 2500us)\n");
    rp1_servo_pwm_set_pulse_us(pwm, 23, 100);
    rp1_servo_pwm_set_pulse_us(pwm, 24, 4000);
    usleep(50000);

    capture_result_t r_low, r_high;
    int ok_low = (capture_pin_pulses(cap_pio, (uint)cap_sm, cap_offset, 23, 10, &r_low) == 0 &&
                  fabs(r_low.mean_high_us - 500.0) <= 1.0);
    int ok_high = (capture_pin_pulses(cap_pio, (uint)cap_sm, cap_offset, 24, 10, &r_high) == 0 &&
                   fabs(r_high.mean_high_us - 2500.0) <= 1.0);
    printf("  GPIO 23 (cmd 100us)  -> measured %.2f us [%s]\n", r_low.mean_high_us, ok_low ? "PASS" : "FAIL");
    printf("  GPIO 24 (cmd 4000us) -> measured %.2f us [%s]\n", r_high.mean_high_us, ok_high ? "PASS" : "FAIL");
    if (!ok_low || !ok_high) failures++;

    /* Test 3: All-zero stop verification */
    printf("\n[Test 3] Output Stop (all_zero -> must produce no edges)\n");
    rp1_servo_pwm_set_all_zero(pwm);
    usleep(50000);
    capture_result_t r_stop;
    int stop_rc = capture_pin_pulses(cap_pio, (uint)cap_sm, cap_offset, 23, 3, &r_stop);
    int ok_stop = (stop_rc != 0); /* Expect timeout because pin stays LOW */
    printf("  GPIO 23 after set_all_zero: %s [%s]\n",
           ok_stop ? "no pulses (LOW)" : "UNEXPECTED PULSES!", ok_stop ? "PASS" : "FAIL");
    if (!ok_stop) failures++;

    rp1_servo_pwm_stats_t stats;
    rp1_servo_pwm_get_stats(pwm, &stats);
    printf("\n[Stats] frames_sent=%llu, dma_errors=%llu, clamp_events=%llu, sm=%d, sm_clk=%u Hz\n",
           (unsigned long long)stats.frames_sent,
           (unsigned long long)stats.dma_errors,
           (unsigned long long)stats.clamp_events,
           stats.sm,
           stats.sm_clock_hz);
    if (stats.dma_errors > 0) failures++;

    pio_remove_program(cap_pio, &pulse_capture_program, cap_offset);
    pio_sm_unclaim(cap_pio, (uint)cap_sm);
    rp1_servo_pwm_close(pwm);

    printf("\n=== OVERALL RESULT: %s ===\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
