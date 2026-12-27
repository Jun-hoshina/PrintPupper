#ifndef RP1_SERVO_PWM_H
#define RP1_SERVO_PWM_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RP1_PWM_MAX_GPIO          28
#define RP1_PWM_DEFAULT_FREQ_HZ   100u
#define RP1_PWM_DEFAULT_MIN_US    500u
#define RP1_PWM_DEFAULT_MAX_US    2500u
#define RP1_PWM_TICKS_PER_US      10u    /* 10 MHz SM clock => 0.1 us/tick */
#define RP1_PWM_EVENT_OVERHEAD    5u     /* cycles per event in servo_pwm.pio */
#define RP1_PWM_MAX_EVENTS        (RP1_PWM_MAX_GPIO + 1)
#define RP1_PWM_MAX_FRAME_WORDS   (RP1_PWM_MAX_EVENTS * 2)

/* PrintPupper fixed 12 servo GPIO pins:
 * FR: 23, 24, 25 | FL: 17, 27, 22 | BR: 16, 20, 21 | BL: 5, 6, 19
 */
#define RP1_PWM_PRINTPUPPER_PIN_MASK \
    ((1u << 5)  | (1u << 6)  | (1u << 16) | (1u << 17) | \
     (1u << 19) | (1u << 20) | (1u << 21) | (1u << 22) | \
     (1u << 23) | (1u << 24) | (1u << 25) | (1u << 27))

typedef struct rp1_servo_pwm rp1_servo_pwm_t;

typedef struct {
    uint64_t frames_sent;
    uint64_t dma_errors;
    uint64_t clamp_events;
    uint32_t freq_hz;
    uint32_t min_us;
    uint32_t max_us;
    uint32_t sm_clock_hz;
    int      sm;
    uint32_t allowed_mask;
    uint32_t active_mask;
} rp1_servo_pwm_stats_t;

/* Pure frame-builder function (exposed for unit testing).
 * Builds a single PWM period's (mask, delay) word sequence into out_words.
 * Returns number of 32-bit words written (always even, >= 2), or 0 on error.
 */
size_t rp1_pwm_build_frame(
    const uint32_t pulse_us[RP1_PWM_MAX_GPIO],
    uint32_t allowed_mask,
    uint32_t period_us,
    uint32_t min_us,
    uint32_t max_us,
    uint32_t ticks_per_us,
    uint32_t *out_words,
    size_t max_words,
    uint64_t *clamp_counter
);

/* Lifecycle API */
rp1_servo_pwm_t *rp1_servo_pwm_open(
    uint32_t allowed_mask,
    uint32_t freq_hz,
    uint32_t min_us,
    uint32_t max_us
);

void rp1_servo_pwm_close(rp1_servo_pwm_t *ctx);

/* Control API (thread-safe) */
int rp1_servo_pwm_set_frequency(rp1_servo_pwm_t *ctx, uint32_t freq_hz);
int rp1_servo_pwm_set_limits(rp1_servo_pwm_t *ctx, uint32_t min_us, uint32_t max_us);
int rp1_servo_pwm_set_pulse_us(rp1_servo_pwm_t *ctx, uint32_t gpio, uint32_t pulse_us);
int rp1_servo_pwm_set_all_zero(rp1_servo_pwm_t *ctx);
uint32_t rp1_servo_pwm_get_pulse_us(rp1_servo_pwm_t *ctx, uint32_t gpio);
int rp1_servo_pwm_get_stats(rp1_servo_pwm_t *ctx, rp1_servo_pwm_stats_t *out_stats);

/* Emergency stop for all open instance (safe to call from cleanup/atexit) */
void rp1_servo_pwm_emergency_stop_all(void);

#ifdef __cplusplus
}
#endif

#endif /* RP1_SERVO_PWM_H */
