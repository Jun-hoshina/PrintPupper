#define _GNU_SOURCE
#include "rp1_servo_pwm.h"
#include "servo_pwm.pio.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <piolib.h>
#include <hardware/clocks.h>
#include <hardware/gpio.h>

#define DMA_BUF_BYTES     128u   /* >= 26 words * 4 = 104 bytes (12ch + tail) */
#define DMA_BUF_COUNT     3u     /* 3-buffer pipeline: low latency + jitter absorption */
#define MIN_FREQ_HZ       20u
#define MAX_FREQ_HZ       333u
#define TAIL_MARGIN_US    100u   /* Ensure at least 100 us LOW before next rising edge */

struct rp1_servo_pwm {
    PIO      pio;
    int      sm;
    uint     offset;
    uint32_t sys_clk_hz;
    uint32_t sm_clk_hz;
    uint32_t ticks_per_us;

    uint32_t allowed_mask;
    uint32_t freq_hz;
    uint32_t period_us;
    uint32_t min_us;
    uint32_t max_us;

    uint32_t pulse_us[RP1_PWM_MAX_GPIO];

    pthread_mutex_t lock;
    pthread_t       feeder_thread;
    bool            thread_started;
    atomic_bool     stop_requested;
    atomic_bool     closed;

    atomic_uint_fast64_t frames_sent;
    atomic_uint_fast64_t dma_errors;
    atomic_uint_fast64_t clamp_events;
};

static pthread_mutex_t g_global_lock = PTHREAD_MUTEX_INITIALIZER;
static rp1_servo_pwm_t *g_active_ctx = NULL;

typedef struct {
    uint32_t pulse_us;
    uint32_t pin;
} pin_event_t;

static uint32_t clamp_pulse_internal(
    uint32_t val,
    uint32_t min_us,
    uint32_t max_us,
    uint32_t period_us,
    uint64_t *clamp_counter
) {
    if (val == 0) {
        return 0;
    }
    uint32_t hard_max = max_us;
    if (period_us > TAIL_MARGIN_US && hard_max > period_us - TAIL_MARGIN_US) {
        hard_max = period_us - TAIL_MARGIN_US;
    }
    if (hard_max < min_us) {
        hard_max = min_us;
    }
    if (val < min_us) {
        if (clamp_counter) {
            (*clamp_counter)++;
        }
        return min_us;
    }
    if (val > hard_max) {
        if (clamp_counter) {
            (*clamp_counter)++;
        }
        return hard_max;
    }
    return val;
}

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
) {
    if (!pulse_us || !out_words || max_words < 2 || ticks_per_us == 0 || period_us < 1000) {
        return 0;
    }

    uint64_t period_ticks64 = (uint64_t)period_us * (uint64_t)ticks_per_us;
    if (period_ticks64 <= RP1_PWM_EVENT_OVERHEAD || period_ticks64 > UINT32_MAX) {
        return 0;
    }
    uint32_t period_ticks = (uint32_t)period_ticks64;

    /* Collect active channels within allowed_mask */
    pin_event_t events[RP1_PWM_MAX_GPIO];
    size_t count = 0;
    uint32_t initial_mask = 0;

    for (uint32_t pin = 0; pin < RP1_PWM_MAX_GPIO; pin++) {
        if (!(allowed_mask & (1u << pin))) {
            continue;
        }
        uint32_t pw = clamp_pulse_internal(pulse_us[pin], min_us, max_us, period_us, clamp_counter);
        if (pw == 0) {
            continue;
        }
        events[count].pulse_us = pw;
        events[count].pin = pin;
        count++;
        initial_mask |= (1u << pin);
    }

    /* All outputs disabled => single LOW event for full period */
    if (count == 0) {
        out_words[0] = 0u;
        out_words[1] = period_ticks - RP1_PWM_EVENT_OVERHEAD;
        return 2;
    }

    /* Insertion sort by pulse_us ascending (at most 28 elements, typically <= 12) */
    for (size_t i = 1; i < count; i++) {
        pin_event_t key = events[i];
        size_t j = i;
        while (j > 0 && events[j - 1].pulse_us > key.pulse_us) {
            events[j] = events[j - 1];
            j--;
        }
        events[j] = key;
    }

    size_t word_idx = 0;
    uint32_t cur_mask = initial_mask;
    uint32_t prev_ticks = 0;

    size_t idx = 0;
    while (idx < count) {
        uint32_t group_us = events[idx].pulse_us;
        uint32_t fall_mask = 0;
        while (idx < count && events[idx].pulse_us == group_us) {
            fall_mask |= (1u << events[idx].pin);
            idx++;
        }

        uint32_t target_ticks = group_us * ticks_per_us;
        uint32_t dt_ticks = target_ticks - prev_ticks;
        if (dt_ticks < RP1_PWM_EVENT_OVERHEAD) {
            /* Should not happen with ticks_per_us >= 5 and integer us, guard anyway */
            cur_mask &= ~fall_mask;
            continue;
        }

        if (word_idx + 4 > max_words) {
            return 0;
        }
        out_words[word_idx++] = cur_mask & allowed_mask;
        out_words[word_idx++] = dt_ticks - RP1_PWM_EVENT_OVERHEAD;

        cur_mask &= ~fall_mask;
        prev_ticks = target_ticks;
    }

    /* Final tail event: MUST drive all allowed pins LOW for remainder of period */
    uint32_t rem_ticks = period_ticks - prev_ticks;
    if (rem_ticks < RP1_PWM_EVENT_OVERHEAD) {
        rem_ticks = RP1_PWM_EVENT_OVERHEAD;
    }
    if (word_idx + 2 > max_words) {
        return 0;
    }
    out_words[word_idx++] = 0u;
    out_words[word_idx++] = rem_ticks - RP1_PWM_EVENT_OVERHEAD;

    return word_idx;
}

static void *feeder_thread_main(void *arg) {
    rp1_servo_pwm_t *ctx = (rp1_servo_pwm_t *)arg;
    uint32_t frame_words[RP1_PWM_MAX_FRAME_WORDS];
    uint32_t local_pulses[RP1_PWM_MAX_GPIO];

    while (!atomic_load_explicit(&ctx->stop_requested, memory_order_acquire)) {
        uint32_t period_us, min_us, max_us;

        pthread_mutex_lock(&ctx->lock);
        memcpy(local_pulses, ctx->pulse_us, sizeof(local_pulses));
        period_us = ctx->period_us;
        min_us = ctx->min_us;
        max_us = ctx->max_us;
        pthread_mutex_unlock(&ctx->lock);

        uint64_t clamps = 0;
        size_t nwords = rp1_pwm_build_frame(
            local_pulses,
            ctx->allowed_mask,
            period_us,
            min_us,
            max_us,
            ctx->ticks_per_us,
            frame_words,
            RP1_PWM_MAX_FRAME_WORDS,
            &clamps
        );
        if (clamps > 0) {
            atomic_fetch_add_explicit(&ctx->clamp_events, clamps, memory_order_relaxed);
        }
        if (nwords == 0 || (nwords * sizeof(uint32_t)) > DMA_BUF_BYTES) {
            atomic_fetch_add_explicit(&ctx->dma_errors, 1, memory_order_relaxed);
            usleep(1000);
            continue;
        }

        int rc = pio_sm_xfer_data(
            ctx->pio,
            (uint)ctx->sm,
            PIO_DIR_TO_SM,
            (uint)(nwords * sizeof(uint32_t)),
            frame_words
        );
        if (rc != 0) {
            atomic_fetch_add_explicit(&ctx->dma_errors, 1, memory_order_relaxed);
            if (atomic_load_explicit(&ctx->stop_requested, memory_order_acquire)) {
                break;
            }
            usleep(1000);
            continue;
        }
        atomic_fetch_add_explicit(&ctx->frames_sent, 1, memory_order_relaxed);
    }

    /* Send one explicit all-LOW frame before stopping so output pins settle LOW */
    uint32_t zero_pulses[RP1_PWM_MAX_GPIO];
    memset(zero_pulses, 0, sizeof(zero_pulses));
    size_t nwords = rp1_pwm_build_frame(
        zero_pulses,
        ctx->allowed_mask,
        ctx->period_us,
        ctx->min_us,
        ctx->max_us,
        ctx->ticks_per_us,
        frame_words,
        RP1_PWM_MAX_FRAME_WORDS,
        NULL
    );
    if (nwords >= 2) {
        (void)pio_sm_xfer_data(
            ctx->pio,
            (uint)ctx->sm,
            PIO_DIR_TO_SM,
            (uint)(nwords * sizeof(uint32_t)),
            frame_words
        );
    }
    return NULL;
}

static void configure_pins_safe_low(rp1_servo_pwm_t *ctx) {
    if (!ctx || !ctx->pio) {
        return;
    }
    pio_select(ctx->pio);
    if (ctx->sm >= 0) {
        pio_sm_set_enabled(ctx->pio, (uint)ctx->sm, false);
        pio_sm_clear_fifos(ctx->pio, (uint)ctx->sm);
        pio_sm_set_pins_with_mask(ctx->pio, (uint)ctx->sm, 0u, ctx->allowed_mask);
        pio_sm_set_pindirs_with_mask(ctx->pio, (uint)ctx->sm, 0u, ctx->allowed_mask);
    }
    for (uint32_t pin = 0; pin < RP1_PWM_MAX_GPIO; pin++) {
        if (ctx->allowed_mask & (1u << pin)) {
            gpio_pull_down(pin);
            gpio_set_function(pin, GPIO_FUNC_NULL);
        }
    }
}

rp1_servo_pwm_t *rp1_servo_pwm_open(
    uint32_t allowed_mask,
    uint32_t freq_hz,
    uint32_t min_us,
    uint32_t max_us
) {
    if (allowed_mask == 0) {
        allowed_mask = RP1_PWM_PRINTPUPPER_PIN_MASK;
    }
    /* Never allow GPIO >= 28 */
    allowed_mask &= ((1u << RP1_PWM_MAX_GPIO) - 1u);
    if (allowed_mask == 0) {
        return NULL;
    }

    if (freq_hz < MIN_FREQ_HZ || freq_hz > MAX_FREQ_HZ) {
        freq_hz = RP1_PWM_DEFAULT_FREQ_HZ;
    }
    if (min_us < RP1_PWM_DEFAULT_MIN_US) {
        min_us = RP1_PWM_DEFAULT_MIN_US;
    }
    if (max_us > RP1_PWM_DEFAULT_MAX_US || max_us < min_us) {
        max_us = RP1_PWM_DEFAULT_MAX_US;
    }

    if (pio_init() < 0) {
        fprintf(stderr, "rp1_servo_pwm: pio_init() failed\n");
        return NULL;
    }

    PIO pio = pio_open(0);
    if (PIO_IS_ERR(pio)) {
        fprintf(stderr, "rp1_servo_pwm: pio_open(0) failed (err=%d)\n", PIO_ERR_VAL(pio));
        return NULL;
    }
    pio_enable_fatal_errors(pio, false);
    pio_select(pio);

    int sm = pio_claim_unused_sm(pio, false);
    if (sm < 0) {
        fprintf(stderr, "rp1_servo_pwm: no unused PIO state machine available\n");
        pio_close(pio);
        return NULL;
    }

    if (!pio_can_add_program(pio, &servo_pwm_events_program)) {
        fprintf(stderr, "rp1_servo_pwm: cannot add PIO program (instruction memory full)\n");
        pio_sm_unclaim(pio, (uint)sm);
        pio_close(pio);
        return NULL;
    }
    uint offset = pio_add_program(pio, &servo_pwm_events_program);
    if (pio_get_error(pio)) {
        fprintf(stderr, "rp1_servo_pwm: pio_add_program failed\n");
        pio_sm_unclaim(pio, (uint)sm);
        pio_close(pio);
        return NULL;
    }

    rp1_servo_pwm_t *ctx = (rp1_servo_pwm_t *)calloc(1, sizeof(rp1_servo_pwm_t));
    if (!ctx) {
        pio_remove_program(pio, &servo_pwm_events_program, offset);
        pio_sm_unclaim(pio, (uint)sm);
        pio_close(pio);
        return NULL;
    }

    ctx->pio = pio;
    ctx->sm = sm;
    ctx->offset = offset;
    ctx->allowed_mask = allowed_mask;
    ctx->freq_hz = freq_hz;
    ctx->period_us = 1000000u / freq_hz;
    ctx->min_us = min_us;
    ctx->max_us = max_us;
    ctx->ticks_per_us = RP1_PWM_TICKS_PER_US;
    ctx->sm_clk_hz = ctx->ticks_per_us * 1000000u;
    ctx->sys_clk_hz = clock_get_hz(clk_sys);
    if (ctx->sys_clk_hz == 0) {
        ctx->sys_clk_hz = 200000000u; /* RP1 default 200 MHz */
    }

    pthread_mutex_init(&ctx->lock, NULL);
    atomic_init(&ctx->stop_requested, false);
    atomic_init(&ctx->closed, false);
    atomic_init(&ctx->frames_sent, 0);
    atomic_init(&ctx->dma_errors, 0);
    atomic_init(&ctx->clamp_events, 0);

    /* Configure target GPIO pins to PIO function with pull-down and input-enabled (for verification) */
    pio_sm_set_enabled(pio, (uint)sm, false);
    pio_sm_clear_fifos(pio, (uint)sm);
    pio_sm_set_pins_with_mask(pio, (uint)sm, 0u, allowed_mask);
    pio_sm_set_pindirs_with_mask(pio, (uint)sm, allowed_mask, allowed_mask);

    for (uint32_t pin = 0; pin < RP1_PWM_MAX_GPIO; pin++) {
        if (allowed_mask & (1u << pin)) {
            pio_gpio_init(pio, pin);
            gpio_pull_down(pin);
            gpio_set_input_enabled(pin, true);
        }
    }

    /* Configure SM */
    pio_sm_config c = servo_pwm_events_program_get_default_config(offset);
    sm_config_set_out_pins(&c, 0, RP1_PWM_MAX_GPIO);
    sm_config_set_out_shift(&c, true, false, 32);
    sm_config_set_fifo_join(&c, PIO_FIFO_JOIN_TX);

    /* Clock divider: exact integer division 200 MHz / 10 MHz = 20 */
    uint32_t div_int = ctx->sys_clk_hz / ctx->sm_clk_hz;
    uint32_t rem = ctx->sys_clk_hz % ctx->sm_clk_hz;
    uint8_t div_frac = (uint8_t)((rem * 256u + ctx->sm_clk_hz / 2u) / ctx->sm_clk_hz);
    sm_config_set_clkdiv_int_frac(&c, (uint16_t)div_int, div_frac);

    pio_sm_init(pio, (uint)sm, offset, &c);

    /* Configure DMA transfer channel to TX FIFO */
    int rc = pio_sm_config_xfer(pio, (uint)sm, PIO_DIR_TO_SM, DMA_BUF_BYTES, DMA_BUF_COUNT);
    if (rc != 0) {
        fprintf(stderr, "rp1_servo_pwm: pio_sm_config_xfer failed (rc=%d, errno=%d)\n", rc, errno);
        configure_pins_safe_low(ctx);
        pio_remove_program(pio, &servo_pwm_events_program, offset);
        pio_sm_unclaim(pio, (uint)sm);
        pio_close(pio);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
        return NULL;
    }

    /* Start SM and feeder thread */
    pio_sm_set_enabled(pio, (uint)sm, true);

    if (pthread_create(&ctx->feeder_thread, NULL, feeder_thread_main, ctx) != 0) {
        fprintf(stderr, "rp1_servo_pwm: pthread_create failed\n");
        configure_pins_safe_low(ctx);
        pio_remove_program(pio, &servo_pwm_events_program, offset);
        pio_sm_unclaim(pio, (uint)sm);
        pio_close(pio);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
        return NULL;
    }
    ctx->thread_started = true;

    pthread_mutex_lock(&g_global_lock);
    g_active_ctx = ctx;
    pthread_mutex_unlock(&g_global_lock);

    return ctx;
}

void rp1_servo_pwm_close(rp1_servo_pwm_t *ctx) {
    if (!ctx) {
        return;
    }
    bool expected = false;
    if (!atomic_compare_exchange_strong(&ctx->closed, &expected, true)) {
        return;
    }

    pthread_mutex_lock(&g_global_lock);
    if (g_active_ctx == ctx) {
        g_active_ctx = NULL;
    }
    pthread_mutex_unlock(&g_global_lock);

    /* Set all outputs to 0 and request thread exit */
    pthread_mutex_lock(&ctx->lock);
    memset(ctx->pulse_us, 0, sizeof(ctx->pulse_us));
    pthread_mutex_unlock(&ctx->lock);

    atomic_store_explicit(&ctx->stop_requested, true, memory_order_release);

    if (ctx->thread_started) {
        pthread_join(ctx->feeder_thread, NULL);
        ctx->thread_started = false;
    }

    configure_pins_safe_low(ctx);
    pio_remove_program(ctx->pio, &servo_pwm_events_program, ctx->offset);
    pio_sm_unclaim(ctx->pio, (uint)ctx->sm);
    pio_close(ctx->pio);

    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

int rp1_servo_pwm_set_frequency(rp1_servo_pwm_t *ctx, uint32_t freq_hz) {
    if (!ctx || freq_hz < MIN_FREQ_HZ || freq_hz > MAX_FREQ_HZ) {
        return -EINVAL;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->freq_hz = freq_hz;
    ctx->period_us = 1000000u / freq_hz;
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

int rp1_servo_pwm_set_limits(rp1_servo_pwm_t *ctx, uint32_t min_us, uint32_t max_us) {
    if (!ctx || min_us < RP1_PWM_DEFAULT_MIN_US || max_us > RP1_PWM_DEFAULT_MAX_US || min_us > max_us) {
        return -EINVAL;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->min_us = min_us;
    ctx->max_us = max_us;
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

int rp1_servo_pwm_set_pulse_us(rp1_servo_pwm_t *ctx, uint32_t gpio, uint32_t pulse_us) {
    if (!ctx || gpio >= RP1_PWM_MAX_GPIO) {
        return -EINVAL;
    }
    if (!(ctx->allowed_mask & (1u << gpio))) {
        return -EPERM;
    }

    pthread_mutex_lock(&ctx->lock);
    uint64_t clamps = 0;
    uint32_t safe_us = clamp_pulse_internal(pulse_us, ctx->min_us, ctx->max_us, ctx->period_us, &clamps);
    ctx->pulse_us[gpio] = safe_us;
    pthread_mutex_unlock(&ctx->lock);

    if (clamps > 0) {
        atomic_fetch_add_explicit(&ctx->clamp_events, clamps, memory_order_relaxed);
    }
    return 0;
}

int rp1_servo_pwm_set_all_zero(rp1_servo_pwm_t *ctx) {
    if (!ctx) {
        return -EINVAL;
    }
    pthread_mutex_lock(&ctx->lock);
    memset(ctx->pulse_us, 0, sizeof(ctx->pulse_us));
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

uint32_t rp1_servo_pwm_get_pulse_us(rp1_servo_pwm_t *ctx, uint32_t gpio) {
    if (!ctx || gpio >= RP1_PWM_MAX_GPIO) {
        return 0;
    }
    pthread_mutex_lock(&ctx->lock);
    uint32_t val = ctx->pulse_us[gpio];
    pthread_mutex_unlock(&ctx->lock);
    return val;
}

int rp1_servo_pwm_get_stats(rp1_servo_pwm_t *ctx, rp1_servo_pwm_stats_t *out_stats) {
    if (!ctx || !out_stats) {
        return -EINVAL;
    }
    pthread_mutex_lock(&ctx->lock);
    uint32_t active = 0;
    for (uint32_t pin = 0; pin < RP1_PWM_MAX_GPIO; pin++) {
        if ((ctx->allowed_mask & (1u << pin)) && ctx->pulse_us[pin] > 0) {
            active |= (1u << pin);
        }
    }
    out_stats->freq_hz = ctx->freq_hz;
    out_stats->min_us = ctx->min_us;
    out_stats->max_us = ctx->max_us;
    out_stats->sm_clock_hz = ctx->sm_clk_hz;
    out_stats->sm = ctx->sm;
    out_stats->allowed_mask = ctx->allowed_mask;
    out_stats->active_mask = active;
    pthread_mutex_unlock(&ctx->lock);

    out_stats->frames_sent = atomic_load_explicit(&ctx->frames_sent, memory_order_relaxed);
    out_stats->dma_errors = atomic_load_explicit(&ctx->dma_errors, memory_order_relaxed);
    out_stats->clamp_events = atomic_load_explicit(&ctx->clamp_events, memory_order_relaxed);
    return 0;
}

void rp1_servo_pwm_emergency_stop_all(void) {
    pthread_mutex_lock(&g_global_lock);
    rp1_servo_pwm_t *ctx = g_active_ctx;
    pthread_mutex_unlock(&g_global_lock);
    if (ctx) {
        rp1_servo_pwm_close(ctx);
    }
}

__attribute__((destructor))
static void rp1_servo_pwm_library_fini(void) {
    rp1_servo_pwm_emergency_stop_all();
}
