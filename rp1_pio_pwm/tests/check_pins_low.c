#define _GNU_SOURCE
#include "../rp1_servo_pwm.h"

#include <stdio.h>
#include <stdint.h>
#include <unistd.h>
#include <piolib.h>

/* Samples all 12 PrintPupper servo pins over ~30 ms via PIO IN instruction
 * to verify every single pin remains strictly LOW (0) with zero pulses.
 */
int main(void) {
    if (pio_init() < 0) {
        fprintf(stderr, "pio_init failed\n");
        return 2;
    }
    PIO pio = pio_open(0);
    if (PIO_IS_ERR(pio)) {
        fprintf(stderr, "pio_open failed\n");
        return 2;
    }
    pio_enable_fatal_errors(pio, false);
    pio_select(pio);

    int sm = pio_claim_unused_sm(pio, false);
    if (sm < 0) {
        fprintf(stderr, "no unused SM\n");
        pio_close(pio);
        return 2;
    }

    pio_sm_config c = pio_get_default_sm_config_for_pio(pio);
    sm_config_set_in_pins(&c, 0);
    sm_config_set_in_shift(&c, false, false, 32);
    pio_sm_init(pio, (uint)sm, 0, &c);

    const uint32_t mask = RP1_PWM_PRINTPUPPER_PIN_MASK;
    for (uint32_t pin = 0; pin < RP1_PWM_MAX_GPIO; pin++) {
        if (mask & (1u << pin)) {
            gpio_set_input_enabled(pin, true);
        }
    }

    uint32_t ever_high = 0;
    /* Sample 300 times over ~30 ms (> 3 full 100Hz PWM periods) */
    for (int i = 0; i < 300; i++) {
        pio_sm_clear_fifos(pio, (uint)sm);
        pio_sm_exec(pio, (uint)sm, pio_encode_in(pio_pins, 28));
        pio_sm_exec(pio, (uint)sm, pio_encode_push(false, false));
        uint32_t sample = pio_sm_get_blocking(pio, (uint)sm);
        ever_high |= (sample & mask);
        usleep(100);
    }

    pio_sm_unclaim(pio, (uint)sm);
    pio_close(pio);

    if (ever_high != 0) {
        printf("NON-ZERO PINS DETECTED: mask=0x%08x\n", ever_high);
        return 1;
    }
    printf("ALL 12 SERVO PINS CONFIRMED LOW (0x00000000 over 30ms)\n");
    return 0;
}
