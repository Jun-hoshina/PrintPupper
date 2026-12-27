#define _GNU_SOURCE
#include "rp1_servo_pwm.h"

#include <stdio.h>
#include <piolib.h>
#include <hardware/gpio.h>

/* Standalone emergency stop utility:
 * Forces all 12 PrintPupper servo pins LOW, disables PIO output drive,
 * enables pull-down, and sets GPIO_FUNC_NULL.
 * Safe to invoke from systemd ExecStopPost or manually after SIGKILL.
 */
int main(void) {
    if (pio_init() < 0) {
        fprintf(stderr, "rp1_pio_stop: pio_init() failed\n");
        return 1;
    }
    PIO pio = pio_open(0);
    if (PIO_IS_ERR(pio)) {
        fprintf(stderr, "rp1_pio_stop: pio_open(0) failed\n");
        return 1;
    }
    pio_enable_fatal_errors(pio, false);
    pio_select(pio);

    const uint32_t mask = RP1_PWM_PRINTPUPPER_PIN_MASK;
    int sm = pio_claim_unused_sm(pio, false);
    if (sm >= 0) {
        pio_sm_set_enabled(pio, (uint)sm, false);
        pio_sm_clear_fifos(pio, (uint)sm);
        pio_sm_set_pins_with_mask(pio, (uint)sm, 0u, mask);
        pio_sm_set_pindirs_with_mask(pio, (uint)sm, 0u, mask);
        pio_sm_unclaim(pio, (uint)sm);
    }

    for (uint32_t pin = 0; pin < RP1_PWM_MAX_GPIO; pin++) {
        if (mask & (1u << pin)) {
            gpio_pull_down(pin);
            gpio_set_function(pin, GPIO_FUNC_NULL);
        }
    }

    pio_close(pio);
    printf("rp1_pio_stop: all 12 PrintPupper servo pins safely forced LOW.\n");
    return 0;
}
