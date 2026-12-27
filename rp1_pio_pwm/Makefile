CC      := gcc
PIOASM  := pioasm
PKG_CFLAGS := $(shell pkg-config --cflags libpio)
PKG_LIBS   := $(shell pkg-config --libs libpio)

CFLAGS  := -O2 -Wall -Wextra -Werror -fPIC $(PKG_CFLAGS)
LDFLAGS := -shared -pthread $(PKG_LIBS)

TARGET_SO   := librp1_servo_pwm.so
TARGET_STOP := rp1_pio_stop
PIO_HDR     := servo_pwm.pio.h
CAP_HDR     := tests/pulse_capture.pio.h

TEST_FRAME  := tests/test_frame_builder
TEST_VERIFY := tests/verify_waveforms
TEST_LOW    := tests/check_pins_low

.PHONY: all tests clean

all: $(TARGET_SO) $(TARGET_STOP)

$(PIO_HDR): servo_pwm.pio
	$(PIOASM) -o c-sdk $< $@

$(CAP_HDR): tests/pulse_capture.pio
	$(PIOASM) -o c-sdk $< $@

$(TARGET_SO): rp1_servo_pwm.c rp1_servo_pwm.h $(PIO_HDR)
	$(CC) $(CFLAGS) rp1_servo_pwm.c -o $@ $(LDFLAGS)

$(TARGET_STOP): rp1_pio_stop.c rp1_servo_pwm.h
	$(CC) -O2 -Wall -Wextra -Werror $(PKG_CFLAGS) rp1_pio_stop.c -o $@ -pthread $(PKG_LIBS)

tests: all $(TEST_FRAME) $(TEST_VERIFY) $(TEST_LOW)

$(TEST_FRAME): tests/test_frame_builder.c rp1_servo_pwm.c rp1_servo_pwm.h $(PIO_HDR)
	$(CC) -O2 -Wall -Wextra -Werror $(PKG_CFLAGS) tests/test_frame_builder.c rp1_servo_pwm.c -o $@ -pthread $(PKG_LIBS)

$(TEST_VERIFY): tests/verify_waveforms.c $(TARGET_SO) $(CAP_HDR)
	$(CC) -O2 -Wall -Wextra -Werror $(PKG_CFLAGS) -Itests tests/verify_waveforms.c -o $@ -L. -Wl,-rpath,'$$ORIGIN/..' -lrp1_servo_pwm -pthread $(PKG_LIBS) -lm

$(TEST_LOW): tests/check_pins_low.c rp1_servo_pwm.h
	$(CC) -O2 -Wall -Wextra -Werror $(PKG_CFLAGS) tests/check_pins_low.c -o $@ -pthread $(PKG_LIBS)

clean:
	rm -f $(TARGET_SO) $(TARGET_STOP) $(PIO_HDR) $(CAP_HDR) $(TEST_FRAME) $(TEST_VERIFY) $(TEST_LOW)
