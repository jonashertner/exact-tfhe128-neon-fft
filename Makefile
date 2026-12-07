CC = clang
CFLAGS = -O3 -mcpu=native -ffp-contract=off -Wall -Wextra -Wno-unused-function
LDFLAGS = -lm
LEAN = lean

HEADERS := src/common.h \
           src/algo_3adic.h \
           src/algo_2adic_nussbaumer.h \
           src/algo_crt_ntt.h \
           src/algo_fft_double.h \
           src/algo_karatsuba.h \
           src/exact_dd_twiddles.h

TARGETS := bench_main bench_tfhe_ep profile_breakdown

.PHONY: all lean clean

all: $(TARGETS)

bench_main: src/bench_main.c $(HEADERS)
	$(CC) $(CFLAGS) -Isrc -o $@ $< $(LDFLAGS)

bench_tfhe_ep: src/bench_tfhe_ep.c $(HEADERS)
	$(CC) $(CFLAGS) -Isrc -o $@ $< $(LDFLAGS)

profile_breakdown: src/profile_breakdown.c $(HEADERS)
	$(CC) $(CFLAGS) -Isrc -o $@ $< $(LDFLAGS)

lean:
	$(LEAN) lean/PM1_3AdicRing.lean

clean:
	rm -f $(TARGETS)
