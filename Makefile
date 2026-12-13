CC ?= gcc
ifeq ($(shell uname -m),arm64)
ARCH = -mcpu=native
else
ARCH = -march=native
endif
CFLAGS ?= -O3 $(ARCH) -fPIC -Wall -Wextra
UNAME := $(shell uname)
ifeq ($(UNAME),Darwin)
LIB = kernel/libqkernels.dylib
else
LIB = kernel/libqkernels.so
endif

.PHONY: all kernel test experiments report clean
all: kernel test experiments report

kernel: $(LIB)
$(LIB): kernel/qkernels.c
	$(CC) $(CFLAGS) -shared -o $@ $<

test: kernel
	python3 -m pytest -q

experiments: kernel
	python3 scripts/run_experiments.py

report:
	python3 scripts/report.py

clean:
	rm -f kernel/*.so kernel/*.dylib
