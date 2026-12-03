CC ?= cc
AR ?= ar
BUILD_DIR := build
# Optional SIMD flags for x86_64 builds: e.g. `make ARCH_FLAGS="-mavx2 -mfma"`
ARCH_FLAGS ?=
CFLAGS_COMMON = -std=c11 -O3 -Wall -Wextra -Werror $(ARCH_FLAGS) -Iinclude
CFLAGS_ASAN   = -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
LDFLAGS       = -lm

CORE_SRCS = src/sparky_math.c src/sparky_engine.c
CORE_OBJS = $(BUILD_DIR)/sparky_math.o $(BUILD_DIR)/sparky_engine.o

.PHONY: all test test-asan wasm clean

all: $(BUILD_DIR)/libsparky.a $(BUILD_DIR)/test_sparky

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/sparky_math.o: src/sparky_math.c include/sparky.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

$(BUILD_DIR)/sparky_engine.o: src/sparky_engine.c include/sparky.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

$(BUILD_DIR)/sparky_wasm.o: src/sparky_wasm.c include/sparky.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

$(BUILD_DIR)/libsparky.a: $(CORE_OBJS)
	$(AR) rcs $@ $(CORE_OBJS)

$(BUILD_DIR)/test_sparky: $(BUILD_DIR)/libsparky.a $(BUILD_DIR)/sparky_wasm.o tests/test_sparky.c include/sparky.h
	$(CC) $(CFLAGS_COMMON) -o $@ tests/test_sparky.c $(BUILD_DIR)/sparky_wasm.o $(BUILD_DIR)/libsparky.a $(LDFLAGS)

test: $(BUILD_DIR)/test_sparky
	./$(BUILD_DIR)/test_sparky

test-asan: $(CORE_SRCS) src/sparky_wasm.c tests/test_sparky.c include/sparky.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_ASAN) -o $(BUILD_DIR)/test_sparky_asan $(CORE_SRCS) src/sparky_wasm.c tests/test_sparky.c $(LDFLAGS)
	./$(BUILD_DIR)/test_sparky_asan
	rm -f $(BUILD_DIR)/test_sparky_asan

# Build inference-only WebAssembly module (with SIMD128 enabled for Cloudflare Workers V8)
wasm: $(CORE_SRCS) src/sparky_wasm.c include/sparky.h | $(BUILD_DIR)
	emcc -O3 -msimd128 -DSPARKY_INFERENCE_ONLY -std=c11 -Wall -Wextra -Werror -Iinclude $(CORE_SRCS) src/sparky_wasm.c \
		-s STANDALONE_WASM=1 \
		-s ALLOW_MEMORY_GROWTH=1 \
		-s INITIAL_MEMORY=16777216 \
		-s MAXIMUM_MEMORY=100663296 \
		-s EXPORTED_FUNCTIONS='["_sparky_wasm_alloc","_sparky_wasm_free","_sparky_wasm_init_compact","_sparky_wasm_load_spky","_sparky_wasm_get_config","_sparky_wasm_draft","_sparky_wasm_draft_ex","_sparky_wasm_stats"]' \
		--no-entry -o $(BUILD_DIR)/sparky.wasm

clean:
	rm -rf $(BUILD_DIR)
