# Standalone Ultra-Fast Bayer 1x Burst Fusion (`bayer1x-fast`, `bayer-z8-direct`, `z8-unpack`, `z8-stack`)
# Targets:
#   make [host]     - Native host build (macOS arm64, Linux arm64, or x86-64)
#   make a53        - Static Linux/AArch64 Cortex-A53 cross-build (aarch64-linux-gnu-g++)
#   make sanitize   - Host ASan+UBSan build
#   make clean      - Remove build/

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXX ?= c++
A53_CXX ?= aarch64-linux-gnu-g++

HOST_ARCH_FLAGS :=
ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    HOST_ARCH_FLAGS := -mcpu=apple-m1
  endif
endif

COMMON_FLAGS := -std=c++20 -pthread -Wall -Wextra -Werror -ffp-contract=off -DEXACT_ROUND=3
OPT_FLAGS := -O3
SAN_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
A53_FLAGS := -static -s -mcpu=cortex-a53 -mno-outline-atomics -Wno-psabi

# Enable bit-exact R4 NEON demosaic by default on real ARM64 hosts (override with USE_R4_COLOUR=0).
# For A53 static cross-builds, configurable separately (A53_USE_R4_COLOUR=0 keeps exact scalar TCG parity).
USE_R4_COLOUR ?= 1
A53_USE_R4_COLOUR ?= 0
ifeq ($(USE_R4_COLOUR),1)
  HOST_R4_FLAG := -DBAYER1X_USE_R4_COLOUR
else
  HOST_R4_FLAG :=
endif
ifeq ($(A53_USE_R4_COLOUR),1)
  A53_R4_FLAG := -DBAYER1X_USE_R4_COLOUR
else
  A53_R4_FLAG :=
endif

SRC_DIR := src
WVDC_DIR := src/wvdc

CORE_SRCS := $(SRC_DIR)/main.cpp $(SRC_DIR)/dng.cpp $(SRC_DIR)/fusion.cpp $(SRC_DIR)/rgb.cpp
WVDC_SRCS := $(WVDC_DIR)/ticoraw_dec.cpp \
             $(WVDC_DIR)/nev_container.cpp \
             $(WVDC_DIR)/arw_container.cpp \
             $(WVDC_DIR)/arw6_dec.cpp \
             $(WVDC_DIR)/dng_writer.cpp \
             $(WVDC_DIR)/session_api.cpp \
             $(WVDC_DIR)/c_api.cpp

CORE_HDRS := $(SRC_DIR)/edge.hpp $(SRC_DIR)/kernels.hpp $(SRC_DIR)/neon.hpp $(SRC_DIR)/colour.hpp
NEF_HDRS := $(SRC_DIR)/direct_metrics.hpp $(SRC_DIR)/indexed_packet.hpp $(SRC_DIR)/indexed_pull.hpp \
            $(WVDC_DIR)/packet_index.inc $(WVDC_DIR)/vertical_band.inc $(WVDC_DIR)/packet_impl.inc

CORE_INC := -I$(SRC_DIR)
NEF_INC := -I$(SRC_DIR) -I$(WVDC_DIR)/include -I$(WVDC_DIR)
NEF_DEFS := -DBAYER1X_WITH_NEF -DNIJINWVDC_STATIC

BUILD := build
A53_BUILD := $(BUILD)/a53
SAN_BUILD := $(BUILD)/san

.PHONY: all host a53 sanitize clean

all: host

host: $(BUILD)/bayer1x-fast $(BUILD)/bayer-z8-direct $(BUILD)/z8-unpack $(BUILD)/z8-stack $(BUILD)/z8-stack-staged

a53: $(A53_BUILD)/bayer1x-fast $(A53_BUILD)/bayer-z8-direct $(A53_BUILD)/z8-unpack $(A53_BUILD)/z8-stack $(A53_BUILD)/z8-stack-staged

sanitize: $(SAN_BUILD)/bayer1x-fast $(SAN_BUILD)/bayer-z8-direct $(SAN_BUILD)/z8-unpack

$(BUILD) $(A53_BUILD) $(SAN_BUILD):
	@mkdir -p $@

$(BUILD)/bayer1x-fast: $(CORE_SRCS) $(CORE_HDRS) | $(BUILD)
	$(CXX) $(HOST_ARCH_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(EXTRA_CXXFLAGS) $(CORE_INC) $(CORE_SRCS) -o $@

$(BUILD)/bayer-z8-direct: $(CORE_SRCS) $(WVDC_SRCS) $(CORE_HDRS) $(NEF_HDRS) | $(BUILD)
	$(CXX) $(HOST_ARCH_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(NEF_DEFS) $(EXTRA_CXXFLAGS) $(NEF_INC) $(CORE_SRCS) $(WVDC_SRCS) -o $@

$(BUILD)/z8-unpack: $(SRC_DIR)/indexed_unpack.cpp $(WVDC_SRCS) $(NEF_HDRS) | $(BUILD)
	$(CXX) $(HOST_ARCH_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) -DNIJINWVDC_STATIC $(EXTRA_CXXFLAGS) $(NEF_INC) $(SRC_DIR)/indexed_unpack.cpp $(WVDC_SRCS) -o $@

$(BUILD)/z8-stack: scripts/z8-stack | $(BUILD)
	cp $< $@ && chmod +x $@

$(BUILD)/z8-stack-staged: scripts/z8-stack-staged | $(BUILD)
	cp $< $@ && chmod +x $@

$(A53_BUILD)/bayer1x-fast: $(CORE_SRCS) $(CORE_HDRS) | $(A53_BUILD)
	$(A53_CXX) $(A53_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(A53_R4_FLAG) $(EXTRA_CXXFLAGS) $(CORE_INC) $(CORE_SRCS) -o $@

$(A53_BUILD)/bayer-z8-direct: $(CORE_SRCS) $(WVDC_SRCS) $(CORE_HDRS) $(NEF_HDRS) | $(A53_BUILD)
	$(A53_CXX) $(A53_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(A53_R4_FLAG) $(NEF_DEFS) $(EXTRA_CXXFLAGS) $(NEF_INC) $(CORE_SRCS) $(WVDC_SRCS) -o $@

$(A53_BUILD)/z8-unpack: $(SRC_DIR)/indexed_unpack.cpp $(WVDC_SRCS) $(NEF_HDRS) | $(A53_BUILD)
	$(A53_CXX) $(A53_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) -DNIJINWVDC_STATIC $(EXTRA_CXXFLAGS) $(NEF_INC) $(SRC_DIR)/indexed_unpack.cpp $(WVDC_SRCS) -o $@

$(A53_BUILD)/z8-stack: scripts/z8-stack | $(A53_BUILD)
	cp $< $@ && chmod +x $@

$(A53_BUILD)/z8-stack-staged: scripts/z8-stack-staged | $(A53_BUILD)
	cp $< $@ && chmod +x $@

$(SAN_BUILD)/bayer1x-fast: $(CORE_SRCS) $(CORE_HDRS) | $(SAN_BUILD)
	$(CXX) $(HOST_ARCH_FLAGS) $(SAN_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(EXTRA_CXXFLAGS) $(CORE_INC) $(CORE_SRCS) -o $@

$(SAN_BUILD)/bayer-z8-direct: $(CORE_SRCS) $(WVDC_SRCS) $(CORE_HDRS) $(NEF_HDRS) | $(SAN_BUILD)
	$(CXX) $(HOST_ARCH_FLAGS) $(SAN_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(NEF_DEFS) $(EXTRA_CXXFLAGS) $(NEF_INC) $(CORE_SRCS) $(WVDC_SRCS) -o $@

$(SAN_BUILD)/z8-unpack: $(SRC_DIR)/indexed_unpack.cpp $(WVDC_SRCS) $(NEF_HDRS) | $(SAN_BUILD)
	$(CXX) $(HOST_ARCH_FLAGS) $(SAN_FLAGS) $(COMMON_FLAGS) -DNIJINWVDC_STATIC $(EXTRA_CXXFLAGS) $(NEF_INC) $(SRC_DIR)/indexed_unpack.cpp $(WVDC_SRCS) -o $@

clean:
	rm -rf $(BUILD)
