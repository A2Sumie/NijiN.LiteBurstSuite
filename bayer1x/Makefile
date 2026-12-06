# Standalone Ultra-Fast Bayer 1x Burst Fusion Engine (`bayer1x-fast`, `bayer-z8-direct`, `z8-unpack`, `z8-stack`)
# Targets:
#   make [host]     - Native host CLI binaries + static embeddable libraries (macOS arm64, Linux arm64, x86-64)
#   make lib        - Static embeddable C++ libraries (build/libbayer1x.a, build/libbayer1x-nef.a)
#   make a53        - Static Linux/AArch64 Cortex-A53 cross-build (aarch64-linux-gnu-g++)
#   make sanitize   - Host ASan+UBSan build
#   make clean      - Remove build/
#
# Modes:
#   Default (STRICT_EXACT=0): Tier-B effectively lossless mode (<=1 LSB, zero metric regression, zero fdiv in NEON colour)
#   STRICT_EXACT=1:           Tier-A strictly 0-bit-diff mode vs frozen R5 / bayer1x-v1

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXX ?= c++
AR ?= ar
A53_CXX ?= aarch64-linux-gnu-g++

HOST_ARCH_FLAGS :=
ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    HOST_ARCH_FLAGS := -mcpu=apple-m1
  endif
endif

STRICT_EXACT ?= 0
ifeq ($(STRICT_EXACT),1)
  MODE_FLAGS := -ffp-contract=off -DBAYER1X_STRICT_EXACT
else
  MODE_FLAGS := -ffp-contract=fast
endif

COMMON_FLAGS := -std=c++20 -pthread -Wall -Wextra -Werror $(MODE_FLAGS) -DEXACT_ROUND=3
OPT_FLAGS := -O3
SAN_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
A53_FLAGS := -static -s -mcpu=cortex-a53 -mno-outline-atomics -Wno-psabi

# Enable NEON demosaic (colour.hpp) on both real ARM64 hosts and Cortex-A53 static builds.
USE_R4_COLOUR ?= 1
A53_USE_R4_COLOUR ?= 1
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

INC_DIR := include
SRC_DIR := src
WVDC_DIR := src/wvdc

LIB_SRCS := $(SRC_DIR)/pipeline.cpp $(SRC_DIR)/dng.cpp $(SRC_DIR)/fusion.cpp $(SRC_DIR)/rgb.cpp $(SRC_DIR)/sr.cpp
CORE_SRCS := $(SRC_DIR)/main.cpp $(LIB_SRCS)
WVDC_SRCS := $(WVDC_DIR)/ticoraw_dec.cpp \
             $(WVDC_DIR)/nev_container.cpp \
             $(WVDC_DIR)/arw_container.cpp \
             $(WVDC_DIR)/arw6_dec.cpp \
             $(WVDC_DIR)/dng_writer.cpp \
             $(WVDC_DIR)/session_api.cpp \
             $(WVDC_DIR)/c_api.cpp

CORE_HDRS := $(INC_DIR)/bayer1x.hpp $(SRC_DIR)/edge.hpp $(SRC_DIR)/kernels.hpp $(SRC_DIR)/neon.hpp $(SRC_DIR)/colour.hpp $(SRC_DIR)/sr.hpp
NEF_HDRS := $(SRC_DIR)/direct_metrics.hpp $(SRC_DIR)/indexed_packet.hpp $(SRC_DIR)/indexed_pull.hpp \
            $(WVDC_DIR)/packet_index.inc $(WVDC_DIR)/vertical_band.inc $(WVDC_DIR)/packet_impl.inc

CORE_INC := -I$(INC_DIR) -I$(SRC_DIR)
NEF_INC := -I$(INC_DIR) -I$(SRC_DIR) -I$(WVDC_DIR)/include -I$(WVDC_DIR)
NEF_DEFS := -DBAYER1X_WITH_NEF -DNIJINWVDC_STATIC

BUILD := build
OBJ_DIR := $(BUILD)/obj
A53_BUILD := $(BUILD)/a53
SAN_BUILD := $(BUILD)/san

LIB_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/dng_%.o,$(LIB_SRCS))
NEF_LIB_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/nef_%.o,$(LIB_SRCS)) \
                $(patsubst $(WVDC_DIR)/%.cpp,$(OBJ_DIR)/wvdc_%.o,$(WVDC_SRCS))

.PHONY: all host lib a53 sanitize clean

all: host

host: $(BUILD)/bayer1x-fast $(BUILD)/bayer-z8-direct $(BUILD)/z8-unpack $(BUILD)/z8-stack $(BUILD)/z8-stack-staged

lib: $(BUILD)/libbayer1x.a $(BUILD)/libbayer1x-nef.a

a53: $(A53_BUILD)/bayer1x-fast $(A53_BUILD)/bayer-z8-direct $(A53_BUILD)/z8-unpack $(A53_BUILD)/z8-stack $(A53_BUILD)/z8-stack-staged

sanitize: $(SAN_BUILD)/bayer1x-fast $(SAN_BUILD)/bayer-z8-direct $(SAN_BUILD)/z8-unpack

$(BUILD) $(OBJ_DIR) $(A53_BUILD) $(SAN_BUILD):
	@mkdir -p $@

$(OBJ_DIR)/dng_%.o: $(SRC_DIR)/%.cpp $(CORE_HDRS) | $(OBJ_DIR)
	$(CXX) $(HOST_ARCH_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(EXTRA_CXXFLAGS) $(CORE_INC) -c $< -o $@

$(OBJ_DIR)/nef_%.o: $(SRC_DIR)/%.cpp $(CORE_HDRS) $(NEF_HDRS) | $(OBJ_DIR)
	$(CXX) $(HOST_ARCH_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(NEF_DEFS) $(EXTRA_CXXFLAGS) $(NEF_INC) -c $< -o $@

$(OBJ_DIR)/wvdc_%.o: $(WVDC_DIR)/%.cpp $(NEF_HDRS) | $(OBJ_DIR)
	$(CXX) $(HOST_ARCH_FLAGS) $(OPT_FLAGS) $(COMMON_FLAGS) $(HOST_R4_FLAG) $(NEF_DEFS) $(EXTRA_CXXFLAGS) $(NEF_INC) -c $< -o $@

$(BUILD)/libbayer1x.a: $(LIB_OBJS) | $(BUILD)
	$(AR) rcs $@ $^

$(BUILD)/libbayer1x-nef.a: $(NEF_LIB_OBJS) | $(BUILD)
	$(AR) rcs $@ $^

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
