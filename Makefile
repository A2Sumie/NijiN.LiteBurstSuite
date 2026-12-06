UNAME_S := $(shell uname -s)
REPO_ROOT := $(abspath ../..)
PMAP_FLAGS := -ffile-prefix-map=$(REPO_ROOT)=. -fmacro-prefix-map=$(REPO_ROOT)=. -fdebug-prefix-map=$(REPO_ROOT)=. -ffile-prefix-map=$(HOME)=~
TOOLS_BASE := $(if $(wildcard ../libraw-heraw),..,$(if $(wildcard ../../../tools/libraw-heraw),../../../tools,..))
LIBRAW_DIR ?= $(TOOLS_BASE)/libraw-heraw
SVT_DIR ?= $(TOOLS_BASE)/svt-jpeg-xs
WVDC_DIR ?= $(TOOLS_BASE)/nraw-bayer-draft
CODEC_DIR ?= $(TOOLS_BASE)/codec-deps
BAYER1X_DIR ?= bayer1x
BAYER1X_SRCS := $(BAYER1X_DIR)/src/pipeline.cpp $(BAYER1X_DIR)/src/dng.cpp \
	$(BAYER1X_DIR)/src/fusion.cpp $(BAYER1X_DIR)/src/rgb.cpp $(BAYER1X_DIR)/src/sr.cpp
BAYER1X_HDRS := $(BAYER1X_DIR)/include/bayer1x.hpp $(BAYER1X_DIR)/src/edge.hpp \
	$(BAYER1X_DIR)/src/kernels.hpp $(BAYER1X_DIR)/src/neon.hpp $(BAYER1X_DIR)/src/colour.hpp \
	$(BAYER1X_DIR)/src/sr.hpp $(BAYER1X_DIR)/src/direct_metrics.hpp \
	$(BAYER1X_DIR)/src/indexed_packet.hpp $(BAYER1X_DIR)/src/indexed_pull.hpp \
	$(BAYER1X_DIR)/src/wvdc/packet_index.inc $(BAYER1X_DIR)/src/wvdc/vertical_band.inc \
	$(BAYER1X_DIR)/src/wvdc/packet_impl.inc
BAYER1X_INC := -I$(BAYER1X_DIR)/include
BAYER1X_BUILD_INC := -I$(BAYER1X_DIR)/include -I$(BAYER1X_DIR)/src -I$(BAYER1X_DIR)/src/wvdc/include -I$(BAYER1X_DIR)/src/wvdc
BAYER1X_COMMON_DEFS := -DEXACT_ROUND=3 -DBAYER1X_WITH_NEF -DNIJINWVDC_STATIC
BAYER1X_HOST_LIB := build/bayer1x/libbayer1x_embed.a
BAYER1X_ASAN_LIB := build/bayer1x_asan/libbayer1x_embed.a
BAYER1X_WIN_LIB := build/bayer1x_win/libbayer1x_embed.a
BAYER1X_LINUX_LIB := build/bayer1x_linux/libbayer1x_embed.a
HQ_DEFINES := -DHQ_FROZEN_M1_ARITHMETIC -DHQ_CAMERA_ANCHOR_UNITS -DHQ_CROSS_POWER -DHQ_BROAD_FIELD -DHQ_EXACT_EMPTY_ROWS -include sub100_task_qos.hpp
WVDC_SRCS := $(WVDC_DIR)/src/nev_container.cpp $(WVDC_DIR)/src/arw_container.cpp \
	$(WVDC_DIR)/src/ticoraw_dec.cpp $(WVDC_DIR)/src/arw6_dec.cpp \
	$(WVDC_DIR)/src/dng_writer.cpp $(WVDC_DIR)/src/session_api.cpp $(WVDC_DIR)/src/c_api.cpp
WVDC_FLAGS := -DHERAW_HAS_WVDC -DNIJINWVDC_STATIC -I. $(BAYER1X_INC) -I$(LIBRAW_DIR) -I$(WVDC_DIR)/include
CODEC_STATIC_DEFS := -DJXL_STATIC_DEFINE -DJXL_THREADS_STATIC_DEFINE -DJXL_CMS_STATIC_DEFINE -DOPJ_STATIC
CODEC_LIBS_LIST = $(1)/lib/libjxl.a $(1)/lib/libjxl_cms.a $(1)/lib/libjxl_threads.a $(1)/lib/libhwy.a \
	$(1)/lib/libbrotlienc.a $(1)/lib/libbrotlidec.a $(1)/lib/libbrotlicommon.a \
	$(1)/lib/libopenjp2.a $(1)/lib/libwebpmux.a $(1)/lib/libwebp.a $(1)/lib/libsharpyuv.a $(1)/lib/libjpeg.a

ifeq ($(UNAME_S),Linux)
CXX ?= g++
CODEC_HOST_INC := -I$(CODEC_DIR)/linux64/include -I$(CODEC_DIR)/linux64/include/openjpeg-2.5 $(CODEC_STATIC_DEFS)
CODEC_HOST_LIBS := $(call CODEC_LIBS_LIST,$(CODEC_DIR)/linux64)
CXXFLAGS ?= -std=gnu++20 -O3 -mavx2 -mfma -ffp-contract=fast $(PMAP_FLAGS) $(HQ_DEFINES) -DLIBRAW_NODLL $(WVDC_FLAGS) $(CODEC_HOST_INC) -Wall -Wextra -Werror
LIBRAW_LIB := $(shell [ -f $(LIBRAW_DIR)/build-linux64/libraw_r.a ] && echo $(LIBRAW_DIR)/build-linux64/libraw_r.a || echo $(LIBRAW_DIR)/lib/.libs/libraw_r.a)
SVT_HOST_LIB := $(SVT_DIR)/build-linux64/libSvtJpegxs.a
WVDC_HOST_LIB := build/wvdc/libnijinWVDC.a
LINUX_ZLIB_NATIVE := $(shell [ -f $(SVT_DIR)/zlib-linux64/libzs.a ] && echo $(SVT_DIR)/zlib-linux64/libzs.a || echo -lz)
LDFLAGS := -static-libstdc++ -static-libgcc -Wl,-s $(LINUX_ZLIB_NATIVE) -ldl -lm -lpthread
HQ_METAL_OBJS := build/hq_metal/hq_metal_stubs.o
HQ_METAL_ASAN_OBJS := build/hq_metal_asan/hq_metal_stubs.o
HOST_GPU_OBJ := $(HQ_METAL_OBJS)
HOST_TARGETS := nijinLBS nijinLBS_observer build/nijinLBS_observer
else
CXX ?= clang++
CODEC_HOST_INC := -I$(CODEC_DIR)/mac/include -I$(CODEC_DIR)/mac/include/openjpeg-2.5 $(CODEC_STATIC_DEFS)
CODEC_HOST_LIBS := $(call CODEC_LIBS_LIST,$(CODEC_DIR)/mac)
CXXFLAGS ?= -std=c++20 -O3 -mcpu=apple-m1 $(PMAP_FLAGS) $(HQ_DEFINES) $(WVDC_FLAGS) $(CODEC_HOST_INC) -Wall -Wextra -Werror
LIBRAW_LIB := $(LIBRAW_DIR)/lib/.libs/libraw_r.a
SVT_HOST_LIB := $(SVT_DIR)/build-mac/libSvtJpegxs.a
WVDC_HOST_LIB := build/wvdc/libnijinWVDC.a
LCMS2_MAC_LIB := $(shell [ -f /opt/homebrew/opt/little-cms2/lib/liblcms2.a ] && echo /opt/homebrew/opt/little-cms2/lib/liblcms2.a || echo -llcms2)
LDFLAGS := $(LCMS2_MAC_LIB) -lz -lm -lpthread -framework Metal -framework Foundation -framework Vision -framework CoreGraphics -framework CoreVideo
HQ_METAL_OBJS := build/hq_metal/manifold_score.o build/hq_metal/q4_phase40.o build/hq_metal/rhs_gpu.o \
	build/hq_metal/qrows.o build/hq_metal/sharp_resident.o build/hq_metal/sharp_native.o \
	build/hq_metal/blur_device.o build/hq_metal/measured_lattice.o build/hq_metal/peaks_chart.o
HQ_METAL_ASAN_OBJS := $(patsubst build/hq_metal/%.o,build/hq_metal_asan/%.o,$(HQ_METAL_OBJS))
HOST_GPU_OBJ := heraw_gpu_metal.o heraw_autoframe_mac.o $(HQ_METAL_OBJS)
HOST_TARGETS := nijinLBS nijinLBS_observer build/nijinLBS_observer nijinLBS_gui nijinLBS.exe nijinLBS_gui.exe nijinLBS_linux
endif

WIN_CXX ?= x86_64-w64-mingw32-g++
WIN_WINDRES ?= x86_64-w64-mingw32-windres
WIN_CODEC_INC := -I$(CODEC_DIR)/win64/include -I$(CODEC_DIR)/win64/include/openjpeg-2.5 $(CODEC_STATIC_DEFS)
WIN_CODEC_LIBS := $(call CODEC_LIBS_LIST,$(CODEC_DIR)/win64)
WIN_CXXFLAGS ?= -std=gnu++20 -O3 -mavx2 -mfma -ffp-contract=fast -Wa,-muse-unaligned-vector-move $(PMAP_FLAGS) -D_WIN32_WINNT=0x0602 -D__USE_MINGW_ANSI_STDIO=1 -DLIBRAW_NODLL $(WVDC_FLAGS) $(WIN_CODEC_INC) \
	-I$(SVT_DIR)/zlib-src -I$(SVT_DIR)/zlib-win64 -Wall -Wextra -Werror
WIN_LIBRAW := $(LIBRAW_DIR)/build-win64/libraw_r.a
WIN_SVT_LIB := $(SVT_DIR)/build-win64/libSvtJpegxs.a
WIN_WVDC_LIB := build/wvdc_win/libnijinWVDC.a
WIN_ZLIB := $(SVT_DIR)/zlib-win64/libzs.a
WIN_LDFLAGS := -static -static-libgcc -static-libstdc++ -Wl,-s -Wl,--stack,33554432 -lws2_32 -lshell32 -lm -lpthread

LINUX_CXX ?= x86_64-unknown-linux-gnu-g++
LINUX_AR ?= x86_64-unknown-linux-gnu-ar
LINUX_CODEC_INC := -I$(CODEC_DIR)/linux64/include -I$(CODEC_DIR)/linux64/include/openjpeg-2.5 $(CODEC_STATIC_DEFS)
LINUX_CODEC_LIBS := $(call CODEC_LIBS_LIST,$(CODEC_DIR)/linux64)
LINUX_CXXFLAGS ?= -std=gnu++20 -O3 -mavx2 -mfma -ffp-contract=fast $(PMAP_FLAGS) -DLIBRAW_NODLL $(WVDC_FLAGS) $(LINUX_CODEC_INC) \
	-I$(SVT_DIR)/zlib-src -I$(SVT_DIR)/zlib-linux64 -Wall -Wextra -Werror
LINUX_LIBRAW := $(LIBRAW_DIR)/build-linux64/libraw_r.a
LINUX_SVT_LIB := $(SVT_DIR)/build-linux64/libSvtJpegxs.a
LINUX_WVDC_LIB := build/wvdc_linux/libnijinWVDC.a
LINUX_ZLIB := $(SVT_DIR)/zlib-linux64/libzs.a
LINUX_LDFLAGS := -static-libstdc++ -static-libgcc -Wl,-s -Wl,-z,noexecstack -ldl -lm -lpthread

HDRS := nj_1x_debayer.hpp nj_native_colour.hpp nj_noise_band.hpp nj_phase_refine.hpp nj_rigid.hpp heraw_photo_flux_sharp.hpp heraw_scale_4to3.hpp heraw_tele_roi.hpp heraw_preview_jpeg.hpp heraw_autoframe.hpp heraw_types.hpp heraw_cfa_contract.hpp heraw_bayer_preproc.hpp heraw_xtrans_preproc.hpp heraw_xtrans_refine.hpp heraw_fs_utf8.hpp heraw_version.hpp heraw_cpu_cache.hpp heraw_exif_io.hpp heraw_codecs_extra.hpp heraw_nlens.hpp heraw_eval_metrology.hpp heraw_focus_meta.hpp heraw_burst_planner.hpp heraw_libraw_dyn.hpp \
	heraw_wvdc_router.hpp heraw_wavelet_noise.hpp heraw_stage4c_subspace.hpp heraw_preview2_modules.hpp \
	heraw_hq_manifold.hpp heraw_motion_surface_ref.hpp native_field.hpp sub100_task_qos.hpp heraw_fast_preview.hpp $(BAYER1X_DIR)/include/bayer1x.hpp \
	heraw_gpu_backend.hpp heraw_gpu_vulkan.hpp heraw_gpu_spirv.hpp heraw_cpu_stage45.hpp heraw_bayer_stage45.hpp heraw_xtrans_stage45.hpp $(wildcard heraw_suite_*.hpp)
GUI_HDRS := heraw_fs_utf8.hpp heraw_brand_assets.hpp heraw_version.hpp heraw_cpu_cache.hpp heraw_gui_i18n.hpp heraw_preview_jpeg.hpp heraw_focus_meta.hpp
VERSION := $(shell awk '$$2 == "NIJIN_VERSION" { gsub(/"/, "", $$3); print $$3 }' heraw_version.hpp)

all: $(HOST_TARGETS)

build/wvdc/%.o: $(WVDC_DIR)/src/%.cpp $(WVDC_DIR)/include/nijinWVDC.h $(WVDC_DIR)/src/codec_internal.h $(WVDC_DIR)/src/quant_model_internal.h $(WVDC_DIR)/src/focus_meta_internal.h $(WVDC_DIR)/src/simd_platform.h $(WVDC_DIR)/src/worker_pool.h $(WVDC_DIR)/src/tiff_internal.h
	@mkdir -p build/wvdc
	$(CXX) -O3 $(PMAP_FLAGS) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma -ffp-contract=fast,-std=c++20 -mcpu=apple-m1) -Wall -Wextra -Werror -DNIJINWVDC_STATIC -I$(WVDC_DIR)/include -c $< -o $@

$(WVDC_HOST_LIB): $(patsubst $(WVDC_DIR)/src/%.cpp,build/wvdc/%.o,$(WVDC_SRCS))
	ar rcs $@ $^

build/wvdc_win/%.o: $(WVDC_DIR)/src/%.cpp $(WVDC_DIR)/include/nijinWVDC.h $(WVDC_DIR)/src/codec_internal.h $(WVDC_DIR)/src/quant_model_internal.h $(WVDC_DIR)/src/focus_meta_internal.h $(WVDC_DIR)/src/simd_platform.h $(WVDC_DIR)/src/worker_pool.h $(WVDC_DIR)/src/tiff_internal.h
	@mkdir -p build/wvdc_win
	$(WIN_CXX) -O3 $(PMAP_FLAGS) -std=gnu++20 -mavx2 -mfma -ffp-contract=fast -Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0602 -D__USE_MINGW_ANSI_STDIO=1 -Wall -Wextra -Werror -DNIJINWVDC_STATIC -I$(WVDC_DIR)/include -c $< -o $@

$(WIN_WVDC_LIB): $(patsubst $(WVDC_DIR)/src/%.cpp,build/wvdc_win/%.o,$(WVDC_SRCS))
	x86_64-w64-mingw32-ar rcs $@ $^

build/wvdc_asan/%.o: $(WVDC_DIR)/src/%.cpp $(WVDC_DIR)/include/nijinWVDC.h $(WVDC_DIR)/src/codec_internal.h $(WVDC_DIR)/src/quant_model_internal.h $(WVDC_DIR)/src/focus_meta_internal.h $(WVDC_DIR)/src/simd_platform.h $(WVDC_DIR)/src/worker_pool.h $(WVDC_DIR)/src/tiff_internal.h
	@mkdir -p build/wvdc_asan
	$(CXX) -O2 -g $(PMAP_FLAGS) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma -ffp-contract=fast,-std=c++20) -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -Wall -Wextra -Werror -DNIJINWVDC_STATIC -I$(WVDC_DIR)/include -c $< -o $@

build/wvdc_asan/libnijinWVDC.a: $(patsubst $(WVDC_DIR)/src/%.cpp,build/wvdc_asan/%.o,$(WVDC_SRCS))
	ar rcs $@ $^

# Unidirectional static embed archives for standalone bayer1x (--engine fast-preview; zero WVDC symbol overlap)
BAYER1X_HOST_R4 := $(if $(filter Darwin,$(UNAME_S)),-DBAYER1X_USE_R4_COLOUR,)
build/bayer1x/%.o: $(BAYER1X_DIR)/src/%.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x
	$(CXX) -O3 $(PMAP_FLAGS) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma,-std=c++20 -mcpu=apple-m1) -ffp-contract=fast -Wall -Wextra -Werror $(BAYER1X_COMMON_DEFS) $(BAYER1X_HOST_R4) $(BAYER1X_BUILD_INC) -c $< -o $@

build/bayer1x/ticoraw_packet_only.o: $(BAYER1X_DIR)/src/wvdc/ticoraw_dec.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x
	$(CXX) -O3 $(PMAP_FLAGS) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma,-std=c++20 -mcpu=apple-m1) -ffp-contract=fast -Wall -Wextra -Werror -Wno-unused-function $(BAYER1X_COMMON_DEFS) -DBAYER1X_PACKET_ONLY $(BAYER1X_BUILD_INC) -c $< -o $@

$(BAYER1X_HOST_LIB): $(patsubst $(BAYER1X_DIR)/src/%.cpp,build/bayer1x/%.o,$(BAYER1X_SRCS)) build/bayer1x/ticoraw_packet_only.o
	ar rcs $@ $^

build/bayer1x_asan/%.o: $(BAYER1X_DIR)/src/%.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x_asan
	$(CXX) -O2 -g $(PMAP_FLAGS) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma,-std=c++20) -ffp-contract=fast -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror $(BAYER1X_COMMON_DEFS) $(BAYER1X_HOST_R4) $(BAYER1X_BUILD_INC) -c $< -o $@

build/bayer1x_asan/ticoraw_packet_only.o: $(BAYER1X_DIR)/src/wvdc/ticoraw_dec.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x_asan
	$(CXX) -O2 -g $(PMAP_FLAGS) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma,-std=c++20) -ffp-contract=fast -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-function $(BAYER1X_COMMON_DEFS) -DBAYER1X_PACKET_ONLY $(BAYER1X_BUILD_INC) -c $< -o $@

$(BAYER1X_ASAN_LIB): $(patsubst $(BAYER1X_DIR)/src/%.cpp,build/bayer1x_asan/%.o,$(BAYER1X_SRCS)) build/bayer1x_asan/ticoraw_packet_only.o
	ar rcs $@ $^

build/bayer1x_win/%.o: $(BAYER1X_DIR)/src/%.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x_win
	$(WIN_CXX) -O3 $(PMAP_FLAGS) -std=gnu++20 -mavx2 -mfma -ffp-contract=fast -Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0602 -D__USE_MINGW_ANSI_STDIO=1 -Wall -Wextra -Werror $(BAYER1X_COMMON_DEFS) $(BAYER1X_BUILD_INC) -c $< -o $@

build/bayer1x_win/ticoraw_packet_only.o: $(BAYER1X_DIR)/src/wvdc/ticoraw_dec.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x_win
	$(WIN_CXX) -O3 $(PMAP_FLAGS) -std=gnu++20 -mavx2 -mfma -ffp-contract=fast -Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0602 -D__USE_MINGW_ANSI_STDIO=1 -Wall -Wextra -Werror -Wno-unused-function $(BAYER1X_COMMON_DEFS) -DBAYER1X_PACKET_ONLY $(BAYER1X_BUILD_INC) -c $< -o $@

$(BAYER1X_WIN_LIB): $(patsubst $(BAYER1X_DIR)/src/%.cpp,build/bayer1x_win/%.o,$(BAYER1X_SRCS)) build/bayer1x_win/ticoraw_packet_only.o
	x86_64-w64-mingw32-ar rcs $@ $^

build/bayer1x_linux/%.o: $(BAYER1X_DIR)/src/%.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x_linux
	$(LINUX_CXX) -O3 $(PMAP_FLAGS) -std=gnu++20 -mavx2 -mfma -ffp-contract=fast -Wall -Wextra -Werror $(BAYER1X_COMMON_DEFS) $(BAYER1X_BUILD_INC) -c $< -o $@

build/bayer1x_linux/ticoraw_packet_only.o: $(BAYER1X_DIR)/src/wvdc/ticoraw_dec.cpp $(BAYER1X_HDRS)
	@mkdir -p build/bayer1x_linux
	$(LINUX_CXX) -O3 $(PMAP_FLAGS) -std=gnu++20 -mavx2 -mfma -ffp-contract=fast -Wall -Wextra -Werror -Wno-unused-function $(BAYER1X_COMMON_DEFS) -DBAYER1X_PACKET_ONLY $(BAYER1X_BUILD_INC) -c $< -o $@

$(BAYER1X_LINUX_LIB): $(patsubst $(BAYER1X_DIR)/src/%.cpp,build/bayer1x_linux/%.o,$(BAYER1X_SRCS)) build/bayer1x_linux/ticoraw_packet_only.o
	$(LINUX_AR) rcs $@ $^

heraw_gpu_metal.o: heraw_gpu_metal.mm heraw_gpu_backend.hpp heraw_types.hpp sub100_task_qos.hpp
	$(CXX) -std=c++20 -fobjc-arc -O3 -mcpu=apple-m1 $(PMAP_FLAGS) $(HQ_DEFINES) -Wall -Wextra -Werror -c heraw_gpu_metal.mm -o heraw_gpu_metal.o

heraw_autoframe_mac.o: heraw_autoframe_mac.mm heraw_autoframe.hpp heraw_focus_meta.hpp heraw_fs_utf8.hpp
	$(CXX) -std=c++20 -fobjc-arc -O3 -mcpu=apple-m1 $(PMAP_FLAGS) -Wall -Wextra -Werror -c heraw_autoframe_mac.mm -o heraw_autoframe_mac.o

build/hq_metal/hq_metal_stubs.o: hq_metal/hq_metal_stubs.cpp
	@mkdir -p build/hq_metal
	$(CXX) -std=gnu++20 -O3 $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal/manifold_score.o: hq_metal/manifold_score.mm hq_metal/packed.metal.inc hq_metal/score_host.inc hq_metal/poly_host.inc
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wno-deprecated-declarations -Ihq_metal -c $< -o $@

build/hq_metal/q4_phase40.o: hq_metal/q4_phase40.mm $(wildcard hq_metal/phase40/*.inc)
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wno-deprecated-declarations -DPHASE_LEAN -DPHASE_ORDERED_SCORE -Ihq_metal/phase40 -c $< -o $@

build/hq_metal/rhs_gpu.o: hq_metal/rhs_gpu.mm
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal/qrows.o: hq_metal/qrows.mm hq_metal/qrows.inc
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wno-deprecated-declarations -Ihq_metal -c $< -o $@

build/hq_metal/sharp_resident.o: hq_metal/sharp_resident.mm $(wildcard hq_metal/sharp_resident/*.inc)
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -Ihq_metal/sharp_resident -c $< -o $@

build/hq_metal/sharp_native.o: hq_metal/sharp_native.mm
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal/blur_device.o: hq_metal/blur_device.mm
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal/measured_lattice.o: hq_metal/measured_lattice.mm
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal/peaks_chart.o: hq_metal/peaks_chart.mm
	@mkdir -p build/hq_metal
	$(CXX) -std=c++20 -O3 -mcpu=apple-m1 -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

ASAN_HQ_FLAGS := -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer

build/hq_metal_asan/hq_metal_stubs.o: hq_metal/hq_metal_stubs.cpp
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=gnu++20 $(ASAN_HQ_FLAGS) $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal_asan/manifold_score.o: hq_metal/manifold_score.mm hq_metal/packed.metal.inc hq_metal/score_host.inc hq_metal/poly_host.inc
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wno-deprecated-declarations -Ihq_metal -c $< -o $@

build/hq_metal_asan/q4_phase40.o: hq_metal/q4_phase40.mm $(wildcard hq_metal/phase40/*.inc)
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wno-deprecated-declarations -DPHASE_LEAN -DPHASE_ORDERED_SCORE -Ihq_metal/phase40 -c $< -o $@

build/hq_metal_asan/rhs_gpu.o: hq_metal/rhs_gpu.mm
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal_asan/qrows.o: hq_metal/qrows.mm hq_metal/qrows.inc
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wno-deprecated-declarations -Ihq_metal -c $< -o $@

build/hq_metal_asan/sharp_resident.o: hq_metal/sharp_resident.mm $(wildcard hq_metal/sharp_resident/*.inc)
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -Ihq_metal/sharp_resident -c $< -o $@

build/hq_metal_asan/sharp_native.o: hq_metal/sharp_native.mm
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal_asan/blur_device.o: hq_metal/blur_device.mm
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal_asan/measured_lattice.o: hq_metal/measured_lattice.mm
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/hq_metal_asan/peaks_chart.o: hq_metal/peaks_chart.mm
	@mkdir -p build/hq_metal_asan
	$(CXX) -std=c++20 $(ASAN_HQ_FLAGS) -fobjc-arc $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

build/heraw_sr2x.o: heraw_sr2x.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c heraw_sr2x.cpp -o $@

nijinLBS: build/heraw_sr2x.o $(HOST_GPU_OBJ) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_HOST_LIB) $(WVDC_HOST_LIB) $(CODEC_HOST_LIBS)
	$(CXX) build/heraw_sr2x.o $(HOST_GPU_OBJ) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_HOST_LIB) $(WVDC_HOST_LIB) $(CODEC_HOST_LIBS) $(LDFLAGS) -o nijinLBS
	$(if $(filter Darwin,$(UNAME_S)),strip -x nijinLBS,)

observer: nijinLBS_observer build/nijinLBS_observer

nijinLBS_observer: heraw_sr2x.cpp $(HOST_GPU_OBJ) $(HDRS) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_HOST_LIB) $(WVDC_HOST_LIB) $(CODEC_HOST_LIBS)
	$(CXX) $(CXXFLAGS) -DNIJIN_ENABLE_LOO_TAP heraw_sr2x.cpp $(HOST_GPU_OBJ) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_HOST_LIB) $(WVDC_HOST_LIB) $(CODEC_HOST_LIBS) $(LDFLAGS) -o nijinLBS_observer
	$(if $(filter Darwin,$(UNAME_S)),strip -x nijinLBS_observer,)

build/nijinLBS_observer: nijinLBS_observer
	@mkdir -p build
	cp -f nijinLBS_observer build/nijinLBS_observer

nijinLBS_gui: heraw_sr2x_gui_mac.mm $(GUI_HDRS)
	$(CXX) -std=c++20 -fobjc-arc -O2 $(PMAP_FLAGS) -Wall -Wextra -Werror heraw_sr2x_gui_mac.mm -framework Cocoa -o nijinLBS_gui
	strip -x nijinLBS_gui

build/hq_metal/hq_metal_stubs_win.o: hq_metal/hq_metal_stubs.cpp
	@mkdir -p build/hq_metal
	$(WIN_CXX) -std=gnu++20 -O3 $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

nijinLBS.exe: heraw_sr2x.cpp $(HDRS) build/hq_metal/hq_metal_stubs_win.o $(WIN_LIBRAW) $(WIN_SVT_LIB) $(BAYER1X_WIN_LIB) $(WIN_WVDC_LIB) $(WIN_ZLIB) $(WIN_CODEC_LIBS)
	$(WIN_CXX) $(WIN_CXXFLAGS) $(HQ_DEFINES) heraw_sr2x.cpp build/hq_metal/hq_metal_stubs_win.o $(WIN_LIBRAW) $(WIN_SVT_LIB) $(BAYER1X_WIN_LIB) $(WIN_WVDC_LIB) $(WIN_CODEC_LIBS) $(WIN_ZLIB) $(WIN_LDFLAGS) -o nijinLBS.exe

heraw_sr2x_gui_res.o: heraw_sr2x_gui.rc heraw_sr2x_gui.manifest heraw_sr2x_gui.ico
	$(WIN_WINDRES) heraw_sr2x_gui.rc -O coff -o heraw_sr2x_gui_res.o

nijinLBS_gui.exe: heraw_sr2x_gui_win.cpp $(GUI_HDRS) heraw_sr2x_gui_res.o
	$(WIN_CXX) -std=gnu++20 -O2 $(PMAP_FLAGS) -municode -mwindows -D_WIN32_WINNT=0x0602 -D__USE_MINGW_ANSI_STDIO=1 -Wall -Wextra -Werror \
		heraw_sr2x_gui_win.cpp heraw_sr2x_gui_res.o \
		-static -static-libgcc -static-libstdc++ -Wl,-s \
		-lcomctl32 -lcomdlg32 -lshell32 -lole32 -luuid -lgdi32 -lgdiplus -lmsimg32 -ladvapi32 -o nijinLBS_gui.exe

build/wvdc_linux/%.o: $(WVDC_DIR)/src/%.cpp $(WVDC_DIR)/include/nijinWVDC.h $(WVDC_DIR)/src/codec_internal.h $(WVDC_DIR)/src/quant_model_internal.h $(WVDC_DIR)/src/focus_meta_internal.h $(WVDC_DIR)/src/simd_platform.h $(WVDC_DIR)/src/worker_pool.h $(WVDC_DIR)/src/tiff_internal.h
	@mkdir -p build/wvdc_linux
	$(LINUX_CXX) -O3 $(PMAP_FLAGS) -std=gnu++20 -mavx2 -mfma -ffp-contract=fast -Wall -Wextra -Werror -DNIJINWVDC_STATIC -I$(WVDC_DIR)/include -c $< -o $@

$(LINUX_WVDC_LIB): $(patsubst $(WVDC_DIR)/src/%.cpp,build/wvdc_linux/%.o,$(WVDC_SRCS))
	$(LINUX_AR) rcs $@ $^

build/hq_metal/hq_metal_stubs_linux.o: hq_metal/hq_metal_stubs.cpp
	@mkdir -p build/hq_metal
	$(LINUX_CXX) -std=gnu++20 -O3 $(PMAP_FLAGS) -Wall -Wextra -Werror -c $< -o $@

nijinLBS_linux: heraw_sr2x.cpp $(HDRS) build/hq_metal/hq_metal_stubs_linux.o $(LINUX_LIBRAW) $(LINUX_SVT_LIB) $(BAYER1X_LINUX_LIB) $(LINUX_WVDC_LIB) $(LINUX_ZLIB) $(LINUX_CODEC_LIBS)
	$(LINUX_CXX) $(LINUX_CXXFLAGS) $(HQ_DEFINES) heraw_sr2x.cpp build/hq_metal/hq_metal_stubs_linux.o $(LINUX_LIBRAW) $(LINUX_SVT_LIB) $(BAYER1X_LINUX_LIB) $(LINUX_WVDC_LIB) $(LINUX_CODEC_LIBS) $(LINUX_ZLIB) $(LINUX_LDFLAGS) -o nijinLBS_linux

.PHONY: all observer asan test-vulkan-lifetime test-gc2s-fold-colour test-xtrans-pipeline test-af2d test-scale-4to3 test-tele-roi test-autoframe test-grating-qa preview2-module-cli dmg windows-zip linux-tar clean

test-grating-qa: tests/test_grating_artifact_qa.py
	python3 tests/test_grating_artifact_qa.py --self-test

test-autoframe: tests/test_autoframe.cpp tests/mock_autoframe_plugin.c heraw_autoframe.hpp heraw_preview_jpeg.hpp heraw_focus_meta.hpp heraw_exif_io.hpp heraw_fs_utf8.hpp $(if $(filter Linux,$(UNAME_S)),,heraw_autoframe_mac.o)
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra -Werror -shared -fPIC tests/mock_autoframe_plugin.c -o build/libtest_autoframe_plugin.$(if $(filter Linux,$(UNAME_S)),so,dylib)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unused-function $(PMAP_FLAGS) -I. -I$(LIBRAW_DIR) $(CODEC_HOST_INC) tests/test_autoframe.cpp $(if $(filter Linux,$(UNAME_S)),,heraw_autoframe_mac.o) $(CODEC_DIR)/$(if $(filter Linux,$(UNAME_S)),linux64,mac)/lib/libjpeg.a -lz $(if $(filter Linux,$(UNAME_S)),-ldl -lm -lpthread,-lm -lpthread -framework Foundation -framework Vision -framework CoreGraphics -framework CoreVideo) -o build/test_autoframe
	NIJIN_TEST_PLUGIN_PATH=build/libtest_autoframe_plugin.$(if $(filter Linux,$(UNAME_S)),so,dylib) ./build/test_autoframe

test-tele-roi: tests/test_tele_roi.cpp heraw_tele_roi.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror $(PMAP_FLAGS) -I. $< -lm -lpthread -o build/test_tele_roi
	./build/test_tele_roi

test-scale-4to3: tests/test_scale_4to3.cpp heraw_scale_4to3.hpp
	@mkdir -p build
	$(CXX) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma,-std=c++20 -mcpu=apple-m1) -O3 -Wall -Wextra -Werror $(PMAP_FLAGS) $< -lm -lpthread -o build/test_scale_4to3
	./build/test_scale_4to3

test-af2d: tests/test_af2d.cpp heraw_focus_meta.hpp heraw_exif_io.hpp heraw_fs_utf8.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unused-function $(PMAP_FLAGS) -I. -I$(LIBRAW_DIR) $< -lz -lm -lpthread -o build/test_af2d
	./build/test_af2d

test-gc2s-fold-colour: tests/test_gc2s_fold_colour.cpp heraw_types.hpp heraw_gpu_backend.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror $< -o build/test_gc2s_fold_colour
	./build/test_gc2s_fold_colour

test-xtrans-pipeline: tests/test_xtrans_pipeline.cpp hq_metal/hq_metal_stubs.cpp heraw_cfa_contract.hpp heraw_types.hpp heraw_xtrans_preproc.hpp heraw_xtrans_refine.hpp heraw_stage4c_subspace.hpp heraw_photo_flux_sharp.hpp heraw_suite_exr_stream.hpp nj_native_colour.hpp nj_noise_band.hpp nj_rigid.hpp
	@mkdir -p build
	$(CXX) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20,-std=c++20) -O2 -g \
		-fsanitize=address,undefined -fsanitize-address-use-after-scope -fno-sanitize-recover=all -fno-omit-frame-pointer \
		-Wall -Wextra -Werror tests/test_xtrans_pipeline.cpp hq_metal/hq_metal_stubs.cpp -lz -lm -lpthread -o build/test_xtrans_pipeline_asan
	./build/test_xtrans_pipeline_asan

preview2-module-cli: build/preview2_module_cli

build/preview2_module_cli: tests/preview2_module_cli.cpp heraw_preview2_modules.hpp heraw_stage4c_subspace.hpp heraw_burst_planner.hpp heraw_nlens.hpp heraw_fs_utf8.hpp heraw_exif_io.hpp heraw_focus_meta.hpp heraw_wvdc_router.hpp
	@mkdir -p build
	$(CXX) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20 -mavx2 -mfma -ffp-contract=fast,-std=c++20 -mcpu=apple-m1) -O3 $(PMAP_FLAGS) -Wall -Wextra -Werror $(if $(filter Linux,$(UNAME_S)),-Wno-unused-function,-Wno-unused-function -Wno-unneeded-internal-declaration) \
		tests/preview2_module_cli.cpp -lz -lm -lpthread -o build/preview2_module_cli

test-vulkan-lifetime: tests/test_vulkan_lifetime.cpp heraw_gpu_vulkan.hpp heraw_gpu_backend.hpp heraw_gpu_spirv.hpp
	@mkdir -p build
	$(CXX) $(if $(filter Linux,$(UNAME_S)),-std=gnu++20,-std=c++20) -O2 -g \
		-fsanitize=address,undefined -fsanitize-address-use-after-scope -fno-sanitize-recover=all -fno-omit-frame-pointer \
		-Wall -Wextra -Werror tests/test_vulkan_lifetime.cpp -o build/test_vulkan_lifetime_asan
	./build/test_vulkan_lifetime_asan

asan: nijinLBS_asan

ifeq ($(UNAME_S),Linux)
nijinLBS_asan: heraw_sr2x.cpp $(HDRS) $(HQ_METAL_ASAN_OBJS) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_ASAN_LIB) build/wvdc_asan/libnijinWVDC.a $(CODEC_HOST_LIBS)
	$(CXX) -std=gnu++20 -O2 -g -mavx2 -mfma -ffp-contract=fast $(HQ_DEFINES) -DLIBRAW_NODLL $(WVDC_FLAGS) $(CODEC_HOST_INC) -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror \
		heraw_sr2x.cpp $(HQ_METAL_ASAN_OBJS) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_ASAN_LIB) build/wvdc_asan/libnijinWVDC.a $(CODEC_HOST_LIBS) $(LDFLAGS) -o nijinLBS_asan
else
nijinLBS_asan: heraw_sr2x.cpp heraw_gpu_metal.mm heraw_autoframe_mac.mm $(HDRS) $(HQ_METAL_ASAN_OBJS) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_ASAN_LIB) build/wvdc_asan/libnijinWVDC.a $(CODEC_HOST_LIBS)
	$(CXX) -std=c++20 -fobjc-arc -O2 -g $(HQ_DEFINES) -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror \
		-c heraw_gpu_metal.mm -o heraw_gpu_metal_asan.o
	$(CXX) -std=c++20 -fobjc-arc -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror \
		-c heraw_autoframe_mac.mm -o heraw_autoframe_mac_asan.o
	$(CXX) -std=c++20 -O2 -g $(HQ_DEFINES) $(WVDC_FLAGS) $(CODEC_HOST_INC) -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror \
		heraw_sr2x.cpp heraw_gpu_metal_asan.o heraw_autoframe_mac_asan.o $(HQ_METAL_ASAN_OBJS) $(LIBRAW_LIB) $(SVT_HOST_LIB) $(BAYER1X_ASAN_LIB) build/wvdc_asan/libnijinWVDC.a $(CODEC_HOST_LIBS) $(LDFLAGS) -o nijinLBS_asan
endif

dmg: nijinLBS nijinLBS_gui
	python3 scripts/build_macos_dmg.py $(VERSION) release_dist/nijinLBS-v$(VERSION)-macOS-arm64.dmg

windows-zip: nijinLBS.exe nijinLBS_gui.exe
	python3 scripts/build_windows_zip.py $(VERSION) release_dist/nijinLBS-v$(VERSION)-Windows-x64.zip

linux-tar: nijinLBS_linux
	python3 scripts/build_linux_tar.py $(VERSION) release_dist/nijinLBS-v$(VERSION)-Linux-x64.tar.gz

clean:
	rm -rf build nijinLBS nijinLBS_observer nijinLBS_gui nijinLBS.exe nijinLBS_gui.exe nijinLBS_linux nijinLBS_asan \
		heraw_gpu_metal.o heraw_gpu_metal_asan.o heraw_autoframe_mac.o heraw_autoframe_mac_asan.o heraw_sr2x_gui_res.o \
		NijiN.LiteBurstSuite.app NijiN.LiteBurstScaler.app *.dSYM shaders/*.spv
