#include <cstddef>
#include <cstdint>

extern "C" {
bool niji_mf_mixed_search(const float*, const float*, int, int, const int[2], const float* const[9], const int[9], const float*, int, float*, float*, float*, uint8_t*, const void*, size_t, const void*, size_t) { return false; }
bool niji_mf_phase_search(const float*, const float*, int, int, const int[2], const float* const[9], const int[9], const float*, int, float*, float*, float*, uint8_t*) { return false; }
bool photon_qrows_search(const void*, const size_t*, const void*, const size_t*, int, int, const float* const[9], const int[9], const float*, int, float*, float*, float*, uint8_t*) { return false; }
bool niji_mf_search_loop(const float*, const float*, int, int, const float* const[9], const int[9], const float*, int, float*, float*, float*, uint8_t*) { return false; }
bool niji_mf_poly(const float*, float*, int, int, int, int, const float*, const float*, const float*) { return false; }
bool niji_mf_q4(const float*, int, int, const float* const[3], const int[3], float*, float*) { return false; }
bool niji_mf_gauss(const float*, float*, int, int, int, int, const float*) { return false; }
bool pk_cross_chart(const float*, const float*, float*, int, int, int, const float*) { return false; }
bool photon_lattice_band(const void*, const size_t*, int, int, const float*, const float*, const float*, float, int, float*) { return false; }
bool hq40_rhs_gpu(const float*, float*, int, int, int, int, const float*, const float*) { return false; }
void* rs_m5_open(int, int, int, int, const float* const[3], const float* const[3], const float*, const float*, const float*, const float*, const float**) { return nullptr; }
bool rs_m5_dirs(void*, const float*, const float*, const float*, const float**) { return false; }
void rs_m5_close(void*) {}
bool rs_m5_step2_fused(int, int, int, const float* const[3], const float* const[3], const float*, const float*, const float*, const float*, float, float, int, const float*, int, const float*, const float*, float*) { return false; }
bool nat_m5_blurs(const float* const*, float* const*, int, int, int, int, const float*) { return false; }
bool resident_band_gauss(const float*, float*, int, int, const float*, int) { return false; }
}
