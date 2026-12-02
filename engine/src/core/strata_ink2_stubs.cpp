#include "strata/kernels/pdl.hpp"
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
bool& pdl_scope() { static bool s = false; return s; }
bool pdl_supported() { return false; }
bool pdl_launch_ok(const void*, cudaStream_t) { return false; }
size_t iq_row_bytes(int, long) { return 0; }
void iq_mmvq(int, const void*, const void*, float*, int, int, int, void*) {}
bool dense_i8_tc_type_ok(int) noexcept { return false; }
bool dense_i8_tc_decode_enabled() { return false; }
bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
}
