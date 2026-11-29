#ifndef _TORCHBP_UTIL_CUH
#define _TORCHBP_UTIL_CUH
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define LIBCUDACXX_ENABLE_HOST_NVFP16
// cuda::std::complex multiplication checks for nans which causes
// it to be extremely slow. This can be disabled by definition below on
// new version of the library, but it's not available on the old version
// that is shipped with cuda.
#ifndef LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_OPERATIONS
#define LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_OPERATIONS
#endif
#include <cuda/std/version>
#include <cuda/std/type_traits>
#if _LIBCUDACXX_CUDA_API_VERSION >= 2002000
#  include <cuda/std/complex>
#else
#  include "std_complex.h"
#endif

#include "../util_shared.h"

#define WARP_SIZE 32
#define FULL_MASK 0xffffffff

namespace torchbp {

using complex64_t = cuda::std::complex<float>;
using complex32_t = cuda::std::complex<__half>;

// Constant memory for polynomial coefficients
constexpr int POLY_COEF_MAX = 15;
__constant__ float d_poly_coefs[POLY_COEF_MAX];

// Fast asin/atan2 for antenna-pattern angle lookups. The results only index
// the gain table (whose cells are >> 1e-5 rad), so a short polynomial is
// enough: max error ~2e-8 rad (asin, Abramowitz & Stegun 4.4.46) and
// ~2e-6 rad (atan2, degree-11 odd minimax + __fdividef), against ~40-60
// instruction software library implementations.
__device__ static inline float fast_asinf(float x) {
    const float ax = fabsf(x);
    float p =        fmaf(ax, -0.0012624911f, 0.0066700901f);
    p = fmaf(ax, p, -0.0170881256f);
    p = fmaf(ax, p,  0.0308918810f);
    p = fmaf(ax, p, -0.0501743046f);
    p = fmaf(ax, p,  0.0889789874f);
    p = fmaf(ax, p, -0.2145988016f);
    p = fmaf(ax, p,  1.5707963050f);
    const float r = 1.5707963268f - sqrtf(1.0f - ax) * p;
    return copysignf(r, x);
}

__device__ static inline float fast_atan2f(float y, float x) {
    const float ax = fabsf(x);
    const float ay = fabsf(y);
    const float mx = fmaxf(ax, ay);
    const float mn = fminf(ax, ay);
    // z in [0, 1]; atan2(0, 0) = 0 by convention.
    float z = mx == 0.0f ? 0.0f : __fdividef(mn, mx);
    const float z2 = z * z;
    float p =        fmaf(z2, -0.011721630f, 0.052653560f);
    p = fmaf(z2, p, -0.116432027f);
    p = fmaf(z2, p,  0.193542504f);
    p = fmaf(z2, p, -0.332623153f);
    p = fmaf(z2, p,  0.999977233f);
    float a = z * p;
    if (ay > ax) a = 1.5707963268f - a;
    if (x < 0.0f) a = kPI - a;
    return copysignf(a, y);
}

// interp2d, interp2d_grad{x,y}, tx_power_* helpers, lanczos_kernel,
// knab_kernel and knab_kernel_norm are shared with the CPU backend in
// ../util_shared.h.

// (sin(pi*r), cos(pi*r)) for |r| <= 0.5 without range reduction: the
// polynomials of the host sincospi (../util_shared.h). ~1e-8 relative error
// of the sine (so it stays accurate towards r = 0), ~3e-8 absolute of the
// cosine. A fraction of the cost of the sinpif/sincospif library calls,
// which dominate a windowed-sinc tap loop when called per tap or per call.
__device__ static inline void sincospi_reduced(float r, float *sn, float *cs) {
    const float u = r * r;
    float s = 0.0778885794857989f;
    s = fmaf(s, u, -0.5983952894635156f);
    s = fmaf(s, u, 2.550091904145188f);
    s = fmaf(s, u, -5.167710704395367f);
    s = fmaf(s, u, 3.1415926441706428f);
    float c = 0.22049100664642599f;
    c = fmaf(c, u, -1.3322375115287677f);
    c = fmaf(c, u, 4.058461261992171f);
    c = fmaf(c, u, -4.934794985432785f);
    c = fmaf(c, u, 0.9999999672684953f);
    *sn = s * r;
    *cs = c;
}

// 1D Lanczos interpolation. Same kernel as lanczos_kernel, with the two
// sines factored out of the tap loop:
//   sin(pi*(pos - i))   = (-1)^(i - i0) * sin(pi*(pos - i0))
//   sin(pi*(pos - i)/a) by rotating (sin, cos) of the first tap by -pi/a
// instead of two library sine calls per tap, and one division per tap
// instead of two. The rotation has ~1e-7 absolute error, which is not
// enough for the tap nearest to pos: its sine goes to zero with pos - i
// while the weight stays ~1, so that one is evaluated directly.
template<class T, class T2>
__device__ T lanczos_interp_1d(const T2 *img, int n, float pos, int order) {
    float a = 0.5f * order;
    int start = max(0, (int)ceilf(pos - a));
    int end = min(n-1, (int)floorf(pos + a));
    const float inv_a = 1.0f / a;
    // i0 is the nearest tap: pos - i0 is exact and within [-0.5, 0.5].
    const float i0 = rintf(pos);
    const int i_near = (int)i0;
    float su, cu, s_near, c_near;
    sincospi_reduced(pos - i0, &su, &cu);
    sincospi_reduced((pos - i0) * inv_a, &s_near, &c_near);
    // a/pi^2 * sin(pi*(pos - i)) for the first tap.
    float sp = su * (a * 0.10132118364233778f);
    if ((start - i_near) & 1) sp = -sp;
    // Rotation step. Loop invariant in the callers' loops; the library
    // call keeps the accumulated error of high orders down.
    float sa, ca, ds, dc;
    sincospif(inv_a, &ds, &dc);
    // First tap of the unclamped kernel: (pos - start0)/a is within [0, 1],
    // shifted by half to the polynomial's range. Taps cut off by the lower
    // edge (pos < a) are stepped over.
    const int start0 = (int)ceilf(pos - a);
    sincospi_reduced((pos - start0) * inv_a - 0.5f, &ca, &sa);
    ca = -ca;
    for (int i = start0; i < start; i++) {
        const float t = fmaf(sa, dc, -ca * ds);
        ca = fmaf(ca, dc, sa * ds);
        sa = t;
    }
    T sum{};
    for (int i = start; i <= end; i++) {
        const float dx = pos - i;
        float w = __fdividef(sp * ((i == i_near) ? s_near : sa), dx * dx);
        w = (dx == 0.0f) ? 1.0f : w;
        const float t = fmaf(sa, dc, -ca * ds);
        ca = fmaf(ca, dc, sa * ds);
        sa = t;
        sp = -sp;
        T val;
        if constexpr (::cuda::std::is_same_v<T2, complex32_t> || ::cuda::std::is_same_v<T2, half2>) {
            half2 val_h = ((half2*)img)[i];
            val = {__half2float(val_h.x), __half2float(val_h.y)};
        } else {
            val = img[i];
        }
        sum += w * val;
    }
    return sum;
}

template<class T, class T2>
__device__ T lanczos_interp_2d(const T2 *img, int nx, int ny, float x, float y, int order) {
    float a = 0.5f * order;
    int start_x = max(0, (int)ceilf(x - a));
    int end_x = min(nx-1, (int)floorf(x + a));
    T sum{};
    for (int i = start_x; i <= end_x; i++) {
        float dx = x - i;
        float wx = lanczos_kernel(dx, a);
        T row_val = lanczos_interp_1d<T, T2>(img + i * ny, ny, y, order);
        sum += wx * row_val;
    }
    return sum;
}

// 1D Knab interpolation. Same kernel as knab_kernel, with
// sin(pi*(pos - i)) = (-1)^(i - i0) * sin(pi*(pos - i0)) evaluated once for
// all taps and the two divisions of a tap merged:
//   w = sin(pi*x)/(pi*x) * (norm/n + n)/(norm + 1)
//     = sin(pi*x)/pi/(norm + 1) * (norm + n^2) / (n*x)
template<class T, class T2>
__device__ T knab_interp_1d(const T2 *img, int n, float pos, int order, float v, float norm) {
    float a = 0.5f * order;
    int start = max(0, (int)ceilf(pos - a));
    int end = min(n-1, (int)floorf(pos + a));
    const float inv_a = 1.0f / a;
    const float c = kPI * a * v;
    // sin(pi*(pos - i))/pi/(norm + 1) for the first tap. i0 is the nearest
    // tap: pos - i0 is exact and within [-0.5, 0.5].
    const float i0 = rintf(pos);
    float su, cu;
    sincospi_reduced(pos - i0, &su, &cu);
    float sp = su * (0.31830988618379067f / (norm + 1.0f));
    if ((start - (int)i0) & 1) sp = -sp;
    T sum{};
    for (int i = start; i <= end; i++) {
        const float dx = pos - i;
        const float xa = dx * inv_a;
        const float nn = expf(c * (sqrtf(fmaf(-xa, xa, 1.0f)) - 1.0f));
        float w = __fdividef(sp * fmaf(nn, nn, norm), nn * dx);
        // Same special cases as knab_kernel (the square root is NaN past
        // the kernel support).
        w = (fabsf(dx) >= a) ? 0.0f : w;
        w = (dx == 0.0f) ? 1.0f : w;
        sp = -sp;
        T val;
        if constexpr (::cuda::std::is_same_v<T2, complex32_t> || ::cuda::std::is_same_v<T2, half2>) {
            half2 val_h = ((half2*)img)[i];
            val = {__half2float(val_h.x), __half2float(val_h.y)};
        } else {
            val = img[i];
        }
        sum += w * val;
    }
    return sum;
}

template<class T, class T2>
__device__ T knab_interp_2d(const T2 *img, int nx, int ny, float x, float y, int order, float v, float norm) {
    float a = 0.5f * order;
    int start_x = max(0, (int)ceilf(x - a));
    int end_x = min(nx-1, (int)floorf(x + a));
    T sum{};
    for (int i = start_x; i <= end_x; i++) {
        float dx = x - i;
        float wx = knab_kernel(dx, a, v, norm);
        T row_val = knab_interp_1d<T, T2>(img + i * ny, ny, y, order, v, norm);
        sum += wx * row_val;
    }
    return sum;
}

// 2D Knab interpolation with the x-axis (range) taps demodulated by the
// known local frequency ``fmod_x`` (radians per x-sample): interpolates
// s(n)*exp(-j*fmod_x*(n - x)), which reconstructs s(x) exactly when the
// signal's local spectrum is centered at fmod_x instead of DC. Used by the
// ffbp merges where the subaperture image's range spectrum is shifted by
// the aperture-averaged cos(aspect) projection at close range.
template<class T, class T2>
__device__ T knab_interp_2d_fmod(const T2 *img, int nx, int ny, float x, float y,
                                 int order, float v, float norm, float fmod_x) {
    if (fmod_x == 0.0f) {
        return knab_interp_2d<T, T2>(img, nx, ny, x, y, order, v, norm);
    }
    float a = 0.5f * order;
    int start_x = max(0, (int)ceilf(x - a));
    int end_x = min(nx-1, (int)floorf(x + a));
    float rs, rc;
    __sincosf(-fmod_x * (start_x - x), &rs, &rc);
    float ds, dc;
    __sincosf(-fmod_x, &ds, &dc);
    T rot = {rc, rs};
    const T step = {dc, ds};
    T sum{};
    for (int i = start_x; i <= end_x; i++) {
        float dx = x - i;
        float wx = knab_kernel(dx, a, v, norm);
        T row_val = knab_interp_1d<T, T2>(img + i * ny, ny, y, order, v, norm);
        sum += (wx * rot) * row_val;
        rot = rot * step;
    }
    return sum;
}

// 1D windowed-sinc resampler tap. Reads the input signal at continuous
// position ``src`` (in input samples) with a Lanczos kernel. ``cutoff`` <= 1
// lowpasses to ``cutoff`` * input-Nyquist for anti-aliased decimation; it is 1
// for up/equal-rate sampling, giving the plain Lanczos kernel.
template<class T>
__device__ T lanczos_resample_1d(const T *img, int n, float src, int order, float cutoff) {
    float a = 0.5f * order;
    float half = a / cutoff;
    int start = max(0, (int)ceilf(src - half));
    int end = min(n-1, (int)floorf(src + half));
    T sum{};
    for (int i = start; i <= end; i++) {
        float w = cutoff * lanczos_kernel(cutoff * (src - i), a);
        sum += w * img[i];
    }
    return sum;
}

// 1D windowed-sinc resampler tap using the Knab kernel. See
// lanczos_resample_1d for the ``cutoff`` semantics.
template<class T>
__device__ T knab_resample_1d(const T *img, int n, float src, int order, float v, float norm, float cutoff) {
    float a = 0.5f * order;
    float half = a / cutoff;
    int start = max(0, (int)ceilf(src - half));
    int end = min(n-1, (int)floorf(src + half));
    T sum{};
    for (int i = start; i <= end; i++) {
        float w = cutoff * knab_kernel(cutoff * (src - i), a, v, norm);
        sum += w * img[i];
    }
    return sum;
}

// Template-specialized polynomial evaluation for full compile-time unrolling
// Evaluates 1 + c1*x + c2*x^2 + ... + cn*x^n using Horner's method
// N_COEFS is the number of coefficients (c1..cn, excluding implicit c0=1)
template<int N_COEFS>
inline __device__ float polyval_c0_one(float x) {
    static_assert(N_COEFS >= 1 && N_COEFS <= POLY_COEF_MAX, "N_COEFS must be 1-POLY_COEF_MAX");
    float inner = d_poly_coefs[N_COEFS - 1];
    #pragma unroll
    for (int i = N_COEFS - 2; i >= 0; i--) {
        inner = __fmaf_rn(inner, x, d_poly_coefs[i]);
    }
    return __fmaf_rn(x, inner, 1.0f);
}

// Full Knab kernel using polynomial approximation of entire kernel (sinc * window)
// Eliminates sinpif and division - uses ONLY polynomial evaluation with FMA.
// Polynomial is in x²: 1 + c1*x² + c2*x⁴ + ... where x is distance from interpolation point.
// Uses parallel Horner for improved ILP.
// N_COEFS is the number of coefficients (c1..cn, excluding implicit c0=1), must be even
// a2 is the squared half-width (a² where a = order/2)
template<int N_COEFS>
inline __device__ float poly_interp_kernel(float x, float inv_a2) {
    float x2 = x * x;
    // Polynomial was fitted for (x/a)²
    float t = x2 * inv_a2;
    return polyval_c0_one<N_COEFS>(t);
}

template<class T, class T2, int N_COEFS, int MAX_ORDER=8>
__device__ T interp_2d_poly(const T2 *img, int nx, int ny, float x, float y, int order) {
    float a = 0.5f * order;
    float inv_a2 = 1 / (a * a);

    int start_x = max(0, (int)ceilf(x - a));
    int end_x = min(nx-1, (int)floorf(x + a));
    int start_y = max(0, (int)ceilf(y - a));
    int end_y = min(ny-1, (int)floorf(y + a));

    int nx_count = end_x - start_x + 1;
    int ny_count = end_y - start_y + 1;

    // Precompute Y weights - polynomial evaluation is pure math, no bounds check needed
    // since start/end already ensure we're within kernel support
    // No point in precomputing wx since they are only used once.
    float wy[MAX_ORDER];

    #pragma unroll
    for (int j = 0; j < MAX_ORDER; j++) {
        if (j < ny_count) {
            float dy = y - (float)(start_y + j);
            wy[j] = poly_interp_kernel<N_COEFS>(dy, inv_a2);
        }
    }

    T sum{};
    #pragma unroll
    for (int i = 0; i < MAX_ORDER; i++) {
        if (i >= nx_count) break;

        float dx = x - (float)(start_x + i);
        float wx = poly_interp_kernel<N_COEFS>(dx, inv_a2);

        const T2 *row = img + (start_x + i) * ny;

        #pragma unroll
        for (int j = 0; j < MAX_ORDER; j++) {
            if (j >= ny_count) break;
            T val;
            if constexpr (::cuda::std::is_same_v<T2, complex32_t> || ::cuda::std::is_same_v<T2, half2>) {
                half2 val_h = ((half2*)row)[start_y + j];
                val = {__half2float(val_h.x), __half2float(val_h.y)};
            } else {
                val = row[start_y + j];
            }
            sum += (wx * wy[j]) * val;
        }
    }
    return sum;
}

// interp_2d_poly with the x-axis (range) taps demodulated by ``fmod_x``
// (radians per x-sample); see knab_interp_2d_fmod.
template<class T, class T2, int N_COEFS, int MAX_ORDER=8>
__device__ T interp_2d_poly_fmod(const T2 *img, int nx, int ny, float x, float y,
                                 int order, float fmod_x) {
    if (fmod_x == 0.0f) {
        return interp_2d_poly<T, T2, N_COEFS, MAX_ORDER>(img, nx, ny, x, y, order);
    }
    float a = 0.5f * order;
    float inv_a2 = 1 / (a * a);

    int start_x = max(0, (int)ceilf(x - a));
    int end_x = min(nx-1, (int)floorf(x + a));
    int start_y = max(0, (int)ceilf(y - a));
    int end_y = min(ny-1, (int)floorf(y + a));

    int nx_count = end_x - start_x + 1;
    int ny_count = end_y - start_y + 1;

    float wy[MAX_ORDER];

    #pragma unroll
    for (int j = 0; j < MAX_ORDER; j++) {
        if (j < ny_count) {
            float dy = y - (float)(start_y + j);
            wy[j] = poly_interp_kernel<N_COEFS>(dy, inv_a2);
        }
    }

    float rs, rc;
    __sincosf(-fmod_x * (start_x - x), &rs, &rc);
    float ds, dc;
    __sincosf(-fmod_x, &ds, &dc);
    T rot = {rc, rs};
    const T step = {dc, ds};

    T sum{};
    #pragma unroll
    for (int i = 0; i < MAX_ORDER; i++) {
        if (i >= nx_count) break;

        float dx = x - (float)(start_x + i);
        float wx = poly_interp_kernel<N_COEFS>(dx, inv_a2);

        const T2 *row = img + (start_x + i) * ny;

        T row_sum{};
        #pragma unroll
        for (int j = 0; j < MAX_ORDER; j++) {
            if (j >= ny_count) break;
            T val;
            if constexpr (::cuda::std::is_same_v<T2, complex32_t> || ::cuda::std::is_same_v<T2, half2>) {
                half2 val_h = ((half2*)row)[start_y + j];
                val = {__half2float(val_h.x), __half2float(val_h.y)};
            } else {
                val = row[start_y + j];
            }
            row_sum += wy[j] * val;
        }
        sum += (wx * rot) * row_sum;
        rot = rot * step;
    }
    return sum;
}

}
#endif
