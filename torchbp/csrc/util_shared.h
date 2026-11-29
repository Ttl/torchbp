#ifndef _TORCHBP_UTIL_SHARED_H
#define _TORCHBP_UTIL_SHARED_H
// Helpers shared verbatim between the CPU (cpu/util.h) and CUDA (cuda/util.h)
// backends: constants, bilinear interpolation, the lanczos/knab kernel
// functions and the tx_power helpers whose CPU and GPU results must stay
// numerically identical. Everything here compiles both as plain host C++ and
// as CUDA device code. TBP_HOST_DEVICE marks the shared functions and the
// tbp_ldg/tbp_sinpif shims paper over the few intrinsic differences.
#include <cmath>
#include <type_traits>

#if defined(__CUDACC__)
#define TBP_HOST_DEVICE __host__ __device__
#else
#define TBP_HOST_DEVICE
#endif

#define kPI 3.1415926535897932384626433f
#define kC0 299792458.0f

namespace torchbp {

// Read-only cached load on CUDA device code, plain load on host.
template<class T>
TBP_HOST_DEVICE static inline T tbp_ldg(const T* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

// Host (sin(pi*x), cos(pi*x)). Device code uses the sincospif intrinsic
// instead.
template <typename T>
static void sincospi(T x, T *sinx, T *cosx) {
    if constexpr (std::is_same_v<T, float>) {
        // Fast float (sin(pi*x), cos(pi*x)). Working in "pi units" makes range
        // reduction exact and cheap: the period in x is 2, so a single rintf
        // + subtract maps x to r in [-0.5, 0.5].
        // CPU analogue of CUDA's __sincosf.
        const float k = rintf(x); // nearest integer, ties to even
        const float r = x - k;    // r in [-0.5, 0.5]
        const float u = r * r;
        // sinpi(r) = r * Ps(r^2)
        float s = 0.0778885794857989f;
        s = s * u - 0.5983952894635156f;
        s = s * u + 2.550091904145188f;
        s = s * u - 5.167710704395367f;
        s = s * u + 3.1415926441706428f;
        s *= r;
        // cospi(r) = Pc(r^2)
        float c = 0.22049100664642599f;
        c = c * u - 1.3322375115287677f;
        c = c * u + 4.058461261992171f;
        c = c * u - 4.934794985432785f;
        c = c * u + 0.9999999672684953f;
        // Odd integer part of x flips the sign of both sinpi and cospi.
        // Branchless so the function stays vectorizable when inlined into
        // SIMD loops (and the branch is data-dependent, i.e. unpredictable).
        const float sgn = 1.0f - 2.0f * (float)(((int)k) & 1);
        *sinx = s * sgn;
        *cosx = c * sgn;
    } else {
        *sinx = sin(static_cast<T>(kPI) * x);
        *cosx = cos(static_cast<T>(kPI) * x);
    }
}

// sin(pi*x): sinpif intrinsic on CUDA, the sincospi polynomial on host.
TBP_HOST_DEVICE static inline float tbp_sinpif(float x) {
#if defined(__CUDA_ARCH__)
    return sinpif(x);
#else
    float s, c;
    sincospi<float>(x, &s, &c);
    return s;
#endif
}

template<class T>
TBP_HOST_DEVICE static T interp2d(const T *img, int nx, int ny,
        int x_int, float x_frac, int y_int, float y_frac) {
    return img[x_int*ny + y_int]*(1.0f-x_frac)*(1.0f-y_frac) +
           img[x_int*ny + y_int+1]*(1.0f-x_frac)*y_frac +
           img[(x_int+1)*ny + y_int]*x_frac*(1.0f-y_frac) +
           img[(x_int+1)*ny + y_int+1]*x_frac*y_frac;
}

template<class T>
TBP_HOST_DEVICE static T interp2d_gradx(const T *img, int nx, int ny,
        int x_int, float x_frac, int y_int, float y_frac) {
    return -img[x_int*ny + y_int]*(1.0f-y_frac) +
           -img[x_int*ny + y_int+1]*y_frac +
           img[(x_int+1)*ny + y_int]*(1.0f-y_frac) +
           img[(x_int+1)*ny + y_int+1]*y_frac;
}

template<class T>
TBP_HOST_DEVICE static T interp2d_grady(const T *img, int nx, int ny,
        int x_int, float x_frac, int y_int, float y_frac) {
    return -img[x_int*ny + y_int]*(1.0f-x_frac) +
           img[x_int*ny + y_int+1]*(1.0f-x_frac) +
           -img[(x_int+1)*ny + y_int]*x_frac +
           img[(x_int+1)*ny + y_int+1]*x_frac;
}

// Carrier range difference rpz - dz of the polar resampling and FFBP merge
// kernels, where
//   rpz = sqrt(z0^2 + rp^2), rp^2 = d^2 + o0^2 + o1^2 + 2*d*proj
//   dz  = sqrt(zd^2 + d^2)
// are the 3D distances to the output pixel from the source and from the
// output frame origin (proj = o0*cos(theta) + o1*sin(theta), z0 and zd are
// the two origin heights above the pixel). Better precision that direct
// subtraction. The difference of squares is evaluated from the small
// origin-offset terms only, so the error scales with the origin offset instead
// of with the range:
//   rpz - dz = (rpz^2 - dz^2) / (rpz + dz)
template<class T>
TBP_HOST_DEVICE static inline T carrier_range_diff(T d, T proj, T o0, T o1,
        T z0, T zd, T rpz, T dz) {
    const T e = o0*o0 + o1*o1 + 2*d*proj + (z0 - zd)*(z0 + zd);
    const T den = rpz + dz;
    return den > 0 ? e / den : T(0);
}

// Coefficients of a per-pixel carrier exp(j*pi*(c*R + f*n + off)), R the
// distance from the image origin to the pixel in meters and n the range bin
// index. c (half-cycles per meter) and f (half-cycles per bin) are
// double-float (hi + lo) pairs: c*R reaches ~1e5 half-cycles at km ranges,
// where an fp32 coefficient alone is tens of mrad off.
struct CarrierCoef {
    float c_hi, c_lo;
    float f_hi, f_lo;
    float off;
};

static inline CarrierCoef make_carrier_coef(double c, double f, double off) {
    CarrierCoef k;
    k.c_hi = (float)c;
    k.c_lo = (float)(c - (double)k.c_hi);
    k.f_hi = (float)f;
    k.f_lo = (float)(f - (double)k.f_hi);
    // Constant term reduced modulo 2 in double: with a data window offset
    // (large d0) it reaches ~1e5 half-cycles, which fp32 rounds by mrads.
    k.off = (float)(off - 2.0 * std::rint(0.5 * off));
    return k;
}

// (sin, cos) of the carrier pi*(c*sqrt(r^2 + zz^2 + e) + f*n + off) to
// ~1e-5 rad at any range. Evaluated once per pixel, so unlike the per-pulse
// rounding of a backprojection sum its error does not average out: in plain
// fp32 the rounding of r^2, of the square root and of the ~1e5 half-cycle
// product each cost several mrad at km ranges and C band. e is an optional
// small correction to the squared distance (origin offset terms).
// Host code uses double. Device code uses double-float arithmetic on fp32
// (consumer GPUs run fp64 at a small fraction of the fp32 rate, and this
// runs for every pixel of every FFBP subaperture image); the explicitly
// rounded intrinsics keep --use_fast_math from contracting the error-free
// transforms.
#if defined(__CUDA_ARCH__)
// h + he = sqrt(r^2 + zz^2 + e) in double-float.
TBP_HOST_DEVICE static inline void carrier_dist_df(float r, float zz, float e,
        float *h_out, float *he_out) {
    // s2 + lo = r^2 + zz^2 + e
    const float p = __fmul_rn(r, r);
    const float pe = __fmaf_rn(r, r, -p);
    const float q = __fmul_rn(zz, zz);
    const float qe = __fmaf_rn(zz, zz, -q);
    const float s = __fadd_rn(p, q);
    float bb = __fadd_rn(s, -p);
    const float se = __fadd_rn(__fadd_rn(p, -__fadd_rn(s, -bb)), __fadd_rn(q, -bb));
    const float s2 = __fadd_rn(s, e);
    bb = __fadd_rn(s2, -s);
    const float se2 = __fadd_rn(__fadd_rn(s, -__fadd_rn(s2, -bb)), __fadd_rn(e, -bb));
    const float lo = __fadd_rn(__fadd_rn(se, se2), __fadd_rn(pe, qe));
    // One Newton correction with the exact residual, so the accuracy of the
    // sqrt intrinsic itself does not matter.
    float h = 0.0f, he = 0.0f;
    if (s2 > 0.0f) {
        h = sqrtf(s2);
        he = __fdiv_rn(__fadd_rn(__fmaf_rn(-h, h, s2), lo), __fadd_rn(h, h));
    }
    *h_out = h;
    *he_out = he;
}
#endif

TBP_HOST_DEVICE static inline void carrier_sincospi(const CarrierCoef &k,
        float r, float zz, float e, int n, float *sn, float *cs) {
#if defined(__CUDA_ARCH__)
    float h, he;
    carrier_dist_df(r, zz, e, &h, &he);
    // c*R and f*n with their rounding errors, each reduced modulo 2 exactly
    // before the small terms are added.
    float t = __fmul_rn(k.c_hi, h);
    const float te = __fadd_rn(__fmaf_rn(k.c_hi, h, -t),
            __fmaf_rn(k.c_hi, he, __fmul_rn(k.c_lo, h)));
    const float fn = (float)n;
    float u = __fmul_rn(k.f_hi, fn);
    const float ue = __fmaf_rn(k.f_hi, fn, -u) + k.f_lo * fn;
    t = __fmaf_rn(-2.0f, rintf(0.5f * t), t);
    u = __fmaf_rn(-2.0f, rintf(0.5f * u), u);
    sincospif(__fadd_rn(__fadd_rn(t, u), __fadd_rn(__fadd_rn(te, ue), k.off)), sn, cs);
#else
    const double s = (double)r * r + (double)zz * zz + (double)e;
    const double R = std::sqrt(s > 0.0 ? s : 0.0);
    double a = ((double)k.c_hi + (double)k.c_lo) * R
        + ((double)k.f_hi + (double)k.f_lo) * n + (double)k.off;
    a -= 2.0 * std::rint(0.5 * a);
    sincospi<float>((float)a, sn, cs);
#endif
}

// Height difference zz = z0 - z for carrier_sincospi with the fp32 rounding
// of the subtraction added to *e as a correction of the squared distance
// (2*zz*err). At a platform height of several km the rounding is ~1e-4 m,
// mrads of carrier through zz / R.
TBP_HOST_DEVICE static inline float carrier_height(float z0, float z, float *e) {
#if defined(__CUDA_ARCH__)
    const float zz = __fadd_rn(z0, -z);
    const float bb = __fadd_rn(zz, -z0);
    const float err = __fadd_rn(__fadd_rn(z0, -__fadd_rn(zz, -bb)), __fadd_rn(-z, -bb));
    *e = __fmaf_rn(__fadd_rn(zz, zz), err, *e);
    return zz;
#else
    const float zz = z0 - z;
    const double err = ((double)z0 - (double)z) - (double)zz;
    *e = (float)((double)*e + 2.0 * (double)zz * err);
    return zz;
#endif
}

// Range sample index of a pixel's reference distance,
// (sqrt(r^2 + zz^2) + d0) / r_res, rounded once to fp32. The backprojection
// pulse loop adds (d - R0) / r_res to it. Forming the index from the fp32
// distance d instead rounds r^2 + zz^2 (shared by all pulses of the pixel,
// so it does not average) and d + d0: millimeters at 100 km, which shows as
// phase wherever the data has a phase slope along range. 1 / r_res and d0
// are double-float pairs like the carrier coefficients.
struct RangeIndexCoef {
    float inv_hi, inv_lo;
    float d0_hi, d0_lo;
};

static inline RangeIndexCoef make_range_index_coef(double r_res, double d0) {
    RangeIndexCoef k;
    const double inv = 1.0 / r_res;
    k.inv_hi = (float)inv;
    k.inv_lo = (float)(inv - (double)k.inv_hi);
    k.d0_hi = (float)d0;
    k.d0_lo = (float)(d0 - (double)k.d0_hi);
    return k;
}

TBP_HOST_DEVICE static inline float range_index_base(const RangeIndexCoef &k,
        float r, float zz) {
#if defined(__CUDA_ARCH__)
    float h, he;
    carrier_dist_df(r, zz, 0.0f, &h, &he);
    // a + ae = R0 + d0
    const float a = __fadd_rn(h, k.d0_hi);
    const float bb = __fadd_rn(a, -h);
    const float ae = __fadd_rn(
            __fadd_rn(__fadd_rn(h, -__fadd_rn(a, -bb)), __fadd_rn(k.d0_hi, -bb)),
            __fadd_rn(he, k.d0_lo));
    const float p = __fmul_rn(a, k.inv_hi);
    const float pe = __fadd_rn(__fmaf_rn(a, k.inv_hi, -p),
            __fmaf_rn(ae, k.inv_hi, __fmul_rn(a, k.inv_lo)));
    return __fadd_rn(p, pe);
#else
    const double R = std::sqrt((double)r * r + (double)zz * zz);
    return (float)((R + (double)k.d0_hi + (double)k.d0_lo)
            * ((double)k.inv_hi + (double)k.inv_lo));
#endif
}

// hi + lo = a - b with hi = fl(a - b) returned: the rounding of a coordinate
// difference at km magnitudes is ~1e-4 m, mrads of carrier at C band.
TBP_HOST_DEVICE static inline float diff_split(float a, float b, float *lo) {
#if defined(__CUDA_ARCH__)
    const float s = __fadd_rn(a, -b);
    const float bb = __fadd_rn(s, -a);
    *lo = __fadd_rn(__fadd_rn(a, -__fadd_rn(s, -bb)), __fadd_rn(-b, -bb));
    return s;
#else
    const float s = a - b;
    *lo = (float)(((double)a - (double)b) - (double)s);
    return s;
#endif
}

#if defined(__CUDA_ARCH__)
// h + he = sqrt(a^2 + b^2 + c^2 + e) in double-float.
TBP_HOST_DEVICE static inline void carrier_dist3_df(float a, float b, float c,
        float e, float *h_out, float *he_out) {
    const float p = __fmul_rn(a, a);
    const float pe = __fmaf_rn(a, a, -p);
    const float q = __fmul_rn(b, b);
    const float qe = __fmaf_rn(b, b, -q);
    const float u = __fmul_rn(c, c);
    const float ue = __fmaf_rn(c, c, -u);
    const float s = __fadd_rn(p, q);
    float bb = __fadd_rn(s, -p);
    const float se = __fadd_rn(__fadd_rn(p, -__fadd_rn(s, -bb)), __fadd_rn(q, -bb));
    const float t = __fadd_rn(s, u);
    bb = __fadd_rn(t, -s);
    const float te = __fadd_rn(__fadd_rn(s, -__fadd_rn(t, -bb)), __fadd_rn(u, -bb));
    const float w = __fadd_rn(t, e);
    bb = __fadd_rn(w, -t);
    const float we = __fadd_rn(__fadd_rn(t, -__fadd_rn(w, -bb)), __fadd_rn(e, -bb));
    const float lo = __fadd_rn(__fadd_rn(__fadd_rn(se, te), we),
            __fadd_rn(__fadd_rn(pe, qe), ue));
    float h = 0.0f, he = 0.0f;
    if (w > 0.0f) {
        h = sqrtf(w);
        he = __fdiv_rn(__fadd_rn(__fmaf_rn(-h, h, w), lo), __fadd_rn(h, h));
    }
    *h_out = h;
    *he_out = he;
}
#endif

// Carrier pi*(c*sqrt(a^2 + b^2 + c3^2 + e) + f*n + off) reduced to [-1, 1]
// half-cycles: the three-component form of carrier_sincospi for a distance
// between two arbitrary points. (a, b, c3) is the fp32 difference vector
// and e = 2*sum(hi*lo) carries the rounding of its components (diff_split).
// n may be fractional. Reduced phases of several carriers can be added
// before the sin/cos.
TBP_HOST_DEVICE static inline float carrier_phase3(const CarrierCoef &k,
        float a, float b, float c3, float e, float n) {
#if defined(__CUDA_ARCH__)
    float h, he;
    carrier_dist3_df(a, b, c3, e, &h, &he);
    float t = __fmul_rn(k.c_hi, h);
    const float te = __fadd_rn(__fmaf_rn(k.c_hi, h, -t),
            __fmaf_rn(k.c_hi, he, __fmul_rn(k.c_lo, h)));
    float u = __fmul_rn(k.f_hi, n);
    const float ue = __fmaf_rn(k.f_hi, n, -u) + k.f_lo * n;
    t = __fmaf_rn(-2.0f, rintf(0.5f * t), t);
    u = __fmaf_rn(-2.0f, rintf(0.5f * u), u);
    float v = __fadd_rn(__fadd_rn(t, u), __fadd_rn(__fadd_rn(te, ue), k.off));
    return __fmaf_rn(-2.0f, rintf(0.5f * v), v);
#else
    const double s = (double)a * a + (double)b * b + (double)c3 * c3 + (double)e;
    const double R = std::sqrt(s > 0.0 ? s : 0.0);
    double v = ((double)k.c_hi + (double)k.c_lo) * R
        + ((double)k.f_hi + (double)k.f_lo) * (double)n + (double)k.off;
    v -= 2.0 * std::rint(0.5 * v);
    return (float)v;
#endif
}

TBP_HOST_DEVICE static inline void carrier_sincospi3(const CarrierCoef &k,
        float a, float b, float c3, float e, float n, float *sn, float *cs) {
    const float v = carrier_phase3(k, a, b, c3, e, n);
#if defined(__CUDA_ARCH__)
    sincospif(v, sn, cs);
#else
    sincospi<float>(v, sn, cs);
#endif
}

// Three-component form of range_index_base:
// (sqrt(a^2 + b^2 + c3^2 + e) + d0) / r_res.
TBP_HOST_DEVICE static inline float range_index3(const RangeIndexCoef &k,
        float a, float b, float c3, float e) {
#if defined(__CUDA_ARCH__)
    float h, he;
    carrier_dist3_df(a, b, c3, e, &h, &he);
    const float s = __fadd_rn(h, k.d0_hi);
    const float bb = __fadd_rn(s, -h);
    const float ae = __fadd_rn(
            __fadd_rn(__fadd_rn(h, -__fadd_rn(s, -bb)), __fadd_rn(k.d0_hi, -bb)),
            __fadd_rn(he, k.d0_lo));
    const float p = __fmul_rn(s, k.inv_hi);
    const float pe = __fadd_rn(__fmaf_rn(s, k.inv_hi, -p),
            __fmaf_rn(ae, k.inv_hi, __fmul_rn(s, k.inv_lo)));
    return __fadd_rn(p, pe);
#else
    const double s = (double)a * a + (double)b * b + (double)c3 * c3 + (double)e;
    const double R = std::sqrt(s > 0.0 ? s : 0.0);
    return (float)((R + (double)k.d0_hi + (double)k.d0_lo)
            * ((double)k.inv_hi + (double)k.inv_lo));
#endif
}

// Carrier of the polar <-> Cartesian image conversions:
// sign * pi * (ref*sqrt(h^2 + oz^2) - af*(h - r0)/dr), h the horizontal
// distance from the polar origin (ox, oy) to the point (x, y), oz the origin
// height and af the range alias modulation in half-cycles per polar bin.
// Both terms are evaluated in extended precision from the coordinate
// differences with their rounding.
struct GridCarrier {
    CarrierCoef r;  // on the 3D distance
    CarrierCoef a;  // on the horizontal distance (alias_fmod term)
};

static inline GridCarrier make_grid_carrier(double fc, double alias_fmod,
        double r0, double dr, double sign) {
    const double pi = 3.14159265358979323846;
    const double ref = 4.0 * fc / 299792458.0;
    const double af = alias_fmod / pi;
    GridCarrier g;
    g.r = make_carrier_coef(sign * ref, 0.0, 0.0);
    g.a = make_carrier_coef(-sign * af / dr, 0.0, sign * af * r0 / dr);
    return g;
}

TBP_HOST_DEVICE static inline void grid_carrier_sincospi(const GridCarrier &g,
        float x, float ox, float y, float oy, float oz, float *sn, float *cs) {
    float lx, ly;
    const float hx = diff_split(x, ox, &lx);
    const float hy = diff_split(y, oy, &ly);
    const float ec = 2.0f * (hx * lx + hy * ly);
    float v = carrier_phase3(g.r, hx, hy, oz, ec, 0.0f);
    if (g.a.c_hi != 0.0f) {
        v += carrier_phase3(g.a, hx, hy, 0.0f, ec, 0.0f);
    }
#if defined(__CUDA_ARCH__)
    sincospif(v, sn, cs);
#else
    sincospi<float>(v, sn, cs);
#endif
}

// Per range row table of the blocksvd_alpha kernels: 4 floats per row,
//   r        row range (the kernels take it from here so that it is the
//            same value the table entries were computed from)
//   s0       range sample index of the reference distance
//            R0 = sqrt(r^2 + z0^2), (R0 + d0) / r_res
//   cos, sin of the carrier pi*((ref - fm)*R0 - fm*d0)
// evaluated in double. The kernels accumulate on d - R0 in fp32 (see
// make_bp_carrier; the reference is the flat z0 plane also with a DEM, any
// reference close to the true distance works) and take the km-scale part
// of the phase from the table. Returns the pulse loop coefficient in
// radians per meter.
static inline double fill_blocksvd_row_table(float *tab, int Nr, double r0,
        double dr, double z0, double fc, double r_res, double d0,
        double data_fmod) {
    const double pi = 3.14159265358979323846;
    const double ref = 4.0 * fc / 299792458.0;
    const double fm = data_fmod / pi / r_res;
    const float r0f = (float)r0;
    const float drf = (float)dr;
    for (int i = 0; i < Nr; i++) {
        // Single rounding of r0 + i*dr on the fp32 grid parameters, as the
        // fused multiply-add of the image formation kernels gives.
        const float r = (float)((double)r0f + (double)i * (double)drf);
        const double R0 = std::sqrt((double)r * r + z0 * z0);
        double v = (ref - fm) * R0 - fm * d0;
        v -= 2.0 * std::rint(0.5 * v);
        tab[4 * i + 0] = r;
        tab[4 * i + 1] = (float)((R0 + d0) / r_res);
        tab[4 * i + 2] = (float)std::cos(pi * v);
        tab[4 * i + 3] = (float)std::sin(pi * v);
    }
    return pi * (ref - fm);
}

// Carrier of the forward projection (raw FMCW data simulation) kernels:
// -2*fc*tau half-cycles with tau = 2*(d + d0)/c, d the distance from the
// platform to the pixel. It is ~1e5 half-cycles at km range, where the fp32
// product (and the fp32 d + d0) is tens of mrad off, radians at 100 km. The
// sample dependent part of the phase (chirp rate times tau) is small and
// stays in fp32 in the kernels.
struct ProjCarrier {
    CarrierCoef car;      // c = -4*fc/c0 half-cycles per meter of d + d0
    float d0_hi, d0_lo;
};

static inline ProjCarrier make_proj_carrier(double fc, double d0) {
    ProjCarrier p;
    p.car = make_carrier_coef(-4.0 * fc / 299792458.0, 0.0, 0.0);
    p.d0_hi = (float)d0;
    p.d0_lo = (float)(d0 - (double)p.d0_hi);
    return p;
}

// Carrier phase in half-cycles, reduced to [-1, 1], of the pixel (x, y, z)
// seen from (px, py, pz). *D_out = d + d0 rounded once to fp32.
TBP_HOST_DEVICE static inline float proj_carrier_phase(const ProjCarrier &k,
        float x, float px, float y, float py, float z, float pz, float *D_out) {
#if defined(__CUDA_ARCH__)
    float lx, ly, lz;
    const float hx = diff_split(x, px, &lx);
    const float hy = diff_split(y, py, &ly);
    const float hz = diff_split(z, pz, &lz);
    const float ec = __fmul_rn(2.0f, __fmaf_rn(hx, lx, __fmaf_rn(hy, ly, __fmul_rn(hz, lz))));
    float h, he;
    carrier_dist3_df(hx, hy, hz, ec, &h, &he);
    // a + ae = d + d0
    const float a = __fadd_rn(h, k.d0_hi);
    const float bb = __fadd_rn(a, -h);
    const float ae = __fadd_rn(
            __fadd_rn(__fadd_rn(h, -__fadd_rn(a, -bb)), __fadd_rn(k.d0_hi, -bb)),
            __fadd_rn(he, k.d0_lo));
    float t = __fmul_rn(k.car.c_hi, a);
    const float te = __fadd_rn(__fmaf_rn(k.car.c_hi, a, -t),
            __fmaf_rn(k.car.c_hi, ae, __fmul_rn(k.car.c_lo, a)));
    t = __fmaf_rn(-2.0f, rintf(0.5f * t), t);
    const float v = __fadd_rn(t, te);
    *D_out = __fadd_rn(a, ae);
    return __fmaf_rn(-2.0f, rintf(0.5f * v), v);
#else
    const double dx = (double)x - (double)px;
    const double dy = (double)y - (double)py;
    const double dz = (double)z - (double)pz;
    const double D = std::sqrt(dx * dx + dy * dy + dz * dz)
        + (double)k.d0_hi + (double)k.d0_lo;
    double v = ((double)k.car.c_hi + (double)k.car.c_lo) * D;
    v -= 2.0 * std::rint(0.5 * v);
    *D_out = (float)D;
    return (float)v;
#endif
}

// Carrier split of the polar backprojection kernels. The per-pulse phase
// pi*ref*d - data_fmod*delta_r*(d + d0) is evaluated as
//   loop_coef * (d - R0)                       inside the pulse loop (fp32)
//   + pi*(c*R0 + f*n + off)                     once per pixel (car)
// where R0 is the distance from the frame origin (height z0) to the pixel.
// Any z0 gives the same image; the mean platform height keeps d - R0 small.
// The range sample index is split the same way (idx, see RangeIndexCoef).
// d - R0 is computed from the small platform offset terms (difference of
// squares over d + R0), so the loop never forms the phase of a km-scale
// distance in fp32. With dealias the range-dealias carrier
// exp(-j*pi*ref*R0 + j*alias_fmod*n) references the same R0, so it is folded
// into c and f and the carrier frequency cancels in double on the host.
struct BpCarrier {
    float loop_coef;     // rad per meter
    float loop_coef_hc;  // half-cycles per meter
    CarrierCoef car;
    RangeIndexCoef idx;  // sample index of R0
};

static inline BpCarrier make_bp_carrier(double fc, double r_res, double d0,
        double data_fmod, double alias_fmod, bool dealias) {
    const double pi = 3.14159265358979323846;
    const double ref = 4.0 * fc / 299792458.0;
    const double fm = data_fmod / pi / r_res;
    BpCarrier b;
    b.loop_coef = (float)(pi * (ref - fm));
    b.loop_coef_hc = (float)(ref - fm);
    b.car = make_carrier_coef(dealias ? -fm : ref - fm,
                              dealias ? alias_fmod / pi : 0.0, -fm * d0);
    b.idx = make_range_index_coef(r_res, d0);
    return b;
}

TBP_HOST_DEVICE static inline float lanczos_kernel(float x, float a) {
    // |x| >= a is ensured by calling code
    if (x == 0.0f) {
        return 1.0f;
    }
    return tbp_sinpif(x) / (kPI * x) * tbp_sinpif(x/a) / (kPI * x / a);
}

TBP_HOST_DEVICE static inline float knab_kernel_norm(int order, float v) {
    float a = 0.5f * order;
    return expf(-2.0f*a*kPI*v);
}

TBP_HOST_DEVICE static inline float knab_kernel(float x, float a, float v, float norm) {
    // This is needed due to rounding errors.
    if (fabsf(x) >= a) {
        return 0.0f;
    }
    if (x == 0.0f) {
        return 1.0f;
    }
    float xa = x / a;
    float n = expf(kPI * a * v * (sqrtf(1.0f - xa*xa) - 1.0f));
    return (tbp_sinpif(x) / (kPI * x)) * (norm/(n*(norm + 1.0f)) + n/(norm + 1.0f));
}

// Shared tx_power helpers.
//
// Edge-clamped bilinear sample of the 3 tx_power DEM channels (z, dz/dx,
// dz/dy) at fractional cell (fr, ft). Same cell-start index convention as the
// image->DEM mapping fr = idr * dem_nr / nr used by the coherent kernels.
TBP_HOST_DEVICE static inline void tx_power_dem_sample(const float* dem, int dem_nr,
        int dem_ntheta, float fr, float ft,
        float* z, float* dzdx, float* dzdy) {
    int ir0 = (int)fr;
    ir0 = ir0 < dem_nr - 1 ? ir0 : dem_nr - 1;
    const int ir1 = ir0 + 1 < dem_nr ? ir0 + 1 : dem_nr - 1;
    const float wr = fr - ir0;
    int it0 = (int)ft;
    it0 = it0 < dem_ntheta - 1 ? it0 : dem_ntheta - 1;
    const int it1 = it0 + 1 < dem_ntheta ? it0 + 1 : dem_ntheta - 1;
    const float wt = ft - it0;
    const size_t np = (size_t)dem_nr * dem_ntheta;
    float out[3];
    for (int c = 0; c < 3; c++) {
        const float* row0 = dem + c * np + (size_t)ir0 * dem_ntheta;
        const float* row1 = dem + c * np + (size_t)ir1 * dem_ntheta;
        const float a = tbp_ldg(&row0[it0])
                + wt * (tbp_ldg(&row0[it1]) - tbp_ldg(&row0[it0]));
        const float b = tbp_ldg(&row1[it0])
                + wt * (tbp_ldg(&row1[it1]) - tbp_ldg(&row1[it0]));
        out[c] = a + wr * (b - a);
    }
    *z = out[0]; *dzdx = out[1]; *dzdy = out[2];
}

// Accumulate the transmit-power moments for one ground pixel over all sweeps.
// px_base, py_base: pixel ground position. Per sweep the platform height is
// h_fixed (slant grid) or the sweep pos z (ground grid). min_sin2 is the floor
// on sin^2 of the look angle for the sigma/gamma normalizations. Fills
// pixel = sum wi/sinl and the Welford weighted moments (m_w, m_mean, m_s) of
// the ground-frame line-of-sight azimuth. Shared by the direct and factorized
// (accum) polar and Cartesian tx_power kernels.
//
// With HasDem the pixel sits at height z_base with Cartesian terrain slopes
// (dzdx, dzdy): the platform height over the pixel becomes pos_z - z_base
// (also fixing the antenna elevation lookup), and sigma/gamma use the local
// patch orientation instead of the flat-ground incidence. With up-range slope
// u = s/Rg along the ground LOS and normal magnitude N = sqrt(1+|grad z|^2):
//   sigma_0: projected-area factor (Ulander) (sin(inc) - u*cos(inc))/N;
//            the azimuth slope enters only through N.
//   gamma_0: additionally divided by cos(local incidence) = (s+h)/(d*N)
//            (terrain-flattened gamma).
// Both clamp at the flat-formula floor (max(sqrt(f), x) == sqrt(max(f, x^2))
// for x >= 0, so zero slopes reproduce the flat expressions exactly). Layover
// folds clamp at the floor since tx_power is a divisor; shadowed patches
// (gamma) roll continuously to near-zero contribution via the clamped
// cos(local incidence).
template<bool HasDem = false>
TBP_HOST_DEVICE static inline void tx_power_pixel_moments(
        float px_base, float py_base, bool use_h_fixed, float h_fixed,
        float z_base, float dzdx, float dzdy,
        const float* pos, const float* att, int nsweeps,
        const float* g, float g_az0, float g_el0, float g_daz, float g_del,
        int g_naz, int g_nel, const float* wa, int normalization,
        float min_sin2,
        float* pixel, float* m_w, float* m_mean, float* m_s) {
    float acc = 0.0f, mw = 0.0f, mmean = 0.0f, ms = 0.0f;
    float inv_N = 1.0f, sin_floor = 0.0f;
    if constexpr (HasDem) {
        inv_N = 1.0f / sqrtf(1.0f + dzdx*dzdx + dzdy*dzdy);
        sin_floor = sqrtf(min_sin2);
    }
    for (int i = 0; i < nsweeps; i++) {
        const float px = px_base - pos[i*3 + 0];
        const float py = py_base - pos[i*3 + 1];
        float h = use_h_fixed ? h_fixed : pos[i*3 + 2];
        if constexpr (HasDem) h -= z_base;
        const float d = sqrtf(px*px + py*py + h*h);
        const float look_angle = asinf(fmaxf(-h / d, -1.0f));
        const float psi = atan2f(py, px);  // ground-frame LOS azimuth
        float el_a = look_angle - att[3*i + 0];
        float az_a = psi - att[3*i + 2];
        const float pitch = att[3*i + 1];
        if (pitch != 0.0f) {
            // Pitch rotates the antenna about its boresight (the along-track
            // attitude angle for a side-looking antenna). Rotate the
            // roll/yaw-compensated LOS about the pattern x axis with the full
            // spherical rotation (x = cos(el)cos(az), y = cos(el)sin(az),
            // z = sin(el)), matching a pattern rotated by the same angle
            // about [1, 0, 0]. Zero pitch takes the exact legacy path.
            const float ce = cosf(el_a);
            const float ux = ce * cosf(az_a);
            const float uy = ce * sinf(az_a);
            const float uz = sinf(el_a);
            const float cp = cosf(pitch);
            const float sp = sinf(pitch);
            const float uyp = cp * uy - sp * uz;
            const float uzp = sp * uy + cp * uz;
            el_a = asinf(fmaxf(-1.0f, fminf(1.0f, uzp)));
            az_a = atan2f(uyp, ux);
        }
        const float el_idx = (el_a - g_el0) / g_del;
        const float az_idx = (az_a - g_az0) / g_daz;
        const int el_int = el_idx;
        const int az_int = az_idx;
        // Reject samples below the pattern's first row/column (negative
        // fractional index) rather than extrapolating gain below the edge.
        if (el_idx < 0.0f || el_int + 1 >= g_nel) continue;
        if (az_idx < 0.0f || az_int + 1 >= g_naz) continue;
        const float g_i = interp2d<float>(g, g_nel, g_naz,
                el_int, el_idx - el_int, az_int, az_idx - az_int);
        float sinl = 1.0f;
        if constexpr (HasDem) {
            if (normalization == 1 || normalization == 2) {
                const float Rg2 = px*px + py*py;
                const float Rg = fmaxf(sqrtf(Rg2), 1e-6f);
                const float s = px*dzdx + py*dzdy;
                if (normalization == 1) {           // sigma_0
                    sinl = fmaxf(sin_floor, (Rg2 - s*h) * inv_N / (Rg * d));
                } else {                            // gamma_0
                    // cos(local incidence) = (s + h) / (d * N) goes to zero
                    // at grazing and negative in shadow. Clamp it at a small
                    // positive value so the shadowed contribution rolls
                    // continuously to (nearly) zero instead of jumping; the
                    // discontinuity would break the factorized (ffbp)
                    // interpolation at the shadow boundary.
                    const float floor_g = sin_floor * d / fmaxf(h, 1e-3f);
                    const float den = Rg * fmaxf(s + h, 1e-3f * d);
                    sinl = fmaxf(floor_g, (Rg2 - s*h) / den);
                }
            } else if (normalization == 3) {        // point (d^4)
                sinl = d;
            }
        } else {
            if (normalization == 1) {           // sigma_0
                sinl = sqrtf(fmaxf(min_sin2, 1.0f - (h*h)/(d*d)));
            } else if (normalization == 2) {    // gamma_0
                sinl = sqrtf(fmaxf(min_sin2, 1.0f - (h*h)/(d*d))) * d / h;
            } else if (normalization == 3) {    // point (d^4)
                sinl = d;
            }
        }
        const float w = wa[i];
        const float wi = g_i * g_i * w * w / (d*d*d);
        acc += wi / sinl;
        // Welford weighted update. Skip zero weights: with m_w still zero they
        // give 0/0 = NaN and poison the moments.
        if (wi > 0.0f) {
            const float wsum = mw + wi;
            const float delta = psi - mmean;
            mmean += delta * wi / wsum;
            ms += wi * delta * (psi - mmean);
            mw = wsum;
        }
    }
    *pixel = acc; *m_w = mw; *m_mean = mmean; *m_s = ms;
}

// Interpolate the 4 tx_power accumulator channels (S, W, P1, M2) of one input
// map at a fractional cell and combine them into the running merge totals with
// Chan's parallel-variance formula. Inputs with non-positive weight contribute
// nothing. Shared by the polar (ffbp_tx_power_merge2) and Cartesian
// (cart_tx_power_merge2) merge kernels.
TBP_HOST_DEVICE static inline void tx_power_merge_sample(const float* acc, int nx, int ny,
        int xi, float xf, int yi, float yf,
        float* S, float* W, float* P1, float* M2) {
    const size_t np = (size_t)nx * ny;
    const float w = interp2d<float>(&acc[1*np], nx, ny, xi, xf, yi, yf);
    if (w <= 0.0f) return;
    const float s  = interp2d<float>(&acc[0*np], nx, ny, xi, xf, yi, yf);
    const float p1 = interp2d<float>(&acc[2*np], nx, ny, xi, xf, yi, yf);
    const float m2 = interp2d<float>(&acc[3*np], nx, ny, xi, xf, yi, yf);
    if (*W > 0.0f) {
        // Chan's parallel variance combination of the weighted psi moments.
        const float delta = *P1 / *W - p1 / w;
        *M2 += m2 + delta * delta * (*W) * w / (*W + w);
    } else {
        *M2 += m2;
    }
    *S += s; *W += w; *P1 += p1;
}

// Element-wise a (*|/) interp2d(b) at one output element of the
// div/mul_2d_interp_linear ops: maps output cell (id0, id1) of the [Na0, Na1]
// grid onto the [Nb0, Nb1] input grid with edge-clamped bilinear
// interpolation. Shared by the CPU (OpenMP loop) and CUDA (kernel) callers.
template<typename T, typename T2>
TBP_HOST_DEVICE static inline void interp2d_combine_elem(const T* a, const T2* b, T* out,
        int Na0, int Na1, int Nb0, int Nb1, bool is_div, int idx, int idbatch) {
    const int id0 = idx / Na1;
    const int id1 = idx % Na1;

    if (id0 >= Na0 || id1 >= Na1) return;

    // Map from output grid [0, Na0-1] x [0, Na1-1] to input grid [0, Nb0-1] x [0, Nb1-1]
    float b0_float = (float)id0 * (Nb0 - 1) / (Na0 - 1);
    float b1_float = (float)id1 * (Nb1 - 1) / (Na1 - 1);

    int b0_int = (int)floorf(b0_float);
    int b1_int = (int)floorf(b1_float);
    float b0_frac = b0_float - b0_int;
    float b1_frac = b1_float - b1_int;

    // Clamp to valid range
    b0_int = b0_int < Nb0 - 2 ? b0_int : Nb0 - 2;
    b1_int = b1_int < Nb1 - 2 ? b1_int : Nb1 - 2;
    b0_int = b0_int > 0 ? b0_int : 0;
    b1_int = b1_int > 0 ? b1_int : 0;

    const T2 v = interp2d<T2>(&b[idbatch * Nb1 * Nb0], Nb0, Nb1, b0_int, b0_frac, b1_int, b1_frac);
    const int oidx = idbatch * Na1 * Na0 + id0 * Na1 + id1;
    if (is_div) {
        out[oidx] = a[oidx] / static_cast<T>(v);
    } else {
        out[oidx] = a[oidx] * static_cast<T>(v);
    }
}

}
#endif
