#include "util.h"

namespace torchbp {

__global__ void polar_interp_kernel_linear(const complex64_t *img, complex64_t
        *out, const float *dorigin, float rotation, float ref_phase, float r0,
        float dr, float theta0, float dtheta, int Nr, int Ntheta, float r1,
        float dr1, float theta1, float dtheta1, int Nr1, int Ntheta1,
        float z1, float alias_fmod) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float d = r1 + dr1 * idr;
    float t = theta1 + dtheta1 * idtheta;
    if (rotation != 0.0f) {
        t = sinf(asinf(t) - rotation);
    }
    if (t < -1.0f || t > 1.0f) {
        // The output tensor is uninitialized; write zeros, don't skip.
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
        return;
    }
    const float dorig0 = dorigin[idbatch * 3 + 0];
    const float dorig1 = dorigin[idbatch * 3 + 1];
    const float sint = t;
    const float cost = sqrtf(1.0f - t*t);
    const float rp = sqrtf(d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint));
    const float arg = (d*sint + dorig1) / (d*cost + dorig0);
    const float tp = arg / sqrtf(1.0f + arg*arg);

    const float dri = (rp - r0) / dr;
    const float dti = (tp - theta0) / dtheta;

    const int dri_int = dri;
    const float dri_frac = dri - dri_int;
    const int dti_int = dti;
    const float dti_frac = dti - dti_int;

    if (dri_int >= 0 && dri_int < Nr-1 && dti_int >= 0 && dti_int < Ntheta-1) {
        complex64_t v = interp2d<complex64_t>(&img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac, dti_int, dti_frac);
        float ref_sin, ref_cos;
        const float z0 = z1 + dorigin[idbatch * 3 + 2];
        const float dz = sqrtf(z1*z1 + d*d);
        const float rpz = sqrtf(z0*z0 + rp*rp);
        sincospif(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = v * ref;
    } else {
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
    }
}

__global__ void polar_interp_kernel_linear_grad(const complex64_t *img, const
        float *dorigin, float rotation, float ref_phase, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float r1, float dr1,
        float theta1, float dtheta1, int Nr1, int Ntheta1, float z1, const complex64_t
        *grad, complex64_t *img_grad, float *dorigin_grad, float alias_fmod) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    const complex64_t I = {0.0f, 1.0f};

    const float d = r1 + dr1 * idr;
    float t = theta1 + dtheta1 * idtheta;
    if (t > 1.0f) {
        t = 1.0f;
    }
    if (rotation != 0.0f) {
        t = sinf(asinf(t) - rotation);
    }

    // Out-of-range threads can't return early because every lane in the warp
    // must participate in the shuffle reduction below. They stay alive with
    // zero contributions instead.
    const bool active = idx < Nr1 * Ntheta1 && t >= -1.0f && t <= 1.0f;

    const float dorig0 = dorigin[idbatch * 3 + 0];
    const float dorig1 = dorigin[idbatch * 3 + 1];
    const float dorig2 = dorigin[idbatch * 3 + 2];
    const float sint = t;
    const float cost = sqrtf(1.0f - t*t);
    const float rp = sqrtf(d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint));
    const float arg = (d*sint + dorig1) / (d*cost + dorig0);
    const float cosarg = sqrtf(1.0f + arg*arg);
    const float tp = arg / cosarg;

    const float dri = (rp - r0) / dr;
    const float dti = (tp - theta0) / dtheta;

    const int dri_int = dri;
    const float dri_frac = dri - dri_int;

    const int dti_int = dti;
    const float dti_frac = dti - dti_int;

    complex64_t v = {0.0f, 0.0f};
    complex64_t ref = {0.0f, 0.0f};

    const float z0 = z1 + dorig2;
    const float rpz = sqrtf(z0*z0 + rp*rp);
    const bool in_grid = active && dri_int >= 0 && dri_int < Nr-1 &&
                         dti_int >= 0 && dti_int < Ntheta-1;
    if (in_grid) {
        v = interp2d<complex64_t>(&img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac, dti_int, dti_frac);
        float ref_sin, ref_cos;
        const float dz = sqrtf(z1*z1 + d*d);
        sincospif(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
        ref = {ref_cos, ref_sin};
    }

    if (dorigin_grad != nullptr) {
        float g_dorig0 = 0.0f;
        float g_dorig1 = 0.0f;
        float g_dorig2 = 0.0f;

        if (in_grid) {
            const complex64_t dref_drpz = I * kPI * ref_phase * ref;
            const complex64_t dref_ddri = -I * kPI * alias_fmod * ref;
            const complex64_t dv_drp = interp2d_gradx<complex64_t>(
                    &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac,
                    dti_int, dti_frac) / dr;
            const complex64_t dv_dt = interp2d_grady<complex64_t>(
                    &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac,
                    dti_int, dti_frac) / dtheta;
            const float drp_dorig0 = (cost*d + dorig0) / rp;
            const float drp_dorig1 = (sint*d + dorig1) / rp;
            const float drpz_dorig0 = (cost*d + dorig0) / rpz;
            const float drpz_dorig1 = (sint*d + dorig1) / rpz;
            const float drpz_dorig2 = (dorig2 + z1) / rpz;
            const float dt_darg = -arg*arg/(cosarg*cosarg*cosarg) + 1.0f / cosarg;
            const float darg_dorig0 = -(d*sint + dorig1) / ((dorig0 + d*cost)*(dorig0 + d*cost));
            const float darg_dorig1 = 1.0f / (cost*d + dorig0);

            const complex64_t g = grad[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta];
            const complex64_t dout_dorig0 = ref * (dv_drp * drp_dorig0 + dv_dt * dt_darg * darg_dorig0) + v * dref_drpz * drpz_dorig0 + v * dref_ddri * drp_dorig0 / dr;
            const complex64_t dout_dorig1 = ref * (dv_drp * drp_dorig1 + dv_dt * dt_darg * darg_dorig1) + v * dref_drpz * drpz_dorig1 + v * dref_ddri * drp_dorig1 / dr;
            const complex64_t dout_dorig2 = v * dref_drpz * drpz_dorig2;
            g_dorig0 = cuda::std::real(g * cuda::std::conj(dout_dorig0));
            g_dorig1 = cuda::std::real(g * cuda::std::conj(dout_dorig1));
            g_dorig2 = cuda::std::real(g * cuda::std::conj(dout_dorig2));
        }

        for (int offset = 16; offset > 0; offset /= 2) {
            g_dorig0 += __shfl_down_sync(FULL_MASK, g_dorig0, offset);
            g_dorig1 += __shfl_down_sync(FULL_MASK, g_dorig1, offset);
            g_dorig2 += __shfl_down_sync(FULL_MASK, g_dorig2, offset);
        }

        if (threadIdx.x % 32 == 0) {
            atomicAdd(&(dorigin_grad[idbatch * 3 + 0]), g_dorig0);
            atomicAdd(&(dorigin_grad[idbatch * 3 + 1]), g_dorig1);
            atomicAdd(&(dorigin_grad[idbatch * 3 + 2]), g_dorig2);
        }
    }

    if (img_grad != nullptr) {
        if (in_grid) {
            complex64_t g = grad[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] * cuda::std::conj(ref);

            complex64_t g11 = g * (1.0f-dri_frac)*(1.0f-dti_frac);
            complex64_t g12 = g * (1.0f-dri_frac)*dti_frac;
            complex64_t g21 = g * dri_frac*(1.0f-dti_frac);
            complex64_t g22 = g * dri_frac*dti_frac;
            float2 *x11 = (float2*)&img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int];
            float2 *x12 = (float2*)&img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int + 1];
            float2 *x21 = (float2*)&img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int];
            float2 *x22 = (float2*)&img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int + 1];
            atomicAdd(&x11->x, g11.real());
            atomicAdd(&x11->y, g11.imag());
            atomicAdd(&x12->x, g12.real());
            atomicAdd(&x12->y, g12.imag());
            atomicAdd(&x21->x, g21.real());
            atomicAdd(&x21->y, g21.imag());
            atomicAdd(&x22->x, g22.real());
            atomicAdd(&x22->y, g22.imag());
        }
    }
}

__global__ void polar_interp_kernel_lanczos(const complex64_t *img,
        complex64_t *out, const float *dorigin,
        float rotation, float ref_phase, float r0, float dr, float theta0,
        float dtheta, int Nr, int Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, int order, float alias_fmod) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float d = r1 + dr1 * idr;
    float t = theta1 + dtheta1 * idtheta;
    if (rotation != 0.0f) {
        t = sinf(asinf(t) - rotation);
    }
    if (t < -1.0f || t > 1.0f) {
        // The output tensor is uninitialized; write zeros, don't skip.
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
        return;
    }
    const float dorig0 = dorigin[idbatch * 3 + 0];
    const float dorig1 = dorigin[idbatch * 3 + 1];
    const float sint = t;
    const float cost = sqrtf(1.0f - t*t);
    const float rp = sqrtf(d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint));
    const float arg = (d*sint + dorig1) / (d*cost + dorig0);
    const float tp = arg / sqrtf(1.0f + arg*arg);

    const float dri = (rp - r0) / dr;
    const float dti = (tp - theta0) / dtheta;

    if (dri >= 0 && dri < Nr-1 && dti >= 0 && dti < Ntheta-1) {
        complex64_t v = lanczos_interp_2d<complex64_t, complex64_t>(
                &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri, dti, order);
        float ref_sin, ref_cos;
        const float z0 = z1 + dorigin[idbatch * 3 + 2];
        const float dz = sqrtf(z1*z1 + d*d);
        const float rpz = sqrtf(z0*z0 + rp*rp);
        sincospif(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = v * ref;
    } else {
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
    }
}

template<typename T>
__global__ void polar_to_cart_kernel_linear(const T *img, T
        *out, const float *origin, float rotation, float ref_phase, float r0,
        float dr, float theta0, float dtheta, int Nr, int Ntheta, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float alias_fmod, GridCarrier gc) {
    const int id1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = id1 % Ny;
    const int idx = id1 / Ny;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    if (id1 >= Nx * Ny) {
        return;
    }

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float x = x0 + dx * idx;
    const float y = y0 + dy * idy;
    const float d = sqrtf((x-orig0)*(x-orig0) + (y-orig1)*(y-orig1));
    const float dz = sqrtf(d*d + orig2*orig2);
    float t = (y - orig1) / d; // Sin of angle
    float tc = (x - orig0) / d; // Cos of angle
    float rs = sinf(rotation);
    float rc = cosf(rotation);
    float cosa = t*rs  + tc*rc;
    if (rotation != 0.0f) {
        t = rc * t - rs * tc;
    }
    const float dri = (d - r0) / dr;
    const float dti = (t - theta0) / dtheta;

    const int dri_int = dri;
    const float dri_frac = dri - dri_int;
    const int dti_int = dti;
    const float dti_frac = dti - dti_int;

    if (cosa >= 0 && dri >= 0.0f && dri_int < Nr-1 && dti >= 0.0f && dti_int < Ntheta-1) {
        T v = interp2d<T>(&img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac, dti_int, dti_frac);
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            float ref_sin, ref_cos;
            grid_carrier_sincospi(gc, x, orig0, y, orig1, orig2, &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            out[idbatch * Nx * Ny + idx*Ny + idy] = v * ref;
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = v;
        }
    } else {
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            out[idbatch * Nx * Ny + idx*Ny + idy] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = 0.0f;
        }
    }
}

__global__ void polar_to_cart_kernel_linear_grad(const complex64_t *img,
        const float *origin, float rotation, float ref_phase,
        float r0, float dr, float theta0, float dtheta, int Nr, int Ntheta,
        float x0, float dx, float y0, float dy, int Nx, int Ny, float alias_fmod,
        const complex64_t *grad, complex64_t *img_grad, float *origin_grad, GridCarrier gc) {
    const int id1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = id1 % Ny;
    const int idx = id1 / Ny;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float x = x0 + dx * idx;
    const float y = y0 + dy * idy;
    const float d = sqrtf((x-orig0)*(x-orig0) + (y-orig1)*(y-orig1));
    const float dz = sqrtf((x-orig0)*(x-orig0) + (y-orig1)*(y-orig1) + orig2*orig2);
    float t = (y - orig1) / d; // Sin of angle
    float tc = (x - orig0) / d; // Cos of angle
    float rs = sinf(rotation);
    float rc = cosf(rotation);
    float cosa = t*rs  + tc*rc;
    if (rotation != 0.0f) {
        t = rc * t - rs * tc;
    }

    // Out-of-range threads can't return early because every lane in the warp
    // must participate in the shuffle reduction below. They stay alive with
    // zero contributions instead.
    const bool active = id1 < Nx * Ny;

    const float dri = (d - r0) / dr;
    const float dti = (t - theta0) / dtheta;

    const int dri_int = dri;
    const float dri_frac = dri - dri_int;
    const int dti_int = dti;
    const float dti_frac = dti - dti_int;

    float g_origin0 = 0.0f;
    float g_origin1 = 0.0f;
    float g_origin2 = 0.0f;

    if (active && cosa >= 0 && dri >= 0.0f && dri_int < Nr-1 && dti >= 0.0f && dti_int < Ntheta-1) {
        complex64_t v = interp2d<complex64_t>(&img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac, dti_int, dti_frac);
        float ref_sin, ref_cos;
        grid_carrier_sincospi(gc, x, orig0, y, orig1, orig2, &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};

        if (origin_grad != nullptr) {
            const complex64_t I = {0.0f, 1.0f};

            const complex64_t dref_dz = I * kPI * ref_phase * ref;
            const complex64_t dref_ddri = -I * kPI * alias_fmod * ref;
            const complex64_t dv_dd = interp2d_gradx<complex64_t>(
                    &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac,
                    dti_int, dti_frac) / dr;
            const complex64_t dv_dt = interp2d_grady<complex64_t>(
                    &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac,
                    dti_int, dti_frac) / dtheta;
            const float dt1_dorig0 = rc * ((x - orig0) * (y - orig1) / (d*d*d));
            const float dt1_dorig1 = rc * ((y - orig1) * (y - orig1) / (d*d*d) - 1.0f / d);
            const float dt2_dorig0 = -rs * ((x - orig0) * (x - orig0) / (d*d*d) - 1.0f / d);
            const float dt2_dorig1 = -rs * ((x - orig0) * (y - orig1) / (d*d*d));
            const float dt_dorig0 = dt1_dorig0 + dt2_dorig0;
            const float dt_dorig1 = dt1_dorig1 + dt2_dorig1;
            const float dd_dorig0 = (orig0 - x) / d;
            const float dd_dorig1 = (orig1 - y) / d;
            const complex64_t dv_dorig0 = dv_dd * dd_dorig0 + dv_dt * dt_dorig0;
            const complex64_t dv_dorig1 = dv_dd * dd_dorig1 + dv_dt * dt_dorig1;
            const float dz_dorig0 = (orig0 - x) / dz;
            const float dz_dorig1 = (orig1 - y) / dz;
            const float dz_dorig2 = orig2 / dz;
            const complex64_t dref_dorig0 = dref_dz * dz_dorig0 + dref_ddri * dd_dorig0 / dr;
            const complex64_t dref_dorig1 = dref_dz * dz_dorig1 + dref_ddri * dd_dorig1 / dr;
            const complex64_t dref_dorig2 = dref_dz * dz_dorig2;
            const complex64_t dout_dorig0 = dv_dorig0 * ref + v * dref_dorig0;
            const complex64_t dout_dorig1 = dv_dorig1 * ref + v * dref_dorig1;
            const complex64_t dout_dorig2 = v * dref_dorig2;

            const complex64_t g = grad[idbatch * Nx * Ny + idx*Ny + idy];
            g_origin0 = cuda::std::real(g * cuda::std::conj(dout_dorig0));
            g_origin1 = cuda::std::real(g * cuda::std::conj(dout_dorig1));
            g_origin2 = cuda::std::real(g * cuda::std::conj(dout_dorig2));
        }

        if (img_grad != nullptr) {
            if (dri_int >= 0 && dri_int < Nr-1 && dti_int >= 0 && dti_int < Ntheta-1) {
                complex64_t g = grad[idbatch * Nx * Ny + idx*Ny + idy] * cuda::std::conj(ref);

                complex64_t g11 = g * (1.0f-dri_frac)*(1.0f-dti_frac);
                complex64_t g12 = g * (1.0f-dri_frac)*dti_frac;
                complex64_t g21 = g * dri_frac*(1.0f-dti_frac);
                complex64_t g22 = g * dri_frac*dti_frac;
                float2 *x11 = (float2*)&img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int];
                float2 *x12 = (float2*)&img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int + 1];
                float2 *x21 = (float2*)&img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int];
                float2 *x22 = (float2*)&img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int + 1];
                atomicAdd(&x11->x, g11.real());
                atomicAdd(&x11->y, g11.imag());
                atomicAdd(&x12->x, g12.real());
                atomicAdd(&x12->y, g12.imag());
                atomicAdd(&x21->x, g21.real());
                atomicAdd(&x21->y, g21.imag());
                atomicAdd(&x22->x, g22.real());
                atomicAdd(&x22->y, g22.imag());
            }
        }
    }

    if (origin_grad != nullptr) {
        for (int offset = 16; offset > 0; offset /= 2) {
            g_origin0 += __shfl_down_sync(FULL_MASK, g_origin0, offset);
            g_origin1 += __shfl_down_sync(FULL_MASK, g_origin1, offset);
            g_origin2 += __shfl_down_sync(FULL_MASK, g_origin2, offset);
        }

        if (threadIdx.x % 32 == 0) {
            atomicAdd(&(origin_grad[idbatch * 3 + 0]), g_origin0);
            atomicAdd(&(origin_grad[idbatch * 3 + 1]), g_origin1);
            atomicAdd(&(origin_grad[idbatch * 3 + 2]), g_origin2);
        }
    }
}

at::Tensor polar_to_cart_linear_cuda(
          const at::Tensor &img,
          const at::Tensor &origin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr,
          double theta0,
          double dtheta,
          int64_t Nr,
          int64_t Ntheta,
          double x0,
          double y0,
          double dx,
          double dy,
          int64_t Nx,
          int64_t Ny,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat || img.dtype() == at::kFloat);
	TORCH_CHECK(origin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CUDA);
	at::Tensor origin_contig = origin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nx, Ny}, img_contig.options());
	const float* origin_ptr = origin_contig.data_ptr<float>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nx * Ny;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, 1.0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

	if (img.dtype() == at::kComplexFloat) {
        c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
        c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
        polar_to_cart_kernel_linear<complex64_t>
              <<<block_count, thread_per_block, 0, stream>>>(
                      (const complex64_t*)img_ptr,
                      (complex64_t*)out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      alias_fmod/kPI,
                      gc);
    } else {
        float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        polar_to_cart_kernel_linear<float>
              <<<block_count, thread_per_block, 0, stream>>>(
                      img_ptr,
                      out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      alias_fmod/kPI,
                      gc);
    }
	return out;
}

std::vector<at::Tensor> polar_to_cart_linear_grad_cuda(
          const at::Tensor &grad,
          const at::Tensor &img,
          const at::Tensor &origin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr,
          double theta0,
          double dtheta,
          int64_t Nr,
          int64_t Ntheta,
          double x0,
          double y0,
          double dx,
          double dy,
          int64_t Nx,
          int64_t Ny,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat);
	TORCH_CHECK(grad.dtype() == at::kComplexFloat);
	TORCH_CHECK(origin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(grad.device().type() == at::DeviceType::CUDA);
	at::Tensor origin_contig = origin.contiguous();
	const float* origin_ptr = origin_contig.data_ptr<float>();
	at::Tensor img_contig = img.contiguous();
	at::Tensor grad_contig = grad.contiguous();
    c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* grad_ptr = grad_contig.data_ptr<c10::complex<float>>();
    at::Tensor img_grad;
    c10::complex<float>* img_grad_ptr = nullptr;
    if (img.requires_grad()) {
        img_grad = torch::zeros_like(img);
        img_grad_ptr = img_grad.data_ptr<c10::complex<float>>();
    } else {
        img_grad = torch::Tensor();
    }

    at::Tensor origin_grad;
	float* origin_grad_ptr = nullptr;
    if (origin.requires_grad()) {
        origin_grad = torch::zeros_like(origin);
        origin_grad_ptr = origin_grad.data_ptr<float>();
    } else {
        origin_grad = torch::Tensor();
    }

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nx * Ny;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, 1.0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    polar_to_cart_kernel_linear_grad
          <<<block_count, thread_per_block, 0, stream>>>(
                  (const complex64_t*)img_ptr,
                  origin_ptr,
                  rotation,
                  ref_phase,
                  r0,
                  dr,
                  theta0,
                  dtheta,
                  Nr,
                  Ntheta,
                  x0,
                  dx,
                  y0,
                  dy,
                  Nx,
                  Ny,
                  alias_fmod/kPI,
                  (const complex64_t*)grad_ptr,
                  (complex64_t*)img_grad_ptr,
                  origin_grad_ptr,
                      gc);
    std::vector<at::Tensor> ret;
    ret.push_back(img_grad);
    ret.push_back(origin_grad);
	return ret;
}

template<typename T>
__global__ void polar_to_cart_kernel_lanczos(const T *img, T
        *out, const float *origin, float rotation, float ref_phase, float r0,
        float dr, float theta0, float dtheta, int Nr, int Ntheta, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float alias_fmod, int order, GridCarrier gc) {
    const int id1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = id1 % Ny;
    const int idx = id1 / Ny;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    if (id1 >= Nx * Ny) {
        return;
    }

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float x = x0 + dx * idx;
    const float y = y0 + dy * idy;
    const float d = sqrtf((x-orig0)*(x-orig0) + (y-orig1)*(y-orig1));
    const float dz = sqrtf(d*d + orig2*orig2);
    float t = (y - orig1) / d; // Sin of angle
    float tc = (x - orig0) / d; // Cos of angle
    float rs = sinf(rotation);
    float rc = cosf(rotation);
    float cosa = t*rs  + tc*rc;
    if (rotation != 0.0f) {
        t = rc * t - rs * tc;
    }
    const float dri = (d - r0) / dr;
    const float dti = (t - theta0) / dtheta;

    const int dri_int = dri;
    const int dti_int = dti;

    if (cosa >= 0 && dri >= 0.0f && dri_int < Nr-1 && dti >= 0.0f && dti_int < Ntheta-1) {
        T v = lanczos_interp_2d<T, T>(
                &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri, dti, order);
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            float ref_sin, ref_cos;
            grid_carrier_sincospi(gc, x, orig0, y, orig1, orig2, &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            out[idbatch * Nx * Ny + idx*Ny + idy] = v * ref;
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = v;
        }
    } else {
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            out[idbatch * Nx * Ny + idx*Ny + idy] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = 0.0f;
        }
    }
}


at::Tensor polar_to_cart_lanczos_cuda(
          const at::Tensor &img,
          const at::Tensor &origin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr,
          double theta0,
          double dtheta,
          int64_t Nr,
          int64_t Ntheta,
          double x0,
          double y0,
          double dx,
          double dy,
          int64_t Nx,
          int64_t Ny,
          double alias_fmod,
          int64_t order) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat || img.dtype() == at::kFloat);
	TORCH_CHECK(origin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CUDA);
	at::Tensor origin_contig = origin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nx, Ny}, img_contig.options());
	const float* origin_ptr = origin_contig.data_ptr<float>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nx * Ny;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, 1.0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

	if (img.dtype() == at::kComplexFloat) {
        c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
        c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
        polar_to_cart_kernel_lanczos<complex64_t>
              <<<block_count, thread_per_block, 0, stream>>>(
                      (const complex64_t*)img_ptr,
                      (complex64_t*)out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      alias_fmod/kPI,
                      order,
                      gc);
    } else {
        float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        polar_to_cart_kernel_lanczos<float>
              <<<block_count, thread_per_block, 0, stream>>>(
                      img_ptr,
                      out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      alias_fmod/kPI,
                      order,
                      gc);
    }
	return out;
}

// Inverse of polar_to_cart_kernel_linear. The Cartesian image contains the
// range carrier (polar_to_cart applies it after interpolation), so each
// interpolation tap is demodulated with the carrier evaluated at its own
// Cartesian grid point before the taps are combined. This is exactly
// interpolation of the pixelwise demodulated (dealiased) image and the
// output matches a dealiased polar image with alias_fmod modulation.
template<typename T>
__global__ void cart_to_polar_kernel_linear(const T *img, T *out,
        const float *origin, float rotation, float ref_phase, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float alias_fmod, GridCarrier gc) {
    const int id1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = id1 % Ntheta;
    const int idr = id1 / Ntheta;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    if (id1 >= Nr * Ntheta) {
        return;
    }

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float d = r0 + dr * idr;
    const float t = theta0 + dtheta * idtheta;
    // cost >= 0 restricts to the same forward half plane as the cosa >= 0
    // condition in polar_to_cart.
    const float cost = sqrtf(1.0f - t*t);
    // Rotate the polar frame angle back to the Cartesian frame.
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);
    const float sina = rc * t + rs * cost;
    const float cosa = rc * cost - rs * t;
    const float x = orig0 + d * cosa;
    const float y = orig1 + d * sina;
    const float xi = (x - x0) / dx;
    const float yi = (y - y0) / dy;

    const int xi_int = xi;
    const float xi_frac = xi - xi_int;
    const int yi_int = yi;
    const float yi_frac = yi - yi_int;

    if (t >= -1.0f && t <= 1.0f && xi >= 0.0f && xi_int < Nx-1 && yi >= 0.0f && yi_int < Ny-1) {
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            const float wx[2] = {1.0f - xi_frac, xi_frac};
            const float wy[2] = {1.0f - yi_frac, yi_frac};
            complex64_t v = {0.0f, 0.0f};
            for (int a = 0; a < 2; a++) {
                const float xk = x0 + dx * (xi_int + a);
                const float xk2 = (xk-orig0)*(xk-orig0);
                for (int b = 0; b < 2; b++) {
                    const float yk = y0 + dy * (yi_int + b);
                    const float dk = sqrtf(xk2 + (yk-orig1)*(yk-orig1));
                    const float dzk = sqrtf(dk*dk + orig2*orig2);
                    float ref_sin, ref_cos;
                    grid_carrier_sincospi(gc, xk, orig0, yk, orig1, orig2, &ref_sin, &ref_cos);
                    const complex64_t ref = {ref_cos, ref_sin};
                    v += wx[a] * wy[b] * ref * img[idbatch * Nx * Ny + (xi_int+a)*Ny + yi_int+b];
                }
            }
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = v;
        } else {
            T v = interp2d<T>(&img[idbatch * Nx * Ny], Nx, Ny, xi_int, xi_frac, yi_int, yi_frac);
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = v;
        }
    } else {
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = 0.0f;
        }
    }
}

__global__ void cart_to_polar_kernel_linear_grad(const complex64_t *img,
        const float *origin, float rotation, float ref_phase, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float alias_fmod,
        const complex64_t *grad, complex64_t *img_grad, float *origin_grad, GridCarrier gc) {
    const int id1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = id1 % Ntheta;
    const int idr = id1 / Ntheta;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float d = r0 + dr * idr;
    const float t = theta0 + dtheta * idtheta;
    const float cost = sqrtf(1.0f - t*t);
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);
    const float sina = rc * t + rs * cost;
    const float cosa = rc * cost - rs * t;
    const float x = orig0 + d * cosa;
    const float y = orig1 + d * sina;
    const float xi = (x - x0) / dx;
    const float yi = (y - y0) / dy;

    // Out-of-range threads can't return early because every lane in the warp
    // must participate in the shuffle reduction below. They stay alive with
    // zero contributions instead.
    const bool active = id1 < Nr * Ntheta;

    const int xi_int = xi;
    const float xi_frac = xi - xi_int;
    const int yi_int = yi;
    const float yi_frac = yi - yi_int;

    float g_origin0 = 0.0f;
    float g_origin1 = 0.0f;
    float g_origin2 = 0.0f;

    if (active && t >= -1.0f && t <= 1.0f && xi >= 0.0f && xi_int < Nx-1 && yi >= 0.0f && yi_int < Ny-1) {
        const complex64_t g = grad[idbatch * Nr * Ntheta + idr*Ntheta + idtheta];
        const float wx[2] = {1.0f - xi_frac, xi_frac};
        const float dwx[2] = {-1.0f, 1.0f};
        const float wy[2] = {1.0f - yi_frac, yi_frac};
        const float dwy[2] = {-1.0f, 1.0f};
        const complex64_t I = {0.0f, 1.0f};

        complex64_t dout_dorig0 = {0.0f, 0.0f};
        complex64_t dout_dorig1 = {0.0f, 0.0f};
        complex64_t dout_dorig2 = {0.0f, 0.0f};
        for (int a = 0; a < 2; a++) {
            const float xk = x0 + dx * (xi_int + a);
            for (int b = 0; b < 2; b++) {
                const float yk = y0 + dy * (yi_int + b);
                const float dk = sqrtf((xk-orig0)*(xk-orig0) + (yk-orig1)*(yk-orig1));
                const float dzk = sqrtf(dk*dk + orig2*orig2);
                float ref_sin, ref_cos;
                grid_carrier_sincospi(gc, xk, orig0, yk, orig1, orig2, &ref_sin, &ref_cos);
                const complex64_t ref = {ref_cos, ref_sin};
                const complex64_t vk = ref * img[idbatch * Nx * Ny + (xi_int+a)*Ny + yi_int+b];

                if (img_grad != nullptr) {
                    const complex64_t gk = g * wx[a] * wy[b] * cuda::std::conj(ref);
                    float2 *xg = (float2*)&img_grad[idbatch * Nx * Ny + (xi_int+a)*Ny + yi_int+b];
                    atomicAdd(&xg->x, gk.real());
                    atomicAdd(&xg->y, gk.imag());
                }

                if (origin_grad != nullptr) {
                    // The interpolation point moves one-to-one with the
                    // origin; the tap positions and the range and angle are
                    // fixed by the output grid.
                    const complex64_t dref_scale = -I * kPI * (ref_phase / dzk - alias_fmod / (dk * dr));
                    dout_dorig0 += (dwx[a] / dx) * wy[b] * vk
                        + wx[a] * wy[b] * vk * (dref_scale * (orig0 - xk));
                    dout_dorig1 += wx[a] * (dwy[b] / dy) * vk
                        + wx[a] * wy[b] * vk * (dref_scale * (orig1 - yk));
                    dout_dorig2 += wx[a] * wy[b] * vk * (-I * kPI * ref_phase * orig2 / dzk);
                }
            }
        }

        if (origin_grad != nullptr) {
            g_origin0 = cuda::std::real(g * cuda::std::conj(dout_dorig0));
            g_origin1 = cuda::std::real(g * cuda::std::conj(dout_dorig1));
            g_origin2 = cuda::std::real(g * cuda::std::conj(dout_dorig2));
        }
    }

    if (origin_grad != nullptr) {
        for (int offset = 16; offset > 0; offset /= 2) {
            g_origin0 += __shfl_down_sync(FULL_MASK, g_origin0, offset);
            g_origin1 += __shfl_down_sync(FULL_MASK, g_origin1, offset);
            g_origin2 += __shfl_down_sync(FULL_MASK, g_origin2, offset);
        }

        if (threadIdx.x % 32 == 0) {
            atomicAdd(&(origin_grad[idbatch * 3 + 0]), g_origin0);
            atomicAdd(&(origin_grad[idbatch * 3 + 1]), g_origin1);
            atomicAdd(&(origin_grad[idbatch * 3 + 2]), g_origin2);
        }
    }
}

// Inverse of polar_to_cart_kernel_lanczos. See cart_to_polar_kernel_linear
// for why every tap is demodulated with its own carrier: the phase varies in
// both dimensions so lanczos_interp_2d cannot be used for the complex path.
template<typename T>
__global__ void cart_to_polar_kernel_lanczos(const T *img, T *out,
        const float *origin, float rotation, float ref_phase, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float alias_fmod,
        int order, GridCarrier gc) {
    const int id1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = id1 % Ntheta;
    const int idr = id1 / Ntheta;
    const int idbatch = blockIdx.y * blockDim.y + threadIdx.y;

    if (id1 >= Nr * Ntheta) {
        return;
    }

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float d = r0 + dr * idr;
    const float t = theta0 + dtheta * idtheta;
    const float cost = sqrtf(1.0f - t*t);
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);
    const float sina = rc * t + rs * cost;
    const float cosa = rc * cost - rs * t;
    const float x = orig0 + d * cosa;
    const float y = orig1 + d * sina;
    const float xi = (x - x0) / dx;
    const float yi = (y - y0) / dy;

    const int xi_int = xi;
    const int yi_int = yi;

    if (t >= -1.0f && t <= 1.0f && xi >= 0.0f && xi_int < Nx-1 && yi >= 0.0f && yi_int < Ny-1) {
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            const float a = 0.5f * order;
            const int start_x = max(0, (int)ceilf(xi - a));
            const int end_x = min(Nx-1, (int)floorf(xi + a));
            const int start_y = max(0, (int)ceilf(yi - a));
            const int end_y = min(Ny-1, (int)floorf(yi + a));
            complex64_t sum = {0.0f, 0.0f};
            for (int i = start_x; i <= end_x; i++) {
                const float wx = lanczos_kernel(xi - i, a);
                const float xk = x0 + dx * i;
                const float xk2 = (xk-orig0)*(xk-orig0);
                complex64_t row_sum = {0.0f, 0.0f};
                for (int j = start_y; j <= end_y; j++) {
                    const float wy = lanczos_kernel(yi - j, a);
                    const float yk = y0 + dy * j;
                    const float dk = sqrtf(xk2 + (yk-orig1)*(yk-orig1));
                    const float dzk = sqrtf(dk*dk + orig2*orig2);
                    float ref_sin, ref_cos;
                    grid_carrier_sincospi(gc, xk, orig0, yk, orig1, orig2, &ref_sin, &ref_cos);
                    const complex64_t ref = {ref_cos, ref_sin};
                    row_sum += wy * ref * img[idbatch * Nx * Ny + i*Ny + j];
                }
                sum += wx * row_sum;
            }
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = sum;
        } else {
            T v = lanczos_interp_2d<T, T>(
                    &img[idbatch * Nx * Ny], Nx, Ny, xi, yi, order);
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = v;
        }
    } else {
        if constexpr (::cuda::std::is_same_v<T, complex64_t>) {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = 0.0f;
        }
    }
}

at::Tensor cart_to_polar_linear_cuda(
          const at::Tensor &img,
          const at::Tensor &origin,
          int64_t nbatch,
          double rotation,
          double fc,
          double x0,
          double y0,
          double dx,
          double dy,
          int64_t Nx,
          int64_t Ny,
          double r0,
          double dr,
          double theta0,
          double dtheta,
          int64_t Nr,
          int64_t Ntheta,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat || img.dtype() == at::kFloat);
	TORCH_CHECK(origin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CUDA);
	at::Tensor origin_contig = origin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nr, Ntheta}, img_contig.options());
	const float* origin_ptr = origin_contig.data_ptr<float>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr * Ntheta;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, -1.0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

	if (img.dtype() == at::kComplexFloat) {
        c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
        c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
        cart_to_polar_kernel_linear<complex64_t>
              <<<block_count, thread_per_block, 0, stream>>>(
                      (const complex64_t*)img_ptr,
                      (complex64_t*)out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      alias_fmod/kPI,
                      gc);
    } else {
        float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        cart_to_polar_kernel_linear<float>
              <<<block_count, thread_per_block, 0, stream>>>(
                      img_ptr,
                      out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      alias_fmod/kPI,
                      gc);
    }
	return out;
}

std::vector<at::Tensor> cart_to_polar_linear_grad_cuda(
          const at::Tensor &grad,
          const at::Tensor &img,
          const at::Tensor &origin,
          int64_t nbatch,
          double rotation,
          double fc,
          double x0,
          double y0,
          double dx,
          double dy,
          int64_t Nx,
          int64_t Ny,
          double r0,
          double dr,
          double theta0,
          double dtheta,
          int64_t Nr,
          int64_t Ntheta,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat);
	TORCH_CHECK(grad.dtype() == at::kComplexFloat);
	TORCH_CHECK(origin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(grad.device().type() == at::DeviceType::CUDA);
	at::Tensor origin_contig = origin.contiguous();
	const float* origin_ptr = origin_contig.data_ptr<float>();
	at::Tensor img_contig = img.contiguous();
	at::Tensor grad_contig = grad.contiguous();
    c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* grad_ptr = grad_contig.data_ptr<c10::complex<float>>();
    at::Tensor img_grad;
    c10::complex<float>* img_grad_ptr = nullptr;
    if (img.requires_grad()) {
        img_grad = torch::zeros_like(img);
        img_grad_ptr = img_grad.data_ptr<c10::complex<float>>();
    } else {
        img_grad = torch::Tensor();
    }

    at::Tensor origin_grad;
	float* origin_grad_ptr = nullptr;
    if (origin.requires_grad()) {
        origin_grad = torch::zeros_like(origin);
        origin_grad_ptr = origin_grad.data_ptr<float>();
    } else {
        origin_grad = torch::Tensor();
    }

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr * Ntheta;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, -1.0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cart_to_polar_kernel_linear_grad
          <<<block_count, thread_per_block, 0, stream>>>(
                  (const complex64_t*)img_ptr,
                  origin_ptr,
                  rotation,
                  ref_phase,
                  x0,
                  dx,
                  y0,
                  dy,
                  Nx,
                  Ny,
                  r0,
                  dr,
                  theta0,
                  dtheta,
                  Nr,
                  Ntheta,
                  alias_fmod/kPI,
                  (const complex64_t*)grad_ptr,
                  (complex64_t*)img_grad_ptr,
                  origin_grad_ptr,
                      gc);
    std::vector<at::Tensor> ret;
    ret.push_back(img_grad);
    ret.push_back(origin_grad);
	return ret;
}

at::Tensor cart_to_polar_lanczos_cuda(
          const at::Tensor &img,
          const at::Tensor &origin,
          int64_t nbatch,
          double rotation,
          double fc,
          double x0,
          double y0,
          double dx,
          double dy,
          int64_t Nx,
          int64_t Ny,
          double r0,
          double dr,
          double theta0,
          double dtheta,
          int64_t Nr,
          int64_t Ntheta,
          double alias_fmod,
          int64_t order) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat || img.dtype() == at::kFloat);
	TORCH_CHECK(origin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CUDA);
	at::Tensor origin_contig = origin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nr, Ntheta}, img_contig.options());
	const float* origin_ptr = origin_contig.data_ptr<float>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr * Ntheta;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, -1.0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

	if (img.dtype() == at::kComplexFloat) {
        c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
        c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
        cart_to_polar_kernel_lanczos<complex64_t>
              <<<block_count, thread_per_block, 0, stream>>>(
                      (const complex64_t*)img_ptr,
                      (complex64_t*)out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      alias_fmod/kPI,
                      order,
                      gc);
    } else {
        float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        cart_to_polar_kernel_lanczos<float>
              <<<block_count, thread_per_block, 0, stream>>>(
                      img_ptr,
                      out_ptr,
                      origin_ptr,
                      rotation,
                      ref_phase,
                      x0,
                      dx,
                      y0,
                      dy,
                      Nx,
                      Ny,
                      r0,
                      dr,
                      theta0,
                      dtheta,
                      Nr,
                      Ntheta,
                      alias_fmod/kPI,
                      order,
                      gc);
    }
	return out;
}

at::Tensor polar_interp_linear_cuda(
          const at::Tensor &img,
          const at::Tensor &dorigin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr0,
          double theta0,
          double dtheta0,
          int64_t Nr0,
          int64_t Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat);
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nr1, Ntheta1}, img_contig.options());
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    polar_interp_kernel_linear
          <<<block_count, thread_per_block, 0, stream>>>(
                  (const complex64_t*)img_ptr,
                  (complex64_t*)out_ptr,
                  dorigin_ptr,
                  rotation,
                  ref_phase,
                  r0,
                  dr0,
                  theta0,
                  dtheta0,
                  Nr0,
                  Ntheta0,
                  r1,
                  dr1,
                  theta1,
                  dtheta1,
                  Nr1,
                  Ntheta1,
                  z1,
                  alias_fmod/kPI
                  );
	return out;
}

// Bilinear DEM lookup on the merge output grid, edge-clamped. The DEM shares
// the output grid extent so the pixel index maps to the DEM index by a
// constant ratio. Guard band pixels |theta| > 1 get the DEM edge value (the
// same convention as the backprojection kernel).
static __device__ __forceinline__ float ffbp_merge2_dem_z(const float *dem,
        int idr, int idtheta, float dem_r_scale, float dem_theta_scale,
        int dem_nr, int dem_ntheta) {
    const float fr = idr * dem_r_scale;
    const float ft = idtheta * dem_theta_scale;
    const int ir0 = min((int)fr, dem_nr - 1);
    const int ir1 = min(ir0 + 1, dem_nr - 1);
    const int it0 = min((int)ft, dem_ntheta - 1);
    const int it1 = min(it0 + 1, dem_ntheta - 1);
    const float wr = fr - ir0;
    const float wt = ft - it0;
    const float z00 = __ldg(&dem[ir0 * dem_ntheta + it0]);
    const float z01 = __ldg(&dem[ir0 * dem_ntheta + it1]);
    const float z10 = __ldg(&dem[ir1 * dem_ntheta + it0]);
    const float z11 = __ldg(&dem[ir1 * dem_ntheta + it1]);
    const float za = fmaf(wt, z01 - z00, z00);
    const float zb = fmaf(wt, z11 - z10, z10);
    return fmaf(wr, zb - za, za);
}

__global__ void ffbp_merge2_kernel_lanczos(const complex64_t *img0, const complex64_t *img1,
        complex64_t *out, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, int order, int alias, float alias_fmod,
        const float *dem, float dem_r_scale, float dem_theta_scale, int dem_nr, int dem_ntheta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float d = r1 + dr1 * idr;
    const float t = theta1 + dtheta1 * idtheta;
    // Guard band pixels |t| > 1 hold the smooth continuation of the azimuth
    // signal past the fold: clamp the cosine to zero and keep the d^2 term
    // of rp (the same continuation the backprojection kernel produces).
    const float sint = t;
    const float cost = sqrtf(fmaxf(0.0f, 1.0f - t*t));
    // With a DEM the pixel sits at height zp: both carriers reference the 3D
    // distance from the origins to the pixel so the topographic phase cancels
    // through the merge. zp = 0 reproduces the flat-earth carriers exactly.
    float zp = 0.0f;
    if (dem != nullptr) {
        zp = ffbp_merge2_dem_z(dem, idr, idtheta, dem_r_scale,
                               dem_theta_scale, dem_nr, dem_ntheta);
    }
    const float z1p = z1 - zp;
    const float dz = sqrtf(z1p*z1p + d*d);

    complex64_t pixel{};

    for (int id=0; id < 2; id++) {
        const complex64_t *img = id == 0 ? img0 : img1;
        const float dorig0 = dorigin[id * 3 + 0];
        const float dorig1 = dorigin[id * 3 + 1];
        const float rp2 = d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint);
        const float rp = sqrtf(fmaxf(rp2, 0.0f));
        // tp = y'/rp instead of sin(atan(y'/x')): identical inside |t| <= 1
        // (there rp^2 = x'^2 + y'^2), but it continues past |tp| = 1 and so
        // indexes into the source grid guard band where the continued
        // samples live; the atan form folds back to |tp| <= 1.
        const float tp = (d*sint + dorig1) / rp;

        const float dri = (rp - r0[id]) / dr[id];
        const float dti = (tp - theta0[id]) / dtheta[id];

        if (dri >= 0 && dri < Nr[id]-1 && dti >= 0 && dti < Ntheta[id]-1) {
            complex64_t v = lanczos_interp_2d<complex64_t, complex64_t>(
                    img, Nr[id], Ntheta[id], dri, dti, order);

            float ref_sin, ref_cos;
            const float z0 = z1 + dorigin[id * 3 + 2] - zp;
            const float rpz = sqrtf(z0*z0 + rp*rp);
            sincospif(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1p, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            pixel += v * ref;
        }
    }
    if (alias) {
        float ref_sin, ref_cos;
        if (alias == 2) {
            alias_fmod = 0.0f;
        }
        if (alias == 3) {
            ref_phase = 0.0f;
        }
        sincospif(ref_phase * dz - alias_fmod*idr, &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        pixel *= ref;
    }
    out[idr*Ntheta1 + idtheta] = pixel;
}


// The subaperture image's local range spectrum at a lookup is shifted from
// the dealias-reference baseband by the aperture average of d(R_sweep)/dr
// minus d(R_origin)/dr. To second order in the sweep along-track offsets y
// (m2 = variance of y about the subaperture origin, meters^2):
//   nu = 2k * f''(0) * m2/2 * dr_child   [rad per range sample]
//   f''(0) = -(rp/rpz^3) * (1 + tp^2 * (2 - 3 rp^2/rpz^2))
// Negligible at far range, but at the top merges with |dy| ~ rp it walks
// the spectrum out of the interpolator's assumed band; the interpolation
// taps are demodulated by nu to recenter it.
static __device__ __forceinline__ float ffbp_merge2_range_fmod(
        float m2, float rp, float tp, float rpz, float ref_phase, float dr_c) {
    if (m2 == 0.0f) {
        return 0.0f;
    }
    const float rpz2 = rpz * rpz;
    const float fpp = -(rp / (rpz2 * rpz)) *
        (1.0f + tp * tp * (2.0f - 3.0f * rp * rp / rpz2));
    return kPI * ref_phase * 0.5f * m2 * fpp * dr_c;
}

__global__ void ffbp_merge2_kernel_knab(const complex64_t *img0, const complex64_t *img1,
        complex64_t *out, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, float m2_0, float m2_1,
        int order, float knab_v, int alias, float alias_fmod,
        const float *dem, float dem_r_scale, float dem_theta_scale, int dem_nr, int dem_ntheta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float d = r1 + dr1 * idr;
    const float t = theta1 + dtheta1 * idtheta;
    // Guard band pixels |t| > 1 hold the smooth continuation of the azimuth
    // signal past the fold: clamp the cosine to zero and keep the d^2 term
    // of rp (the same continuation the backprojection kernel produces).
    const float sint = t;
    const float cost = sqrtf(fmaxf(0.0f, 1.0f - t*t));
    // With a DEM the pixel sits at height zp: both carriers reference the 3D
    // distance from the origins to the pixel so the topographic phase cancels
    // through the merge. zp = 0 reproduces the flat-earth carriers exactly.
    float zp = 0.0f;
    if (dem != nullptr) {
        zp = ffbp_merge2_dem_z(dem, idr, idtheta, dem_r_scale,
                               dem_theta_scale, dem_nr, dem_ntheta);
    }
    const float z1p = z1 - zp;
    const float dz = sqrtf(z1p*z1p + d*d);

    complex64_t pixel{};
    const float knab_norm = knab_kernel_norm(order, knab_v);

    for (int id=0; id < 2; id++) {
        const complex64_t *img = id == 0 ? img0 : img1;
        const float dorig0 = dorigin[id * 3 + 0];
        const float dorig1 = dorigin[id * 3 + 1];
        const float rp2 = d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint);
        const float rp = sqrtf(fmaxf(rp2, 0.0f));
        // tp = y'/rp instead of sin(atan(y'/x')): identical inside |t| <= 1
        // (there rp^2 = x'^2 + y'^2), but it continues past |tp| = 1 and so
        // indexes into the source grid guard band where the continued
        // samples live; the atan form folds back to |tp| <= 1.
        const float tp = (d*sint + dorig1) / rp;

        const float dri = (rp - r0[id]) / dr[id];
        const float dti = (tp - theta0[id]) / dtheta[id];

        if (dri >= 0 && dri < Nr[id]-1 && dti >= 0 && dti < Ntheta[id]-1) {
            const float z0 = z1 + dorigin[id * 3 + 2] - zp;
            const float rpz = sqrtf(z0*z0 + rp*rp);
            const float nu = ffbp_merge2_range_fmod(
                    id == 0 ? m2_0 : m2_1, rp, tp, rpz, ref_phase, dr[id]);
            complex64_t v = knab_interp_2d_fmod<complex64_t, complex64_t>(
                    img, Nr[id], Ntheta[id], dri, dti, order, knab_v, knab_norm, nu);

            float ref_sin, ref_cos;
            sincospif(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1p, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            pixel += v * ref;
        }
    }
    if (alias) {
        float ref_sin, ref_cos;
        if (alias == 2) {
            alias_fmod = 0.0f;
        }
        if (alias == 3) {
            ref_phase = 0.0f;
        }
        sincospif(ref_phase * dz - alias_fmod*idr, &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        pixel *= ref;
    }
    out[idr*Ntheta1 + idtheta] = pixel;
}


// Single output store of the poly merge kernels with dtype conversion: the
// fp32-computed pixel is written as complex64 or complex32 (half). A runtime
// branch is enough here, it runs once per thread, unlike the per-tap input
// loads whose dtype is a template parameter.
static __device__ __forceinline__ void ffbp_merge2_store(void *out, int idx,
        int out_half, complex64_t v) {
    if (out_half) {
        ((__half2*)out)[idx] = __floats2half2_rn(v.real(), v.imag());
    } else {
        ((complex64_t*)out)[idx] = v;
    }
}

// FFBP merge kernel using polynomial approximation for interpolation kernel
// Uses constant memory d_poly_coefs for polynomial coefficients
// Tin is the input image storage type (complex64_t or complex32_t); the
// interpolation converts taps to fp32 on load, so compute stays fp32.
template<int N_COEFS, class Tin>
__global__ void ffbp_merge2_kernel_poly(const Tin *img0, const Tin *img1,
        void *out_v, int out_half, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, float m2_0, float m2_1,
        int order, int alias, float alias_fmod,
        const float *dem, float dem_r_scale, float dem_theta_scale, int dem_nr, int dem_ntheta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float d = r1 + dr1 * idr;
    const float t = theta1 + dtheta1 * idtheta;
    // Guard band pixels |t| > 1 hold the smooth continuation of the azimuth
    // signal past the fold: clamp the cosine to zero and keep the d^2 term
    // of rp (the same continuation the backprojection kernel produces).
    const float sint = t;
    const float cost = sqrtf(fmaxf(0.0f, 1.0f - t*t));
    // With a DEM the pixel sits at height zp: both carriers reference the 3D
    // distance from the origins to the pixel so the topographic phase cancels
    // through the merge. zp = 0 reproduces the flat-earth carriers exactly.
    float zp = 0.0f;
    if (dem != nullptr) {
        zp = ffbp_merge2_dem_z(dem, idr, idtheta, dem_r_scale,
                               dem_theta_scale, dem_nr, dem_ntheta);
    }
    const float z1p = z1 - zp;
    const float dz = sqrtf(z1p*z1p + d*d);

    complex64_t pixel{};

    for (int id=0; id < 2; id++) {
        const Tin *img = id == 0 ? img0 : img1;
        const float dorig0 = dorigin[id * 3 + 0];
        const float dorig1 = dorigin[id * 3 + 1];
        const float rp2 = d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint);
        const float rp = sqrtf(fmaxf(rp2, 0.0f));
        // tp = y'/rp instead of sin(atan(y'/x')): identical inside |t| <= 1
        // (there rp^2 = x'^2 + y'^2), but it continues past |tp| = 1 and so
        // indexes into the source grid guard band where the continued
        // samples live; the atan form folds back to |tp| <= 1.
        const float tp = (d*sint + dorig1) / rp;

        const float dri = (rp - r0[id]) / dr[id];
        const float dti = (tp - theta0[id]) / dtheta[id];

        if (dri >= 0 && dri < Nr[id]-1 && dti >= 0 && dti < Ntheta[id]-1) {
            const float z0 = z1 + dorigin[id * 3 + 2] - zp;
            const float rpz = sqrtf(z0*z0 + rp*rp);
            const float nu = ffbp_merge2_range_fmod(
                    id == 0 ? m2_0 : m2_1, rp, tp, rpz, ref_phase, dr[id]);
            complex64_t v = interp_2d_poly_fmod<complex64_t, Tin, N_COEFS>(
                    img, Nr[id], Ntheta[id], dri, dti, order, nu);

            float ref_sin, ref_cos;
            sincospif(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1p, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            pixel += v * ref;
        }
    }
    if (alias) {
        float ref_sin, ref_cos;
        if (alias == 2) {
            alias_fmod = 0.0f;
        }
        if (alias == 3) {
            ref_phase = 0.0f;
        }
        sincospif(ref_phase * dz - alias_fmod*idr, &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        pixel *= ref;
    }
    ffbp_merge2_store(out_v, idr*Ntheta1 + idtheta, out_half, pixel);
}


// FFBP merge kernel with antenna pattern weighting using both W1 and W2 maps
// Weight maps contain W1 (sum of gains) and W2 (sum of squared gains) from each subaperture
// Input images are unnormalized accumulation A (backprojection called with normalize=False)
// Merge formula:
//   A_total = A0 + A1 (sum unnormalized accumulations)
//   merged = A_total * (W1_total / W2_total) (normalize only at final output)
// Output weight maps can be decimated to save VRAM (write every D-th pixel)
template<int N_COEFS, class Tin>
__global__ void ffbp_merge2_kernel_poly_weighted(
        const Tin *img0, const Tin *img1,
        void *out_v, int out_half,
        float *w1_out,  // Output W1 map (sum of w1 contributions), can be null
        float *w2_out,  // Output W2 map (sum of w2 contributions), can be null
        const float *dorigin,
        float ref_phase,
        const float *r0, const float *dr, const float *theta0, const float *dtheta,
        const int *Nr, const int *Ntheta,
        float r1, float dr1, float theta1, float dtheta1, int Nr1, int Ntheta1,
        float z1, float m2_0, float m2_1, int order, int alias, float alias_fmod,
        // Weight map parameters for img0
        const float *w1_map0, const float *w2_map0,
        float w_r0_0, float w_dr0, float w_theta0_0, float w_dtheta0,
        int w_nr0, int w_ntheta0,
        // Weight map parameters for img1
        const float *w1_map1, const float *w2_map1,
        float w_r0_1, float w_dr1, float w_theta0_1, float w_dtheta1,
        int w_nr1, int w_ntheta1,
        // Output weight map decimation (1 = no decimation, 4 = write every 4th pixel)
        int output_weight_decimation,
        const float *dem, float dem_r_scale, float dem_theta_scale, int dem_nr, int dem_ntheta) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float d = r1 + dr1 * idr;
    const float t = theta1 + dtheta1 * idtheta;

    // Compute decimated output weight map dimensions and check if this pixel should write
    const int dec = output_weight_decimation;
    const int out_ntheta_dec = (Ntheta1 + dec - 1) / dec;
    const bool should_write_weight = (w1_out != nullptr) &&
                                     (idr % dec == 0) && (idtheta % dec == 0);
    const int w_out_idx = should_write_weight ?
                          (idr / dec) * out_ntheta_dec + (idtheta / dec) : 0;

    // Guard band pixels |t| > 1 hold the smooth continuation of the azimuth
    // signal past the fold: clamp the cosine to zero and keep the d^2 term
    // of rp (the same continuation the backprojection kernel produces).
    const float sint = t;
    const float cost = sqrtf(fmaxf(0.0f, fmaf(-t, t, 1.0f)));
    // With a DEM the pixel sits at height zp: both carriers reference the 3D
    // distance from the origins to the pixel so the topographic phase cancels
    // through the merge. zp = 0 reproduces the flat-earth carriers exactly.
    float zp = 0.0f;
    if (dem != nullptr) {
        zp = ffbp_merge2_dem_z(dem, idr, idtheta, dem_r_scale,
                               dem_theta_scale, dem_nr, dem_ntheta);
    }
    const float dz = hypotf(z1 - zp, d);

    // Accumulate unnormalized A values and total W1, W2
    complex64_t A_total{};
    float W1_total = 0.0f;
    float W2_total = 0.0f;

    // Weight map pointers and parameters as arrays for loop
    const float *w1_maps[2] = {w1_map0, w1_map1};
    const float *w2_maps[2] = {w2_map0, w2_map1};
    const float w_r0[2] = {w_r0_0, w_r0_1};
    const float w_dr[2] = {w_dr0, w_dr1};
    const float w_theta0[2] = {w_theta0_0, w_theta0_1};
    const float w_dtheta[2] = {w_dtheta0, w_dtheta1};
    const int w_nr[2] = {w_nr0, w_nr1};
    const int w_ntheta[2] = {w_ntheta0, w_ntheta1};

    #pragma unroll
    for (int id=0; id < 2; id++) {
        const Tin *img = id == 0 ? img0 : img1;
        const float dorig0 = __ldg(&dorigin[id * 3 + 0]);
        const float dorig1 = __ldg(&dorigin[id * 3 + 1]);
        const float dorig2 = __ldg(&dorigin[id * 3 + 2]);

        const float rp2 = d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint);
        const float rp = sqrtf(fmaxf(rp2, 0.0f));
        // tp = y'/rp instead of sin(atan(y'/x')): identical inside |t| <= 1
        // (there rp^2 = x'^2 + y'^2), but it continues past |tp| = 1 and so
        // indexes into the source grid guard band where the continued
        // samples live; the atan form folds back to |tp| <= 1.
        const float tp = (d*sint + dorig1) / rp;

        const float r0_val = __ldg(&r0[id]);
        const float dr_val = __ldg(&dr[id]);
        const float theta0_val = __ldg(&theta0[id]);
        const float dtheta_val = __ldg(&dtheta[id]);
        const int Nr_val = __ldg(&Nr[id]);
        const int Ntheta_val = __ldg(&Ntheta[id]);

        const float dri = (rp - r0_val) / dr_val;
        const float dti = (tp - theta0_val) / dtheta_val;

        if (dri >= 0 && dri < Nr_val-1 && dti >= 0 && dti < Ntheta_val-1) {
            const float z0 = z1 + dorig2 - zp;
            const float rpz = hypotf(z0, rp);
            const float nu = ffbp_merge2_range_fmod(
                    id == 0 ? m2_0 : m2_1, rp, tp, rpz, ref_phase, dr_val);
            complex64_t v = interp_2d_poly_fmod<complex64_t, Tin, N_COEFS>(
                    img, Nr_val, Ntheta_val, dri, dti, order, nu);

            float ref_sin, ref_cos;
            const float phase_angle = fmaf(ref_phase, carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1 - zp, rpz, dz), -alias_fmod * (dri - idr)) * M_PI;
            __sincosf(phase_angle, &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};

            // Interpolate W1 and W2 from weight maps (using same rp, tp coordinates)
            // Weight maps are in the subaperture's local coordinate system
            float w1 = 0.0f;
            float w2 = 0.0f;
            if (w1_maps[id] != nullptr && w2_maps[id] != nullptr) {
                const float w_ri = (rp - w_r0[id]) / w_dr[id];
                const float w_ti = (tp - w_theta0[id]) / w_dtheta[id];

                // Clamp coordinates to valid range to avoid edge artifacts
                const int w_ri_int = max(0, min((int)w_ri, w_nr[id] - 2));
                const int w_ti_int = max(0, min((int)w_ti, w_ntheta[id] - 2));
                const float w_ri_frac = fmaxf(0.0f, fminf(w_ri - (float)w_ri_int, 1.0f));
                const float w_ti_frac = fmaxf(0.0f, fminf(w_ti - (float)w_ti_int, 1.0f));

                w1 = interp2d<float>(w1_maps[id], w_nr[id], w_ntheta[id],
                                     w_ri_int, w_ri_frac, w_ti_int, w_ti_frac);
                w2 = interp2d<float>(w2_maps[id], w_nr[id], w_ntheta[id],
                                     w_ri_int, w_ri_frac, w_ti_int, w_ti_frac);
            }

            if (w1 > 0.0f && w2 > 0.0f) {
                // v is already unnormalized A (backprojection called with normalize=False)
                // Simply accumulate A and the weights
                A_total += v * ref;
                W1_total += w1;
                W2_total += w2;
            } else if (w1_maps[id] == nullptr) {
                // Only add unweighted if no weight map is provided at all
                A_total += v * ref;
            }
            // If weight map exists but weights are zero/invalid, skip this contribution
        }
    }

    // Apply normalization only at final merge (when not outputting weight maps)
    // For intermediate merges, keep unnormalized A_total for next level
    complex64_t pixel = A_total;
    if (w1_out == nullptr && W2_total > 0.0f) {
        // Final merge: apply W1/W2 normalization
        pixel = A_total * (W1_total / W2_total);
    }

    if (alias) {
        float ref_sin, ref_cos;
        float af = alias_fmod;
        float rp = ref_phase;
        if (alias == 2) {
            af = 0.0f;
        }
        if (alias == 3) {
            rp = 0.0f;
        }
        const float alias_angle = fmaf(rp, dz, -af * idr) * M_PI;
        __sincosf(alias_angle, &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        pixel *= ref;
    }
    ffbp_merge2_store(out_v, idr*Ntheta1 + idtheta, out_half, pixel);

    // Write decimated weight maps (only every D-th pixel in both dimensions)
    if (should_write_weight) {
        w1_out[w_out_idx] = W1_total;
        w2_out[w_out_idx] = W2_total;
    }
}


std::vector<at::Tensor> polar_interp_linear_grad_cuda(
          const at::Tensor &grad,
          const at::Tensor &img,
          const at::Tensor &dorigin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr0,
          double theta0,
          double dtheta0,
          int64_t Nr0,
          int64_t Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat);
	TORCH_CHECK(grad.dtype() == at::kComplexFloat);
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(grad.device().type() == at::DeviceType::CUDA);
	at::Tensor dorigin_contig = dorigin.contiguous();
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
	at::Tensor img_contig = img.contiguous();
	at::Tensor grad_contig = grad.contiguous();
    c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* grad_ptr = grad_contig.data_ptr<c10::complex<float>>();
    at::Tensor img_grad;
    c10::complex<float>* img_grad_ptr = nullptr;
    if (img.requires_grad()) {
        img_grad = torch::zeros_like(img);
        img_grad_ptr = img_grad.data_ptr<c10::complex<float>>();
    } else {
        img_grad = torch::Tensor();
    }

    at::Tensor dorigin_grad;
	float* dorigin_grad_ptr = nullptr;
    if (dorigin.requires_grad()) {
        dorigin_grad = torch::zeros_like(dorigin);
        dorigin_grad_ptr = dorigin_grad.data_ptr<float>();
    } else {
        dorigin_grad = torch::Tensor();
    }

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;

    polar_interp_kernel_linear_grad
          <<<block_count, thread_per_block>>>(
                  (const complex64_t*)img_ptr,
                  dorigin_ptr,
                  rotation,
                  ref_phase,
                  r0,
                  dr0,
                  theta0,
                  dtheta0,
                  Nr0,
                  Ntheta0,
                  r1,
                  dr1,
                  theta1,
                  dtheta1,
                  Nr1,
                  Ntheta1,
                  z1,
                  (complex64_t*)grad_ptr,
                  (complex64_t*)img_grad_ptr,
                  dorigin_grad_ptr,
                  alias_fmod/kPI
                  );
    std::vector<at::Tensor> ret;
    ret.push_back(img_grad);
    ret.push_back(dorigin_grad);
	return ret;
}

at::Tensor polar_interp_lanczos_cuda(
          const at::Tensor &img,
          const at::Tensor &dorigin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr0,
          double theta0,
          double dtheta0,
          int64_t Nr0,
          int64_t Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          int64_t order,
          double alias_fmod) {
	TORCH_CHECK(img.dtype() == at::kComplexFloat);
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nr1, Ntheta1}, img_contig.options());
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    c10::complex<float>* img_ptr = img_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, static_cast<unsigned int>(nbatch), 1};

    const float ref_phase = 4.0f * fc / kC0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    polar_interp_kernel_lanczos
          <<<block_count, thread_per_block, 0, stream>>>(
                  (const complex64_t*)img_ptr,
                  (complex64_t*)out_ptr,
                  dorigin_ptr,
                  rotation,
                  ref_phase,
                  r0,
                  dr0,
                  theta0,
                  dtheta0,
                  Nr0,
                  Ntheta0,
                  r1,
                  dr1,
                  theta1,
                  dtheta1,
                  Nr1,
                  Ntheta1,
                  z1,
                  order,
                  alias_fmod/kPI
                  );
	return out;
}

at::Tensor ffbp_merge2_lanczos_cuda(
          const at::Tensor &img0,
          const at::Tensor &img1,
          const at::Tensor &dorigin,
          double fc,
          const at::Tensor &r0,
          const at::Tensor &dr0,
          const at::Tensor &theta0,
          const at::Tensor &dtheta0,
          const at::Tensor &Nr0,
          const at::Tensor &Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          int64_t order,
          int64_t alias,
          double alias_fmod,
          const at::Tensor &dem) {
	TORCH_CHECK(img0.dtype() == at::kComplexFloat);
	TORCH_CHECK(img1.dtype() == at::kComplexFloat);
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_CHECK(r0.dtype() == at::kFloat);
	TORCH_CHECK(dr0.dtype() == at::kFloat);
	TORCH_CHECK(theta0.dtype() == at::kFloat);
	TORCH_CHECK(dtheta0.dtype() == at::kFloat);
	TORCH_CHECK(Nr0.dtype() == at::kInt);
	TORCH_CHECK(Ntheta0.dtype() == at::kInt);
	TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(img1.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(r0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(theta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dtheta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Nr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Ntheta0.device().type() == at::DeviceType::CUDA);
	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img0_contig = img0.contiguous();
	at::Tensor img1_contig = img1.contiguous();
	at::Tensor r0_contig = r0.contiguous();
	at::Tensor dr0_contig = dr0.contiguous();
	at::Tensor theta0_contig = theta0.contiguous();
	at::Tensor dtheta0_contig = dtheta0.contiguous();
	at::Tensor Nr0_contig = Nr0.contiguous();
	at::Tensor Ntheta0_contig = Ntheta0.contiguous();
	at::Tensor out = torch::empty({Nr1, Ntheta1}, img0_contig.options());
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    c10::complex<float>* img0_ptr = img0_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* img1_ptr = img1_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, 1, 1};

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CUDA);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    ffbp_merge2_kernel_lanczos
          <<<block_count, thread_per_block, 0, stream>>>(
                  (const complex64_t*)img0_ptr,
                  (const complex64_t*)img1_ptr,
                  (complex64_t*)out_ptr,
                  dorigin_ptr,
                  ref_phase,
                  r0_ptr,
                  dr0_ptr,
                  theta0_ptr,
                  dtheta0_ptr,
                  Nr0_ptr,
                  Ntheta0_ptr,
                  r1,
                  dr1,
                  theta1,
                  dtheta1,
                  Nr1,
                  Ntheta1,
                  z1,
                  order,
                  alias,
                  alias_fmod/kPI,
                  dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta
                  );
	return out;
}

at::Tensor ffbp_merge2_knab_cuda(
          const at::Tensor &img0,
          const at::Tensor &img1,
          const at::Tensor &dorigin,
          double fc,
          const at::Tensor &r0,
          const at::Tensor &dr0,
          const at::Tensor &theta0,
          const at::Tensor &dtheta0,
          const at::Tensor &Nr0,
          const at::Tensor &Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          int64_t order,
          double oversample,
          int64_t alias,
          double alias_fmod,
          const at::Tensor &dem,
          double m2_0,
          double m2_1) {
	TORCH_CHECK(img0.dtype() == at::kComplexFloat);
	TORCH_CHECK(img1.dtype() == at::kComplexFloat);
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_CHECK(r0.dtype() == at::kFloat);
	TORCH_CHECK(dr0.dtype() == at::kFloat);
	TORCH_CHECK(theta0.dtype() == at::kFloat);
	TORCH_CHECK(dtheta0.dtype() == at::kFloat);
	TORCH_CHECK(Nr0.dtype() == at::kInt);
	TORCH_CHECK(Ntheta0.dtype() == at::kInt);
	TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(img1.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(r0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(theta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dtheta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Nr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Ntheta0.device().type() == at::DeviceType::CUDA);
	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img0_contig = img0.contiguous();
	at::Tensor img1_contig = img1.contiguous();
	at::Tensor r0_contig = r0.contiguous();
	at::Tensor dr0_contig = dr0.contiguous();
	at::Tensor theta0_contig = theta0.contiguous();
	at::Tensor dtheta0_contig = dtheta0.contiguous();
	at::Tensor Nr0_contig = Nr0.contiguous();
	at::Tensor Ntheta0_contig = Ntheta0.contiguous();
	at::Tensor out = torch::empty({Nr1, Ntheta1}, img0_contig.options());
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    c10::complex<float>* img0_ptr = img0_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* img1_ptr = img1_contig.data_ptr<c10::complex<float>>();
    c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, 1, 1};

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CUDA);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }

    const float v = 1.0f - 1.0f / oversample;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    ffbp_merge2_kernel_knab
          <<<block_count, thread_per_block, 0, stream>>>(
                  (const complex64_t*)img0_ptr,
                  (const complex64_t*)img1_ptr,
                  (complex64_t*)out_ptr,
                  dorigin_ptr,
                  ref_phase,
                  r0_ptr,
                  dr0_ptr,
                  theta0_ptr,
                  dtheta0_ptr,
                  Nr0_ptr,
                  Ntheta0_ptr,
                  r1,
                  dr1,
                  theta1,
                  dtheta1,
                  Nr1,
                  Ntheta1,
                  z1,
                  (float)m2_0,
                  (float)m2_1,
                  order,
                  v,
                  alias,
                  alias_fmod/kPI,
                  dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta
                  );
	return out;
}

at::Tensor ffbp_merge2_poly_cuda(
          const at::Tensor &img0,
          const at::Tensor &img1,
          const at::Tensor &dorigin,
          double fc,
          const at::Tensor &r0,
          const at::Tensor &dr0,
          const at::Tensor &theta0,
          const at::Tensor &dtheta0,
          const at::Tensor &Nr0,
          const at::Tensor &Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          int64_t order,
          const at::Tensor &poly_coefs,
          int64_t alias,
          double alias_fmod,
          const at::Tensor &dem,
          double m2_0,
          double m2_1,
          std::optional<at::ScalarType> out_dtype) {
	TORCH_CHECK(img0.scalar_type() == at::kComplexFloat
		|| img0.scalar_type() == at::kComplexHalf,
		"ffbp_merge2_poly: img dtype must be complex64 or complex32");
	TORCH_CHECK(img1.scalar_type() == img0.scalar_type(),
		"ffbp_merge2_poly: img0 and img1 dtypes must match");
	const at::ScalarType out_st = out_dtype.value_or(img0.scalar_type());
	TORCH_CHECK(out_st == at::kComplexFloat || out_st == at::kComplexHalf,
		"ffbp_merge2_poly: out_dtype must be complex64 or complex32");
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_CHECK(r0.dtype() == at::kFloat);
	TORCH_CHECK(dr0.dtype() == at::kFloat);
	TORCH_CHECK(theta0.dtype() == at::kFloat);
	TORCH_CHECK(dtheta0.dtype() == at::kFloat);
	TORCH_CHECK(Nr0.dtype() == at::kInt);
	TORCH_CHECK(Ntheta0.dtype() == at::kInt);
	TORCH_CHECK(poly_coefs.dtype() == at::kFloat);
	TORCH_CHECK(order >= 2 && order <= 8,
		"ffbp_merge2_poly requires order in [2, 8], got ", order);
	// n_coefs is the number of polynomial coefficients (c1..cn, excluding implicit c0=1)
	int64_t n_coefs = poly_coefs.size(0);
	TORCH_CHECK(n_coefs <= POLY_COEF_MAX,
		"ffbp_merge2_poly: poly_coefs has ", n_coefs, " coefficients, max is ", POLY_COEF_MAX);
	TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(img1.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(r0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(theta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dtheta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Nr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Ntheta0.device().type() == at::DeviceType::CUDA);
	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img0_contig = img0.contiguous();
	at::Tensor img1_contig = img1.contiguous();
	at::Tensor r0_contig = r0.contiguous();
	at::Tensor dr0_contig = dr0.contiguous();
	at::Tensor theta0_contig = theta0.contiguous();
	at::Tensor dtheta0_contig = dtheta0.contiguous();
	at::Tensor Nr0_contig = Nr0.contiguous();
	at::Tensor Ntheta0_contig = Ntheta0.contiguous();
	at::Tensor out = torch::empty({Nr1, Ntheta1},
		img0_contig.options().dtype(out_st));
	const int out_half = out_st == at::kComplexHalf ? 1 : 0;
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    const void* img0_vptr = img0_contig.data_ptr();
    const void* img1_vptr = img1_contig.data_ptr();
    void* out_vptr = out.data_ptr();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

    // Copy polynomial coefficients to constant memory
    // poly_coefs contains [c1, c2, ..., cn] (n_coefs total, excluding implicit c0=1)
    at::Tensor poly_coefs_cpu = poly_coefs.contiguous().cpu();
    cudaMemcpyToSymbol(d_poly_coefs, poly_coefs_cpu.data_ptr<float>(),
                       n_coefs * sizeof(float), 0, cudaMemcpyHostToDevice);

	dim3 thread_per_block = {256, 1};
	// Up-rounding division.
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, 1, 1};

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CUDA);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Dispatch to template-specialized kernel based on n_coefs and the input
    // image storage type. The output dtype is a runtime kernel argument
    // (single store per thread), so it does not multiply the instantiations.
    #define LAUNCH_KERNEL(N, TIN) \
        ffbp_merge2_kernel_poly<N, TIN><<<block_count, thread_per_block, 0, stream>>>( \
            (const TIN*)img0_vptr, (const TIN*)img1_vptr, \
            out_vptr, out_half, dorigin_ptr, ref_phase, \
            r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr, \
            r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1, \
            (float)m2_0, (float)m2_1, order, alias, alias_fmod/kPI, \
            dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta)

    #define DISPATCH_NCOEFS(TIN) \
    switch (n_coefs) { \
        case 4: LAUNCH_KERNEL(4, TIN); break; \
        case 5: LAUNCH_KERNEL(5, TIN); break; \
        case 6: LAUNCH_KERNEL(6, TIN); break; \
        case 7: LAUNCH_KERNEL(7, TIN); break; \
        case 8: LAUNCH_KERNEL(8, TIN); break; \
        case 9: LAUNCH_KERNEL(9, TIN); break; \
        case 10: LAUNCH_KERNEL(10, TIN); break; \
        case 11: LAUNCH_KERNEL(11, TIN); break; \
        case 12: LAUNCH_KERNEL(12, TIN); break; \
        case 13: LAUNCH_KERNEL(13, TIN); break; \
        case 14: LAUNCH_KERNEL(14, TIN); break; \
        default: \
            TORCH_CHECK(false, "ffbp_merge2_poly: n_coefs must be 4-14, got ", n_coefs); \
    }

    if (img0.scalar_type() == at::kComplexFloat) {
        DISPATCH_NCOEFS(complex64_t);
    } else {
        DISPATCH_NCOEFS(complex32_t);
    }
    #undef DISPATCH_NCOEFS
    #undef LAUNCH_KERNEL

	return out;
}

std::vector<at::Tensor> ffbp_merge2_poly_weighted_cuda(
          const at::Tensor &img0,
          const at::Tensor &img1,
          const at::Tensor &dorigin,
          double fc,
          const at::Tensor &r0,
          const at::Tensor &dr0,
          const at::Tensor &theta0,
          const at::Tensor &dtheta0,
          const at::Tensor &Nr0,
          const at::Tensor &Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double z1,
          int64_t order,
          const at::Tensor &poly_coefs,
          int64_t alias,
          double alias_fmod,
          // Weight maps for img0 (W1 and W2)
          const at::Tensor &w1_map0,
          const at::Tensor &w2_map0,
          double w_r0_0, double w_dr0, double w_theta0_0, double w_dtheta0,
          int64_t w_nr0, int64_t w_ntheta0,
          // Weight maps for img1 (W1 and W2)
          const at::Tensor &w1_map1,
          const at::Tensor &w2_map1,
          double w_r0_1, double w_dr1, double w_theta0_1, double w_dtheta1,
          int64_t w_nr1, int64_t w_ntheta1,
          int64_t output_weight_map,
          int64_t output_weight_decimation,
          const at::Tensor &dem,
          double m2_0,
          double m2_1,
          std::optional<at::ScalarType> out_dtype) {
	TORCH_CHECK(img0.scalar_type() == at::kComplexFloat
		|| img0.scalar_type() == at::kComplexHalf,
		"ffbp_merge2_poly_weighted: img dtype must be complex64 or complex32");
	TORCH_CHECK(img1.scalar_type() == img0.scalar_type(),
		"ffbp_merge2_poly_weighted: img0 and img1 dtypes must match");
	const at::ScalarType out_st = out_dtype.value_or(img0.scalar_type());
	TORCH_CHECK(out_st == at::kComplexFloat || out_st == at::kComplexHalf,
		"ffbp_merge2_poly_weighted: out_dtype must be complex64 or complex32");
	TORCH_CHECK(dorigin.dtype() == at::kFloat);
	TORCH_CHECK(r0.dtype() == at::kFloat);
	TORCH_CHECK(dr0.dtype() == at::kFloat);
	TORCH_CHECK(theta0.dtype() == at::kFloat);
	TORCH_CHECK(dtheta0.dtype() == at::kFloat);
	TORCH_CHECK(Nr0.dtype() == at::kInt);
	TORCH_CHECK(Ntheta0.dtype() == at::kInt);
	TORCH_CHECK(poly_coefs.dtype() == at::kFloat);
	TORCH_CHECK(order >= 2 && order <= 8,
		"ffbp_merge2_poly_weighted requires order in [2, 8], got ", order);
	int64_t n_coefs = poly_coefs.size(0);
	TORCH_CHECK(n_coefs <= POLY_COEF_MAX,
		"ffbp_merge2_poly_weighted: poly_coefs has ", n_coefs, " coefficients, max is ", POLY_COEF_MAX);
	TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(img1.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(r0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(theta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(dtheta0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Nr0.device().type() == at::DeviceType::CUDA);
	TORCH_INTERNAL_ASSERT(Ntheta0.device().type() == at::DeviceType::CUDA);

	// Check weight maps (both W1 and W2 must be provided together)
	bool has_weight0 = w1_map0.defined() && w1_map0.numel() > 0 && w2_map0.defined() && w2_map0.numel() > 0;
	bool has_weight1 = w1_map1.defined() && w1_map1.numel() > 0 && w2_map1.defined() && w2_map1.numel() > 0;
	if (has_weight0) {
		TORCH_CHECK(w1_map0.dtype() == at::kFloat);
		TORCH_CHECK(w2_map0.dtype() == at::kFloat);
		TORCH_INTERNAL_ASSERT(w1_map0.device().type() == at::DeviceType::CUDA);
		TORCH_INTERNAL_ASSERT(w2_map0.device().type() == at::DeviceType::CUDA);
	}
	if (has_weight1) {
		TORCH_CHECK(w1_map1.dtype() == at::kFloat);
		TORCH_CHECK(w2_map1.dtype() == at::kFloat);
		TORCH_INTERNAL_ASSERT(w1_map1.device().type() == at::DeviceType::CUDA);
		TORCH_INTERNAL_ASSERT(w2_map1.device().type() == at::DeviceType::CUDA);
	}

	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img0_contig = img0.contiguous();
	at::Tensor img1_contig = img1.contiguous();
	at::Tensor r0_contig = r0.contiguous();
	at::Tensor dr0_contig = dr0.contiguous();
	at::Tensor theta0_contig = theta0.contiguous();
	at::Tensor dtheta0_contig = dtheta0.contiguous();
	at::Tensor Nr0_contig = Nr0.contiguous();
	at::Tensor Ntheta0_contig = Ntheta0.contiguous();
	at::Tensor out = torch::empty({Nr1, Ntheta1},
		img0_contig.options().dtype(out_st));
	const int out_half = out_st == at::kComplexHalf ? 1 : 0;
	const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    const void* img0_vptr = img0_contig.data_ptr();
    const void* img1_vptr = img1_contig.data_ptr();
    void* out_vptr = out.data_ptr();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

	// Weight map pointers (both W1 and W2)
	at::Tensor w1_map0_contig, w2_map0_contig, w1_map1_contig, w2_map1_contig;
	const float* w1_map0_ptr = nullptr;
	const float* w2_map0_ptr = nullptr;
	const float* w1_map1_ptr = nullptr;
	const float* w2_map1_ptr = nullptr;
	if (has_weight0) {
		w1_map0_contig = w1_map0.contiguous();
		w2_map0_contig = w2_map0.contiguous();
		w1_map0_ptr = w1_map0_contig.data_ptr<float>();
		w2_map0_ptr = w2_map0_contig.data_ptr<float>();
	}
	if (has_weight1) {
		w1_map1_contig = w1_map1.contiguous();
		w2_map1_contig = w2_map1.contiguous();
		w1_map1_ptr = w1_map1_contig.data_ptr<float>();
		w2_map1_ptr = w2_map1_contig.data_ptr<float>();
	}

	// Output weight maps (both W1 and W2) - allocated at decimated resolution
	at::Tensor w1_out, w2_out;
	float* w1_out_ptr = nullptr;
	float* w2_out_ptr = nullptr;
	int64_t out_nr_dec = Nr1;
	int64_t out_ntheta_dec = Ntheta1;
	if (output_weight_map) {
		// Compute decimated dimensions
		int64_t dec = output_weight_decimation > 0 ? output_weight_decimation : 1;
		out_nr_dec = (Nr1 + dec - 1) / dec;
		out_ntheta_dec = (Ntheta1 + dec - 1) / dec;
		w1_out = torch::empty({out_nr_dec, out_ntheta_dec}, torch::TensorOptions().dtype(at::kFloat).device(img0.device()));
		w2_out = torch::empty({out_nr_dec, out_ntheta_dec}, torch::TensorOptions().dtype(at::kFloat).device(img0.device()));
		w1_out_ptr = w1_out.data_ptr<float>();
		w2_out_ptr = w2_out.data_ptr<float>();
	}

    // Copy polynomial coefficients to constant memory
    at::Tensor poly_coefs_cpu = poly_coefs.contiguous().cpu();
    cudaMemcpyToSymbol(d_poly_coefs, poly_coefs_cpu.data_ptr<float>(),
                       n_coefs * sizeof(float), 0, cudaMemcpyHostToDevice);

	dim3 thread_per_block = {256, 1};
    int blocks = Nr1 * Ntheta1;
	unsigned int block_x = (blocks + thread_per_block.x - 1) / thread_per_block.x;
	dim3 block_count = {block_x, 1, 1};

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CUDA);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int dec = output_weight_decimation > 0 ? output_weight_decimation : 1;
    #define LAUNCH_WEIGHTED_KERNEL(N, TIN) \
        ffbp_merge2_kernel_poly_weighted<N, TIN><<<block_count, thread_per_block, 0, stream>>>( \
            (const TIN*)img0_vptr, (const TIN*)img1_vptr, \
            out_vptr, out_half, w1_out_ptr, w2_out_ptr, dorigin_ptr, ref_phase, \
            r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr, \
            r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1, \
            (float)m2_0, (float)m2_1, order, alias, alias_fmod/kPI, \
            w1_map0_ptr, w2_map0_ptr, w_r0_0, w_dr0, w_theta0_0, w_dtheta0, w_nr0, w_ntheta0, \
            w1_map1_ptr, w2_map1_ptr, w_r0_1, w_dr1, w_theta0_1, w_dtheta1, w_nr1, w_ntheta1, \
            dec, \
            dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta)

    #define DISPATCH_WEIGHTED_NCOEFS(TIN) \
    switch (n_coefs) { \
        case 4: LAUNCH_WEIGHTED_KERNEL(4, TIN); break; \
        case 5: LAUNCH_WEIGHTED_KERNEL(5, TIN); break; \
        case 6: LAUNCH_WEIGHTED_KERNEL(6, TIN); break; \
        case 7: LAUNCH_WEIGHTED_KERNEL(7, TIN); break; \
        case 8: LAUNCH_WEIGHTED_KERNEL(8, TIN); break; \
        case 9: LAUNCH_WEIGHTED_KERNEL(9, TIN); break; \
        case 10: LAUNCH_WEIGHTED_KERNEL(10, TIN); break; \
        case 11: LAUNCH_WEIGHTED_KERNEL(11, TIN); break; \
        case 12: LAUNCH_WEIGHTED_KERNEL(12, TIN); break; \
        case 13: LAUNCH_WEIGHTED_KERNEL(13, TIN); break; \
        case 14: LAUNCH_WEIGHTED_KERNEL(14, TIN); break; \
        default: \
            TORCH_CHECK(false, "ffbp_merge2_poly_weighted: n_coefs must be 4-14, got ", n_coefs); \
    }

    if (img0.scalar_type() == at::kComplexFloat) {
        DISPATCH_WEIGHTED_NCOEFS(complex64_t);
    } else {
        DISPATCH_WEIGHTED_NCOEFS(complex32_t);
    }
    #undef DISPATCH_WEIGHTED_NCOEFS
    #undef LAUNCH_WEIGHTED_KERNEL

	std::vector<at::Tensor> ret;
	ret.push_back(out);
	ret.push_back(w1_out);
	ret.push_back(w2_out);
	return ret;
}

__global__ void ffbp_tx_power_merge2_kernel(
          const float* acc0,
          const float* acc1,
          float* out,
          const float* dorigin,
          const float* r0,
          const float* dr0,
          const float* theta0,
          const float* dtheta0,
          const int* Nr0,
          const int* Ntheta0,
          float r1,
          float dr1,
          float theta1,
          float dtheta1,
          int Nr1,
          int Ntheta1,
          float altitude,
          int in_psi,
          int out_psi) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;
    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const float r = r1 + dr1 * idr;
    // out_psi: output grid is uniform in psi = asin(theta), see the accum
    // kernel. The internal subaperture maps use psi grids, the final merge
    // to the output grid uses a linear theta grid.
    const float tc = theta1 + dtheta1 * idtheta;
    const float t = out_psi ? sinf(tc) : tc;
    if (t < -1.0f || t > 1.0f) {
        return;
    }
    // Output pixel ground offset from the merged origin. Slant grid maps to
    // ground with the constant altitude; shadow zone stays zero.
    float gx, gy;
    const float H2 = altitude * altitude;
    if (altitude > 0.0f) {
        const float q = r * r * (1.0f - t * t) - H2;
        if (q < 0.0f) {
            return;
        }
        gx = sqrtf(q);
        gy = r * t;
    } else {
        gx = r * sqrtf(1.0f - t * t);
        gy = r * t;
    }

    const float* accs[2] = {acc0, acc1};
    float S = 0.0f, W = 0.0f, P1 = 0.0f, M2 = 0.0f;
    for (int id = 0; id < 2; id++) {
        const float* acc = accs[id];
        if (acc == nullptr) {
            continue;
        }
        const float dx = gx + dorigin[id * 3 + 0];
        const float dy = gy + dorigin[id * 3 + 1];
        // The polar coordinates are two-to-one in ground position: a pixel
        // behind the input origin would alias onto its mirror image.
        if (dx <= 0.0f) {
            continue;
        }
        const float ri = sqrtf(dx * dx + dy * dy + (altitude > 0.0f ? H2 : 0.0f));
        const float ti = dy / ri;
        const float tlim = in_psi ? 1.5707964f : 1.0f;
        const float tq = in_psi ?
            asinf(fminf(1.0f, fmaxf(-1.0f, ti))) : ti;
        const float dri = (ri - r0[id]) / dr0[id];
        float dti = (tq - theta0[id]) / dtheta0[id];
        const int nri = Nr0[id];
        const int nti = Ntheta0[id];
        // Input grids are clamped at the physical |theta| = 1 limit and
        // cannot have margin cells there. |ti| <= 1 always holds, so clamp
        // the sample to the grid edge instead of dropping the contribution:
        // otherwise every merge stage erodes a band at the theta edges.
        const float t_hi_g = theta0[id] + dtheta0[id] * nti;
        if (t_hi_g >= tlim - 1e-6f && dti > nti - 1.001f) {
            dti = nti - 1.001f;
        }
        if (theta0[id] <= -tlim + 1e-6f && dti < 1e-3f) {
            dti = 1e-3f;
        }
        if (!(dri >= 0.0f && dri < nri - 1 && dti >= 0.0f && dti < nti - 1)) {
            continue;
        }
        const int ri_int = dri;
        const int ti_int = dti;
        const float ri_frac = dri - ri_int;
        const float ti_frac = dti - ti_int;
        tx_power_merge_sample(acc, nri, nti, ri_int, ri_frac, ti_int, ti_frac,
                              &S, &W, &P1, &M2);
    }
    // Float cancellation could leave a small negative value which would give
    // NaN in the final sqrt of the variance.
    M2 = fmaxf(M2, 0.0f);

    const size_t np_out = (size_t)Nr1 * Ntheta1;
    float* o = &out[idr * Ntheta1 + idtheta];
    o[0 * np_out] = S;
    o[1 * np_out] = W;
    o[2 * np_out] = P1;
    o[3 * np_out] = M2;
}

at::Tensor ffbp_tx_power_merge2_cuda(
          const at::Tensor &acc0,
          const at::Tensor &acc1,
          const at::Tensor &dorigin,
          const at::Tensor &r0,
          const at::Tensor &dr0,
          const at::Tensor &theta0,
          const at::Tensor &dtheta0,
          const at::Tensor &Nr0,
          const at::Tensor &Ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t Nr1,
          int64_t Ntheta1,
          double altitude,
          int64_t in_psi,
          int64_t out_psi) {
    TORCH_CHECK(acc0.dtype() == at::kFloat);
    TORCH_CHECK(dorigin.dtype() == at::kFloat);
    TORCH_CHECK(r0.dtype() == at::kFloat);
    TORCH_CHECK(dr0.dtype() == at::kFloat);
    TORCH_CHECK(theta0.dtype() == at::kFloat);
    TORCH_CHECK(dtheta0.dtype() == at::kFloat);
    TORCH_CHECK(Nr0.dtype() == at::kInt);
    TORCH_CHECK(Ntheta0.dtype() == at::kInt);
    TORCH_INTERNAL_ASSERT(acc0.device().type() == at::DeviceType::CUDA);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CUDA);

    bool has1 = acc1.defined() && acc1.numel() > 0;
    if (has1) {
        TORCH_CHECK(acc1.dtype() == at::kFloat);
    }

    at::Tensor acc0_contig = acc0.contiguous();
    at::Tensor acc1_contig;
    at::Tensor dorigin_contig = dorigin.contiguous();
    at::Tensor r0_contig = r0.contiguous();
    at::Tensor dr0_contig = dr0.contiguous();
    at::Tensor theta0_contig = theta0.contiguous();
    at::Tensor dtheta0_contig = dtheta0.contiguous();
    at::Tensor Nr0_contig = Nr0.contiguous();
    at::Tensor Ntheta0_contig = Ntheta0.contiguous();
    at::Tensor out = torch::zeros({4, Nr1, Ntheta1}, acc0_contig.options());
    const float* acc0_ptr = acc0_contig.data_ptr<float>();
    const float* acc1_ptr = nullptr;
    if (has1) {
        acc1_contig = acc1.contiguous();
        acc1_ptr = acc1_contig.data_ptr<float>();
    }
    float* out_ptr = out.data_ptr<float>();
    const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

    dim3 thread_per_block = {256, 1};
    unsigned int block_x = (Nr1 * Ntheta1 + thread_per_block.x - 1) / thread_per_block.x;
    dim3 block_count = {block_x, 1};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    ffbp_tx_power_merge2_kernel
          <<<block_count, thread_per_block, 0, stream>>>(
                  acc0_ptr, acc1_ptr, out_ptr, dorigin_ptr,
                  r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr,
                  r1, dr1, theta1, dtheta1, Nr1, Ntheta1,
                  static_cast<float>(altitude),
                  static_cast<int>(in_psi), static_cast<int>(out_psi));
    return out;
}

// Registers CUDA implementations
TORCH_LIBRARY_IMPL(torchbp, CUDA, m) {
  m.impl("polar_interp_linear", &polar_interp_linear_cuda);
  m.impl("polar_interp_linear_grad", &polar_interp_linear_grad_cuda);
  m.impl("polar_interp_lanczos", &polar_interp_lanczos_cuda);
  m.impl("ffbp_merge2_lanczos", &ffbp_merge2_lanczos_cuda);
  m.impl("ffbp_merge2_knab", &ffbp_merge2_knab_cuda);
  m.impl("ffbp_merge2_poly", &ffbp_merge2_poly_cuda);
  m.impl("ffbp_merge2_poly_weighted", &ffbp_merge2_poly_weighted_cuda);
  m.impl("ffbp_tx_power_merge2", &ffbp_tx_power_merge2_cuda);
  m.impl("polar_to_cart_linear", &polar_to_cart_linear_cuda);
  m.impl("polar_to_cart_linear_grad", &polar_to_cart_linear_grad_cuda);
  m.impl("polar_to_cart_lanczos", &polar_to_cart_lanczos_cuda);
  m.impl("cart_to_polar_linear", &cart_to_polar_linear_cuda);
  m.impl("cart_to_polar_linear_grad", &cart_to_polar_linear_grad_cuda);
  m.impl("cart_to_polar_lanczos", &cart_to_polar_lanczos_cuda);
}

}
