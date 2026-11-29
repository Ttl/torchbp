#include "util.h"

// CPU polar interpolation, polar-to-cart and FFBP merge ops. Mirrors cuda/polar_interp.cu.
namespace torchbp {

template <typename T>
static void polar_interp_kernel_linear_cpu(const c10::complex<T> *img, c10::complex<T> *out, const T *dorigin, T rotation,
                  T ref_phase, T r0, T dr, T theta0, T dtheta, int Nr, int Ntheta,
                  T r1, T dr1, T theta1, T dtheta1, int Nr1, int Ntheta1, T z1, T alias_fmod, int idx, int idbatch) {
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;

    if (idx >= Nr1 * Ntheta1) {
        return;
    }

    const T d = r1 + dr1 * idr;
    T t = theta1 + dtheta1 * idtheta;
    if (rotation != 0.0f) {
        t = sinf(asinf(t) - rotation);
    }
    if (t < -1.0f || t > 1.0f) {
        // The output tensor is uninitialized; write zeros, don't skip.
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
        return;
    }
    const T dorig0 = dorigin[idbatch * 3 + 0];
    const T dorig1 = dorigin[idbatch * 3 + 1];
    const T sint = t;
    const T cost = sqrt(1.0f - t*t);
    const T rp = sqrt(d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint));
    const T arg = (d*sint + dorig1) / (d*cost + dorig0);
    const T tp = arg / sqrt(1.0f + arg*arg);

    const T dri = (rp - r0) / dr;
    const T dti = (tp - theta0) / dtheta;

    const int dri_int = dri;
    const T dri_frac = dri - dri_int;
    const int dti_int = dti;
    const T dti_frac = dti - dti_int;

    if (dri_int >= 0 && dri_int < Nr-1 && dti_int >= 0 && dti_int < Ntheta-1) {
        c10::complex<T> v = interp2d<c10::complex<T>>(&img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac, dti_int, dti_frac);
        T ref_sin, ref_cos;
        const T z0 = z1 + dorigin[idbatch * 3 + 2];
        const T dz = sqrt(z1*z1 + d*d);
        const T rpz = sqrt(z0*z0 + rp*rp);
        sincospi<T>(ref_phase * (carrier_range_diff<T>(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1, rpz, dz))  - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
        c10::complex<T> ref = {ref_cos, ref_sin};
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = v * ref;
    } else {
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
    }
}

static void polar_interp_kernel_lanczos_cpu(const complex64_t *img, complex64_t *out, const float *dorigin,
                  float rotation, float ref_phase, float r0, float dr, float theta0, float dtheta,
                  int Nr, int Ntheta, float r1, float dr1, float theta1, float dtheta1,
                  int Nr1, int Ntheta1, float z1, int order, float alias_fmod, int idx, int idbatch) {
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;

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
        complex64_t v = lanczos_interp_2d_cpu<complex64_t>(
                &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri, dti, order);
        float ref_sin, ref_cos;
        const float z0 = z1 + dorigin[idbatch * 3 + 2];
        const float dz = sqrtf(z1*z1 + d*d);
        const float rpz = sqrtf(z0*z0 + rp*rp);
        sincospi<float>(ref_phase * (carrier_range_diff(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1, rpz, dz)) - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
        complex64_t ref = {ref_cos, ref_sin};
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = v * ref;
    } else {
        out[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] = {0.0f, 0.0f};
    }
}

template <typename T>
static void polar_interp_kernel_linear_grad_cpu(const c10::complex<T> *img, const T *dorigin, T rotation,
                  T ref_phase, T r0, T dr, T theta0, T dtheta, int Nr, int Ntheta,
                  T r1, T dr1, T theta1, T dtheta1, int Nr1, int Ntheta1, T z1, T alias_fmod,
                  const c10::complex<T> *grad, c10::complex<T> *img_grad, T *dorigin_grad,
                  int idx, int idbatch) {
    const int idtheta = idx % Ntheta1;
    const int idr = idx / Ntheta1;
    c10::complex<T> I = {0.0f, 1.0f};

    const T d = r1 + dr1 * idr;
    T t = theta1 + dtheta1 * idtheta;
    if (t > 1.0f) {
        t = 1.0f;
    }
    if (rotation != 0.0f) {
        t = sinf(asinf(t) - rotation);
    }

    if (idx >= Nr1 * Ntheta1) {
        return;
    }
    if (t < -1.0f || t > 1.0f) {
        return;
    }
    const T dorig0 = dorigin[idbatch * 3 + 0];
    const T dorig1 = dorigin[idbatch * 3 + 1];
    const T dorig2 = dorigin[idbatch * 3 + 2];
    const T sint = t;
    const T cost = sqrt(1.0f - t*t);
    // TODO: Add dorig2
    const T rp = sqrt(d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint));
    const T arg = (d*sint + dorig1) / (d*cost + dorig0);
    const T cosarg = sqrt(1.0f + arg*arg);
    const T tp = arg / cosarg;

    const T dri = (rp - r0) / dr;
    const T dti = (tp - theta0) / dtheta;

    const int dri_int = dri;
    const T dri_frac = dri - dri_int;

    const int dti_int = dti;
    const T dti_frac = dti - dti_int;

    c10::complex<T> v = {0.0f, 0.0f};
    c10::complex<T> ref = {0.0f, 0.0f};

    const T z0 = z1 + dorig2;
    const T rpz = sqrt(z0*z0 + rp*rp);
    const bool in_grid = dri_int >= 0 && dri_int < Nr-1 &&
                         dti_int >= 0 && dti_int < Ntheta-1;
    if (in_grid) {
        v = interp2d<c10::complex<T>>(&img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac, dti_int, dti_frac);
        T ref_sin, ref_cos;
        const T dz = sqrt(z1*z1 + d*d);
        sincospi<T>(ref_phase * (carrier_range_diff<T>(d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0, z1, rpz, dz)) - alias_fmod * (dri - idr), &ref_sin, &ref_cos);
        ref = {ref_cos, ref_sin};
    }

    // Out-of-grid pixels contribute zero (v = ref = 0), but the interp2d
    // gradient gathers below would read out of bounds, so skip them.
    if (dorigin_grad != nullptr && in_grid) {
        const c10::complex<T> dref_drpz = I * kPI * ref_phase * ref;
        const c10::complex<T> dref_ddri = -I * kPI * alias_fmod * ref;
        const c10::complex<T> dv_drp = interp2d_gradx<c10::complex<T>>(
                &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac,
                dti_int, dti_frac) / dr;
        const c10::complex<T> dv_dt = interp2d_grady<c10::complex<T>>(
                &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri_int, dri_frac,
                dti_int, dti_frac) / dtheta;
        const T drp_dorig0 = (cost*d + dorig0) / rp;
        const T drp_dorig1 = (sint*d + dorig1) / rp;
        const T drpz_dorig0 = (cost*d + dorig0) / rpz;
        const T drpz_dorig1 = (sint*d + dorig1) / rpz;
        const T drpz_dorig2 = (dorig2 + z1) / rpz;
        const T dt_darg = -arg*arg/(cosarg*cosarg*cosarg) + 1.0f / cosarg;
        const T darg_dorig0 = -(d*sint + dorig1) / ((dorig0 + d*cost)*(dorig0 + d*cost));
        const T darg_dorig1 = 1.0f / (cost*d + dorig0);

        const c10::complex<T> g = grad[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta];
        const c10::complex<T> dout_dorig0 = ref * (dv_drp * drp_dorig0 + dv_dt * dt_darg * darg_dorig0) + v * dref_drpz * drpz_dorig0 + v * dref_ddri * drp_dorig0 / dr;
        const c10::complex<T> dout_dorig1 = ref * (dv_drp * drp_dorig1 + dv_dt * dt_darg * darg_dorig1) + v * dref_drpz * drpz_dorig1 + v * dref_ddri * drp_dorig1 / dr;
        const c10::complex<T> dout_dorig2 = v * dref_drpz * drpz_dorig2;
        T g_dorig0 = std::real(g * std::conj(dout_dorig0));
        T g_dorig1 = std::real(g * std::conj(dout_dorig1));
        T g_dorig2 = std::real(g * std::conj(dout_dorig2));

#pragma omp atomic
        dorigin_grad[idbatch * 3 + 0] += g_dorig0;
#pragma omp atomic
        dorigin_grad[idbatch * 3 + 1] += g_dorig1;
#pragma omp atomic
        dorigin_grad[idbatch * 3 + 2] += g_dorig2;
    }

    if (img_grad != nullptr) {
        if (in_grid) {
            c10::complex<T> g = grad[idbatch * Nr1 * Ntheta1 + idr*Ntheta1 + idtheta] * std::conj(ref);

            c10::complex<T> g11 = g * (1.0f-dri_frac)*(1.0f-dti_frac);
            c10::complex<T> g12 = g * (1.0f-dri_frac)*dti_frac;
            c10::complex<T> g21 = g * dri_frac*(1.0f-dti_frac);
            c10::complex<T> g22 = g * dri_frac*dti_frac;
            // Slow
            #pragma omp critical
            {
                img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int] += g11;
                img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int + 1] += g12;
                img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int] += g21;
                img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int + 1] += g22;
            }
        }
    }
}

at::Tensor polar_interp_linear_cpu(
          const at::Tensor &img,
          const at::Tensor &dorigin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr0,
          double theta0,
          double dtheta0,
          int64_t nr0,
          int64_t ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t nr1,
          int64_t ntheta1,
          double z1,
          double alias_fmod) {
    TORCH_CHECK(img.dtype() == at::kComplexFloat || img.dtype() == at::kComplexDouble);
    TORCH_CHECK(dorigin.dtype() == at::kFloat || dorigin.dtype() == at::kDouble);
    TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);
    at::Tensor img_contig = img.contiguous();
    at::Tensor out = torch::empty({nbatch, nr1, ntheta1}, img_contig.options());
    at::Tensor dorigin_contig = dorigin.contiguous();

    // Torch sets the OpenMP team size for this thread to 1 to avoid nested
    // parallelism inside its own intra-op pool, so a bare "omp parallel for"
    // would run single threaded. Re-enable threading explicitly. Use the full
    // logical processor count (incl. SMT/hyperthreads).
    omp_set_num_threads(omp_get_num_procs());

    if (img.dtype() == at::kComplexFloat) {
        TORCH_CHECK(dorigin.dtype() == at::kFloat);
        const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
        c10::complex<float>* img_ptr = img.data_ptr<c10::complex<float>>();
        c10::complex<float>* out_ptr = out.data_ptr<c10::complex<float>>();
        const float ref_phase = 4.0f * fc / kC0;

#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int idx = 0; idx < nr1 * ntheta1; idx++) {
                polar_interp_kernel_linear_cpu<float>(img_ptr, out_ptr, dorigin_ptr, rotation,
                      ref_phase, r0, dr0, theta0, dtheta0, nr0, ntheta0,
                      r1, dr1, theta1, dtheta1, nr1, ntheta1, z1, alias_fmod/kPI, idx, idbatch);
            }
        }
    } else {
        TORCH_CHECK(dorigin.dtype() == at::kDouble);
        const double* dorigin_ptr = dorigin_contig.data_ptr<double>();
        c10::complex<double>* img_ptr = img.data_ptr<c10::complex<double>>();
        c10::complex<double>* out_ptr = out.data_ptr<c10::complex<double>>();
        const double ref_phase = 4.0 * fc / kC0;

#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int idx = 0; idx < nr1 * ntheta1; idx++) {
                polar_interp_kernel_linear_cpu<double>(img_ptr, out_ptr, dorigin_ptr, rotation,
                      ref_phase, r0, dr0, theta0, dtheta0, nr0, ntheta0,
                      r1, dr1, theta1, dtheta1, nr1, ntheta1, z1, alias_fmod/kPI, idx, idbatch);
            }
        }
    }
	return out;
}

at::Tensor polar_interp_lanczos_cpu(
          const at::Tensor &img,
          const at::Tensor &dorigin,
          int64_t nbatch,
          double rotation,
          double fc,
          double r0,
          double dr0,
          double theta0,
          double dtheta0,
          int64_t nr0,
          int64_t ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t nr1,
          int64_t ntheta1,
          double z1,
          int64_t order,
          double alias_fmod) {
    TORCH_CHECK(img.dtype() == at::kComplexFloat);
    TORCH_CHECK(dorigin.dtype() == at::kFloat);
    TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);
    at::Tensor img_contig = img.contiguous();
    at::Tensor out = torch::empty({nbatch, nr1, ntheta1}, img_contig.options());
    at::Tensor dorigin_contig = dorigin.contiguous();

    // See polar_interp_linear_cpu for why the thread count is set explicitly.
    omp_set_num_threads(omp_get_num_procs());

    const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
    complex64_t* img_ptr = img_contig.data_ptr<complex64_t>();
    complex64_t* out_ptr = out.data_ptr<complex64_t>();
    const float ref_phase = 4.0f * fc / kC0;

#pragma omp parallel for collapse(2)
    for(int idbatch = 0; idbatch < nbatch; idbatch++) {
        for(int idx = 0; idx < nr1 * ntheta1; idx++) {
            polar_interp_kernel_lanczos_cpu(img_ptr, out_ptr, dorigin_ptr, rotation,
                  ref_phase, r0, dr0, theta0, dtheta0, nr0, ntheta0,
                  r1, dr1, theta1, dtheta1, nr1, ntheta1, z1, order, alias_fmod/kPI, idx, idbatch);
        }
    }
	return out;
}

std::vector<at::Tensor> polar_interp_linear_grad_cpu(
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
          int64_t nr0,
          int64_t ntheta0,
          double r1,
          double dr1,
          double theta1,
          double dtheta1,
          int64_t nr1,
          int64_t ntheta1,
          double z1,
          double alias_fmod) {
    TORCH_CHECK(img.dtype() == at::kComplexFloat || img.dtype() == at::kComplexDouble);
    TORCH_CHECK(dorigin.dtype() == at::kFloat || dorigin.dtype() == at::kDouble);
	TORCH_CHECK(grad.dtype() == at::kComplexFloat || grad.dtype() == at::kComplexDouble);
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(grad.device().type() == at::DeviceType::CPU);
	at::Tensor dorigin_contig = dorigin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor grad_contig = grad.contiguous();
    at::Tensor img_grad;
    at::Tensor dorigin_grad;

    // Torch sets the OpenMP team size for this thread to 1 to avoid nested
    // parallelism inside its own intra-op pool, so a bare "omp parallel for"
    // would run single threaded. Re-enable threading explicitly. Use the full
    // logical processor count (incl. SMT/hyperthreads).
    omp_set_num_threads(omp_get_num_procs());

    if (img.dtype() == at::kComplexFloat) {
        TORCH_CHECK(dorigin.dtype() == at::kFloat);
        TORCH_CHECK(grad.dtype() == at::kComplexFloat);
        const float* dorigin_ptr = dorigin_contig.data_ptr<float>();
        c10::complex<float>* img_ptr = img.data_ptr<c10::complex<float>>();
        c10::complex<float>* grad_ptr = grad.data_ptr<c10::complex<float>>();
        c10::complex<float>* img_grad_ptr = nullptr;
        if (img.requires_grad()) {
            img_grad = torch::zeros_like(img);
            img_grad_ptr = img_grad.data_ptr<c10::complex<float>>();
        } else {
            img_grad = torch::Tensor();
        }

        float* dorigin_grad_ptr = nullptr;
        if (dorigin.requires_grad()) {
            dorigin_grad = torch::zeros_like(dorigin);
            dorigin_grad_ptr = dorigin_grad.data_ptr<float>();
        } else {
            dorigin_grad = torch::Tensor();
        }

        const float ref_phase = 4.0f * fc / kC0;

#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int idx = 0; idx < nr1 * ntheta1; idx++) {
                polar_interp_kernel_linear_grad_cpu<float>(img_ptr, dorigin_ptr, rotation,
                      ref_phase, r0, dr0, theta0, dtheta0, nr0, ntheta0,
                      r1, dr1, theta1, dtheta1, nr1, ntheta1, z1, alias_fmod/kPI,
                      grad_ptr, img_grad_ptr, dorigin_grad_ptr,
                      idx, idbatch);
            }
        }
    } else {
        TORCH_CHECK(dorigin.dtype() == at::kDouble);
        TORCH_CHECK(grad.dtype() == at::kComplexDouble);
        const double* dorigin_ptr = dorigin_contig.data_ptr<double>();
        c10::complex<double>* img_ptr = img.data_ptr<c10::complex<double>>();
        c10::complex<double>* grad_ptr = grad.data_ptr<c10::complex<double>>();
        c10::complex<double>* img_grad_ptr = nullptr;
        if (img.requires_grad()) {
            img_grad = torch::zeros_like(img);
            img_grad_ptr = img_grad.data_ptr<c10::complex<double>>();
        } else {
            img_grad = torch::Tensor();
        }

        double* dorigin_grad_ptr = nullptr;
        if (dorigin.requires_grad()) {
            dorigin_grad = torch::zeros_like(dorigin);
            dorigin_grad_ptr = dorigin_grad.data_ptr<double>();
        } else {
            dorigin_grad = torch::Tensor();
        }

        const double ref_phase = 4.0 * fc / kC0;

#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int idx = 0; idx < nr1 * ntheta1; idx++) {
                polar_interp_kernel_linear_grad_cpu<double>(img_ptr, dorigin_ptr, rotation,
                      ref_phase, r0, dr0, theta0, dtheta0, nr0, ntheta0,
                      r1, dr1, theta1, dtheta1, nr1, ntheta1, z1, alias_fmod/kPI,
                      grad_ptr, img_grad_ptr, dorigin_grad_ptr,
                      idx, idbatch);
            }
        }
    }

    std::vector<at::Tensor> ret;
    ret.push_back(img_grad);
    ret.push_back(dorigin_grad);
	return ret;
}
template<typename T>
static void polar_to_cart_kernel_linear_cpu(const T *img, T
        *out, const float *origin, float rotation, float rs, float rc,
        float ref_phase, float r0,
        float dr, float theta0, float dtheta, int Nr, int Ntheta, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float alias_fmod,
        const GridCarrier &gc, int id1, int idbatch) {
    const int idy = id1 % Ny;
    const int idx = id1 / Ny;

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
        if constexpr (std::is_same_v<T, complex64_t>) {
            float ref_sin, ref_cos;
            grid_carrier_sincospi(gc, x, orig0, y, orig1, orig2, &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            out[idbatch * Nx * Ny + idx*Ny + idy] = v * ref;
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = v;
        }
    } else {
        if constexpr (std::is_same_v<T, complex64_t>) {
            out[idbatch * Nx * Ny + idx*Ny + idy] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = 0.0f;
        }
    }
}

at::Tensor polar_to_cart_linear_cpu(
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
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CPU);
	at::Tensor origin_contig = origin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nx, Ny}, img_contig.options());
	const float* origin_ptr = origin_contig.data_ptr<float>();

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, 1.0);

    // Torch sets the OpenMP team size for this thread to 1 to avoid nested
    // parallelism inside its own intra-op pool, so a bare "omp parallel for"
    // would run single threaded. Re-enable threading explicitly. Use the full
    // logical processor count (incl. SMT/hyperthreads).
    omp_set_num_threads(omp_get_num_procs());

    // Hoist the dtype dispatch, data pointers and rotation trig out of the
    // hot loop: per-pixel data_ptr calls block autovectorization.
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);

    if (img.dtype() == at::kComplexFloat) {
        const complex64_t* img_ptr = (const complex64_t*)img_contig.data_ptr<c10::complex<float>>();
        complex64_t* out_ptr = (complex64_t*)out.data_ptr<c10::complex<float>>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nx * Ny; id1++) {
                polar_to_cart_kernel_linear_cpu<complex64_t>(
                              img_ptr, out_ptr, origin_ptr,
                              rotation, rs, rc, ref_phase,
                              r0, dr, theta0, dtheta, Nr, Ntheta,
                              x0, dx, y0, dy, Nx, Ny,
                              alias_fmod/kPI, gc, id1, idbatch);
            }
        }
    } else {
        const float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nx * Ny; id1++) {
                polar_to_cart_kernel_linear_cpu<float>(
                              img_ptr, out_ptr, origin_ptr,
                              rotation, rs, rc, ref_phase,
                              r0, dr, theta0, dtheta, Nr, Ntheta,
                              x0, dx, y0, dy, Nx, Ny,
                              alias_fmod/kPI, gc, id1, idbatch);
            }
        }
    }
	return out;
}

// Per-pixel math matches polar_to_cart_kernel_linear_grad in
// cuda/polar_interp.cu.
static void polar_to_cart_kernel_linear_grad_cpu(const complex64_t *img,
        const float *origin, float rotation, float rs, float rc,
        float ref_phase, float r0,
        float dr, float theta0, float dtheta, int Nr, int Ntheta, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float alias_fmod,
        const complex64_t *grad, complex64_t *img_grad, float *origin_grad,
        const GridCarrier &gc, int id1, int idbatch) {
    const int idy = id1 % Ny;
    const int idx = id1 / Ny;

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
    float cosa = t*rs + tc*rc;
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
            const float g_origin0 = std::real(g * std::conj(dout_dorig0));
            const float g_origin1 = std::real(g * std::conj(dout_dorig1));
            const float g_origin2 = std::real(g * std::conj(dout_dorig2));

#pragma omp atomic
            origin_grad[idbatch * 3 + 0] += g_origin0;
#pragma omp atomic
            origin_grad[idbatch * 3 + 1] += g_origin1;
#pragma omp atomic
            origin_grad[idbatch * 3 + 2] += g_origin2;
        }

        if (img_grad != nullptr) {
            complex64_t g = grad[idbatch * Nx * Ny + idx*Ny + idy] * std::conj(ref);

            complex64_t g11 = g * (1.0f-dri_frac)*(1.0f-dti_frac);
            complex64_t g12 = g * (1.0f-dri_frac)*dti_frac;
            complex64_t g21 = g * dri_frac*(1.0f-dti_frac);
            complex64_t g22 = g * dri_frac*dti_frac;
            // Slow
            #pragma omp critical
            {
                img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int] += g11;
                img_grad[idbatch * Nr * Ntheta + dri_int*Ntheta + dti_int + 1] += g12;
                img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int] += g21;
                img_grad[idbatch * Nr * Ntheta + (dri_int+1)*Ntheta + dti_int + 1] += g22;
            }
        }
    }
}

std::vector<at::Tensor> polar_to_cart_linear_grad_cpu(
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
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(grad.device().type() == at::DeviceType::CPU);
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

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, 1.0);
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);

    // See polar_interp_linear_cpu for why the thread count is set explicitly.
    omp_set_num_threads(omp_get_num_procs());

#pragma omp parallel for collapse(2)
    for(int idbatch = 0; idbatch < nbatch; idbatch++) {
        for(int id1 = 0; id1 < Nx * Ny; id1++) {
            polar_to_cart_kernel_linear_grad_cpu(
                          (const complex64_t*)img_ptr,
                          origin_ptr,
                          rotation,
                          rs,
                          rc,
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
                          gc, id1,
                          idbatch);
        }
    }
    std::vector<at::Tensor> ret;
    ret.push_back(img_grad);
    ret.push_back(origin_grad);
	return ret;
}

// Inverse of polar_to_cart_kernel_linear_cpu. The Cartesian image contains
// the range carrier (polar_to_cart applies it after interpolation), so each
// interpolation tap is demodulated with the carrier evaluated at its own
// Cartesian grid point before the taps are combined. This is exactly
// interpolation of the pixelwise demodulated (dealiased) image and the
// output matches a dealiased polar image with alias_fmod modulation.
template<typename T>
static void cart_to_polar_kernel_linear_cpu(const T *img, T *out,
        const float *origin, float rs, float rc, float ref_phase, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float alias_fmod,
        const GridCarrier &gc, int id1, int idbatch) {
    const int idtheta = id1 % Ntheta;
    const int idr = id1 / Ntheta;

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
        if constexpr (std::is_same_v<T, complex64_t>) {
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
        if constexpr (std::is_same_v<T, complex64_t>) {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = 0.0f;
        }
    }
}

at::Tensor cart_to_polar_linear_cpu(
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
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CPU);
	at::Tensor origin_contig = origin.contiguous();
	at::Tensor img_contig = img.contiguous();
	at::Tensor out = torch::empty({nbatch, Nr, Ntheta}, img_contig.options());
	const float* origin_ptr = origin_contig.data_ptr<float>();

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, -1.0);

    // See polar_interp_linear_cpu for why the thread count is set explicitly.
    omp_set_num_threads(omp_get_num_procs());

    // See polar_to_cart_linear_cpu: dispatch and trig hoisted out of the
    // hot loop.
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);

    if (img.dtype() == at::kComplexFloat) {
        const complex64_t* img_ptr = (const complex64_t*)img_contig.data_ptr<c10::complex<float>>();
        complex64_t* out_ptr = (complex64_t*)out.data_ptr<c10::complex<float>>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nr * Ntheta; id1++) {
                cart_to_polar_kernel_linear_cpu<complex64_t>(
                              img_ptr, out_ptr, origin_ptr, rs, rc, ref_phase,
                              x0, dx, y0, dy, Nx, Ny,
                              r0, dr, theta0, dtheta, Nr, Ntheta,
                              alias_fmod/kPI, gc, id1, idbatch);
            }
        }
    } else {
        const float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nr * Ntheta; id1++) {
                cart_to_polar_kernel_linear_cpu<float>(
                              img_ptr, out_ptr, origin_ptr, rs, rc, ref_phase,
                              x0, dx, y0, dy, Nx, Ny,
                              r0, dr, theta0, dtheta, Nr, Ntheta,
                              alias_fmod/kPI, gc, id1, idbatch);
            }
        }
    }
	return out;
}

// Per-pixel math matches cart_to_polar_kernel_linear_grad in
// cuda/polar_interp.cu.
static void cart_to_polar_kernel_linear_grad_cpu(const complex64_t *img,
        const float *origin, float rs, float rc, float ref_phase, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float alias_fmod,
        const complex64_t *grad, complex64_t *img_grad, float *origin_grad,
        const GridCarrier &gc, int id1, int idbatch) {
    const int idtheta = id1 % Ntheta;
    const int idr = id1 / Ntheta;

    if (id1 >= Nr * Ntheta) {
        return;
    }

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float d = r0 + dr * idr;
    const float t = theta0 + dtheta * idtheta;
    const float cost = sqrtf(1.0f - t*t);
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
                    const complex64_t gk = g * wx[a] * wy[b] * std::conj(ref);
                    // Slow
                    #pragma omp critical
                    {
                        img_grad[idbatch * Nx * Ny + (xi_int+a)*Ny + yi_int+b] += gk;
                    }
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
            const float g_origin0 = std::real(g * std::conj(dout_dorig0));
            const float g_origin1 = std::real(g * std::conj(dout_dorig1));
            const float g_origin2 = std::real(g * std::conj(dout_dorig2));

#pragma omp atomic
            origin_grad[idbatch * 3 + 0] += g_origin0;
#pragma omp atomic
            origin_grad[idbatch * 3 + 1] += g_origin1;
#pragma omp atomic
            origin_grad[idbatch * 3 + 2] += g_origin2;
        }
    }
}

std::vector<at::Tensor> cart_to_polar_linear_grad_cpu(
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
	TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CPU);
	TORCH_INTERNAL_ASSERT(grad.device().type() == at::DeviceType::CPU);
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

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, -1.0);
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);

    // See polar_interp_linear_cpu for why the thread count is set explicitly.
    omp_set_num_threads(omp_get_num_procs());

#pragma omp parallel for collapse(2)
    for(int idbatch = 0; idbatch < nbatch; idbatch++) {
        for(int id1 = 0; id1 < Nr * Ntheta; id1++) {
            cart_to_polar_kernel_linear_grad_cpu(
                          (const complex64_t*)img_ptr,
                          origin_ptr,
                          rs,
                          rc,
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
                          gc, id1,
                          idbatch);
        }
    }
    std::vector<at::Tensor> ret;
    ret.push_back(img_grad);
    ret.push_back(origin_grad);
	return ret;
}

// FFBP merge kernels: one theta chunk of one output range row per call.
//
// Structured for SIMD like backprojection_polar_2d_row_cpu: for each of the
// two input images a vectorizable geometry + phase pass writes per-pixel
// input-grid coordinates and the reference phasor to small buffers, then a
// scalar pass does the data-dependent interpolation gather and accumulates.
// Per-pixel math matches the ffbp_merge2 kernels in cuda/polar_interp.cu.
constexpr int MERGE_CHUNK = 256;

// Bilinear DEM lookup for one output chunk, edge-clamped. The DEM shares
// the output grid extent so pixel index maps to DEM index by a constant
// ratio. Also precomputes the output carrier distance per pixel since with
// a DEM it varies with theta through the pixel height.
static void ffbp_merge2_dem_pass_cpu(const float *dem, float dem_r_scale,
        float dem_theta_scale, int dem_nr, int dem_ntheta, float d, float z1,
        int idr, int tb, int nchunk, float *zp_buf, float *dzp_buf) {
    const float fr = idr * dem_r_scale;
    int ir0 = (int)fr;
    ir0 = ir0 < dem_nr - 1 ? ir0 : dem_nr - 1;
    const int ir1 = ir0 + 1 < dem_nr ? ir0 + 1 : dem_nr - 1;
    const float wr = fr - ir0;
    const float *row0 = dem + (size_t)ir0 * dem_ntheta;
    const float *row1 = dem + (size_t)ir1 * dem_ntheta;
#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        const float ft = (tb + q) * dem_theta_scale;
        int it0 = (int)ft;
        it0 = it0 < dem_ntheta - 1 ? it0 : dem_ntheta - 1;
        const int it1 = it0 + 1 < dem_ntheta ? it0 + 1 : dem_ntheta - 1;
        const float wt = ft - it0;
        const float za = row0[it0] + wt * (row0[it1] - row0[it0]);
        const float zb = row1[it0] + wt * (row1[it1] - row1[it0]);
        const float zp = za + wr * (zb - za);
        const float z1p = z1 - zp;
        zp_buf[q] = zp;
        dzp_buf[q] = sqrtf(z1p*z1p + d*d);
    }
}

// Geometry + phase pass for one input image. dri_buf < 0 marks pixels that
// fall outside the input grid. With HasDem the carriers reference the 3D
// distance from the origins to the pixel at DEM height zp_buf[q] so the
// topographic phase cancels through the merge (see the cuda kernels).
template<bool HasDem>
static void ffbp_merge2_geom_pass_cpu(float d, float dz, float theta1,
        float dtheta1, int tb, float dorig0, float dorig1, float dorig2,
        float z1, float ref_phase, float r0, float dr, float theta0,
        float dtheta, int Nr, int Ntheta, float alias_fmod, int idr,
        int nchunk, const float *zp_buf, const float *dzp_buf,
        float *dri_buf, float *dti_buf, float *rp_buf,
        float *tp_buf, float *cs_buf, float *sn_buf) {
    const float z0 = z1 + dorig2;
#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        const float t = theta1 + dtheta1 * (tb + q);
        // Guard band pixels |t| > 1 hold the smooth continuation of the
        // azimuth signal past the fold: clamp the cosine to zero and keep
        // the d^2 term of rp (this is the same continuation the
        // backprojection kernel produces, see its distance note).
        const float sint = t;
        const float ct2 = 1.0f - t*t;
        const float cost = ct2 > 0.0f ? sqrtf(ct2) : 0.0f;
        const float rp2 = d*d + dorig0*dorig0 + dorig1*dorig1 + 2*d*(dorig0*cost + dorig1*sint);
        const float rp = sqrtf(rp2 > 0.0f ? rp2 : 0.0f);
        // tp = y'/rp instead of sin(atan(y'/x')): identical inside |t| <= 1
        // (there rp^2 = x'^2 + y'^2), but it continues past |tp| = 1 and so
        // indexes into the source grid guard band where the continued
        // samples live; the atan form folds back to |tp| <= 1.
        const float tp = (d*sint + dorig1) / rp;

        const float dri = (rp - r0) / dr;
        const float dti = (tp - theta0) / dtheta;

        const bool ok = (dri >= 0.0f) & (dri < Nr-1) &
                        (dti >= 0.0f) & (dti < Ntheta-1);

        // z0q, zdq: source and output origin heights above the pixel.
        float rpz, dzq, z0q, zdq;
        if constexpr (HasDem) {
            z0q = z0 - zp_buf[q];
            zdq = z1 - zp_buf[q];
            rpz = sqrtf(z0q*z0q + rp*rp);
            dzq = dzp_buf[q];
        } else {
            z0q = z0;
            zdq = z1;
            rpz = sqrtf(z0*z0 + rp*rp);
            dzq = dz;
        }
        const float rdiff = carrier_range_diff(
                d, dorig0*cost + dorig1*sint, dorig0, dorig1, z0q, zdq, rpz, dzq);
        float ref_sin, ref_cos;
        sincospi<float>(ref_phase * rdiff - alias_fmod*(dri - idr), &ref_sin, &ref_cos);
        cs_buf[q] = ref_cos;
        sn_buf[q] = ref_sin;
        rp_buf[q] = rp;
        tp_buf[q] = tp;
        dri_buf[q] = ok ? dri : -1.0f;
        dti_buf[q] = dti;
    }
}

// Fractional-position rows in the merge interpolation weight table.
#define MERGE_INTERP_TABLE_PHASES 2048

// Polyphase interpolation weight table for the polynomial merge kernels.
// Row p holds the ``taps`` tap weights for fractional sample position
// p/nphase; tap j applies to sample (int)x - (taps/2 - 1) + j. The weights
// are the polynomial fit of the Knab kernel evaluated in double (the same
// kernel the CUDA poly path evaluates per pixel), zero outside the
// |x| < order/2 support of the exact kernel (order can be odd in an
// even-capacity window). Built per merge call; the cost is negligible next
// to the merge itself. Nearest-row lookup quantizes the fraction to
// 1/(2*nphase), a ~-70 dB weight error, comparable to the fit residual at
// practical orders. Replacing the vectorized per-pixel Horner weight pass
// with this table measures 1.5-1.7x on the whole merge (same trade as the
// knab table backprojection kernel in backproj.cpp).
static std::vector<float> merge_interp_table(const float *coefs, int n_coefs,
        int taps, int order, int nphase) {
    const double a = 0.5 * order;
    return build_polyphase_table(taps, nphase, [coefs, n_coefs, a](double x) {
        const double t = (x / a) * (x / a);
        if (t >= 1.0) {
            return 0.0;
        }
        double inner = coefs[n_coefs - 1];
        for (int i = n_coefs - 2; i >= 0; i--) {
            inner = inner * t + coefs[i];
        }
        return t * inner + 1.0;
    });
}

// Interpolation window and phase-index pass for the polynomial merge
// kernels. For each pixel it stores the unclamped TAPS-wide window start
// (it can hang past the image edges near the border; the gather clips)
// and the nearest weight table row of the fractional position on both
// axes. Lanes with dri_buf < 0 get table row 0 and are skipped by the
// gather pass.
template<int TAPS>
static void ffbp_merge2_table_index_pass_cpu(int nphase, int nchunk,
        const float *dri_buf, const float *dti_buf,
        int *ir_buf, int *it_buf, int *pr_buf, int *pt_buf) {
#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        const float x = dri_buf[q];
        const float y = dti_buf[q];
        const bool ok = x >= 0.0f;
        const int ix = ok ? (int)x : 0;
        const int iy = ok ? (int)y : 0;
        ir_buf[q] = ix - (TAPS / 2 - 1);
        it_buf[q] = iy - (TAPS / 2 - 1);
        pr_buf[q] = ok ? (int)((x - ix) * nphase + 0.5f) : 0;
        pt_buf[q] = ok ? (int)((y - iy) * nphase + 0.5f) : 0;
    }
}

// Per-pixel interpolation tap gather of the polynomial merge kernels:
// TAPS x TAPS window accumulated as contiguous dot products of the
// interleaved (re, im) image rows. The fixed trip counts and row-uniform
// weights keep the accumulation vectorized (variable tap counts compile to
// a scalar gather instead, about 2x slower). The weight rows are two
// contiguous loads from the polyphase table next to the sample gather
// (gathering them in the vector index pass instead measures slower, as in
// the knab table backprojection kernel). The theta weights are constant
// across the range taps, so the rows are accumulated with the range weight
// only and the theta weight is applied once per column in the final
// reduction. The window is fully in bounds everywhere except a TAPS/2-wide
// band at the source grid edges, so the bounds branch predicts well; the
// border path clips the window to the image, which gives the same values
// as the exact kernel with zero samples outside (clipped taps either have
// |dx| >= order/2 and zero table weight, or read outside the image).
// Accumulates in plain floats: gcc optimizes this much better than the
// c10::complex operator chain.
// Interleaved scalar type of a complex image storage type (the
// c10::complex<c10::Half> specialization defines no value_type).
template<class CT> struct merge2_scalar { using type = float; };
template<> struct merge2_scalar<c10::complex<c10::Half>> {
    using type = c10::Half;
};

// CT is the image storage type: complex64_t or c10::complex<c10::Half>. The
// taps are converted to float on load (a no-op for float storage), so the
// accumulation stays fp32 for either storage.
template<int TAPS, class CT = complex64_t>
static inline complex64_t ffbp_merge2_table_taps_cpu(const CT *img,
        int Nr, int Ntheta, int su, int sv, const float *wr, const float *wt) {
    using ST = typename merge2_scalar<CT>::type;
    float sr = 0.0f, si = 0.0f;
    if (su >= 0 && su + TAPS <= Nr && sv >= 0 && sv + TAPS <= Ntheta) {
        float acc2[2*TAPS] = {0.0f};
        const ST *row = (const ST*)(img + (size_t)su * Ntheta + sv);
        for (int i = 0; i < TAPS; i++) {
            const float wxi = wr[i];
#pragma omp simd
            for (int k = 0; k < 2*TAPS; k++) {
                acc2[k] += (float)row[k] * wxi;
            }
            row += 2 * Ntheta;
        }
        for (int k = 0; k < TAPS; k++) {
            sr += acc2[2*k] * wt[k];
            si += acc2[2*k+1] * wt[k];
        }
    } else {
        const int i0 = std::max(0, -su), i1 = std::min(TAPS, Nr - su);
        const int j0 = std::max(0, -sv), j1 = std::min(TAPS, Ntheta - sv);
        for (int i = i0; i < i1; i++) {
            const ST *row = (const ST*)(img + (size_t)(su + i) * Ntheta + sv);
            const float wxi = wr[i];
            float rr = 0.0f, ri = 0.0f;
            for (int j = j0; j < j1; j++) {
                rr += (float)row[2*j] * wt[j];
                ri += (float)row[2*j+1] * wt[j];
            }
            sr += rr * wxi;
            si += ri * wxi;
        }
    }
    return {sr, si};
}

// Applies the optional output-alias phase common to all merge kernels.
// Without a DEM the phasor depends only on the range row, so one chunk
// shares a single phasor; with a DEM (dz_buf != null) the carrier distance
// varies with theta and the phasor is per pixel.
static void apply_merge_alias(float *accr, float *acci, int nchunk, int alias,
        float ref_phase, float alias_fmod, float dz, int idr,
        const float *dz_buf) {
    if (!alias) {
        return;
    }
    float af = alias_fmod;
    float rp = ref_phase;
    if (alias == 2) {
        af = 0.0f;
    }
    if (alias == 3) {
        rp = 0.0f;
    }
    if (dz_buf != nullptr && rp != 0.0f) {
        for (int q = 0; q < nchunk; q++) {
            float ref_sin, ref_cos;
            sincospi<float>(rp * dz_buf[q] - af * idr, &ref_sin, &ref_cos);
            const float pr = accr[q] * ref_cos - acci[q] * ref_sin;
            const float pi = accr[q] * ref_sin + acci[q] * ref_cos;
            accr[q] = pr;
            acci[q] = pi;
        }
        return;
    }
    float ref_sin, ref_cos;
    sincospi<float>(rp * dz - af * idr, &ref_sin, &ref_cos);
#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        const float pr = accr[q] * ref_cos - acci[q] * ref_sin;
        const float pi = accr[q] * ref_sin + acci[q] * ref_cos;
        accr[q] = pr;
        acci[q] = pi;
    }
}

// Local range-frequency (radians per range sample) of a subaperture image's
// content at a merge lookup; see ffbp_merge2_range_fmod in
// cuda/polar_interp.cu. m2 is the variance of the subaperture's along-track
// pulse positions about its origin (meters^2).
static inline float ffbp_merge2_range_fmod_cpu(float m2, float rp, float tp,
        float rpz, float ref_phase, float dr_c) {
    if (m2 == 0.0f) {
        return 0.0f;
    }
    const float rpz2 = rpz * rpz;
    const float fpp = -(rp / (rpz2 * rpz)) *
        (1.0f + tp * tp * (2.0f - 3.0f * rp * rp / rpz2));
    return kPI * ref_phase * 0.5f * m2 * fpp * dr_c;
}

// ffbp_merge2_table_taps_cpu with the range taps demodulated by ``fmod_x``
// (radians per range sample); ``frac_x`` is the lookup's fractional offset
// from the window start (dri - su). Scalar path used only where the
// compensation is active (close-range lookups); the weights are the same
// polyphase table rows as the fast path.
template<int TAPS, class CT = complex64_t>
static inline complex64_t ffbp_merge2_table_taps_fmod_cpu(const CT *img,
        int Nr, int Ntheta, int su, int sv, const float *wr, const float *wt,
        float fmod_x, float frac_x) {
    using ST = typename merge2_scalar<CT>::type;
    complex64_t rot(cosf(fmod_x * frac_x), sinf(fmod_x * frac_x));
    const complex64_t step(cosf(-fmod_x), sinf(-fmod_x));
    complex64_t sum{};
    const int j0 = std::max(0, -sv), j1 = std::min(TAPS, Ntheta - sv);
    for (int i = 0; i < TAPS; i++) {
        const int u = su + i;
        if (u >= 0 && u < Nr) {
            const ST *row = (const ST*)(img + (size_t)u * Ntheta + sv);
            float rr = 0.0f, ri = 0.0f;
            for (int j = j0; j < j1; j++) {
                rr += (float)row[2*j] * wt[j];
                ri += (float)row[2*j+1] * wt[j];
            }
            sum += complex64_t(rr, ri) * rot * wr[i];
        }
        rot = rot * step;
    }
    return sum;
}

// Row store of the poly merge kernels with output dtype conversion: the
// fp32-computed chunk is written as complex64 or complex32 (half). A runtime
// branch per chunk is enough, only the per-tap input loads are hot enough
// to deserve the template dispatch.
static inline void merge2_store_row_cpu(void *out, int out_half, size_t base,
        const float *accr, const float *acci, int nchunk) {
    if (out_half) {
        c10::complex<c10::Half> *row = (c10::complex<c10::Half>*)out + base;
        for (int q = 0; q < nchunk; q++) {
            row[q] = c10::complex<c10::Half>(c10::Half(accr[q]),
                                             c10::Half(acci[q]));
        }
    } else {
        complex64_t *row = (complex64_t*)out + base;
#pragma omp simd
        for (int q = 0; q < nchunk; q++) {
            row[q] = complex64_t(accr[q], acci[q]);
        }
    }
}

// Shared body of the lanczos and knab merge kernels. They differ only in the
// interpolator, so it is passed as a template functor
// (img, nr, ntheta, x, y, nu) -> complex64_t: it inlines fully, leaving no
// indirect call or extra branch in the gather loop. ``nu`` is the local
// range-frequency demodulation (0 disables).

template<typename Interp>
static void ffbp_merge2_kernel_cpu(const complex64_t *img0, const complex64_t *img1,
        complex64_t *out, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, float m2_0, float m2_1,
        int alias, float alias_fmod,
        const float *dem, float dem_r_scale, float dem_theta_scale,
        int dem_nr, int dem_ntheta, int idr, int tb, Interp interp_2d) {
    float dri_buf[MERGE_CHUNK], dti_buf[MERGE_CHUNK];
    float rp_buf[MERGE_CHUNK], tp_buf[MERGE_CHUNK];
    float cs_buf[MERGE_CHUNK], sn_buf[MERGE_CHUNK];
    float accr[MERGE_CHUNK], acci[MERGE_CHUNK];

    const int nchunk = std::min(MERGE_CHUNK, Ntheta1 - tb);
    const float d = r1 + dr1 * idr;
    const float dz = sqrtf(z1*z1 + d*d);
    float zp_buf[MERGE_CHUNK], dzp_buf[MERGE_CHUNK];
    const bool has_dem = dem != nullptr;
    if (has_dem) {
        ffbp_merge2_dem_pass_cpu(dem, dem_r_scale, dem_theta_scale,
                dem_nr, dem_ntheta, d, z1, idr, tb, nchunk, zp_buf, dzp_buf);
    }

#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        accr[q] = 0.0f;
        acci[q] = 0.0f;
    }

    for (int id=0; id < 2; id++) {
        const complex64_t *img = id == 0 ? img0 : img1;
        if (has_dem) {
            ffbp_merge2_geom_pass_cpu<true>(d, dz, theta1, dtheta1, tb,
                    dorigin[id * 3 + 0], dorigin[id * 3 + 1], dorigin[id * 3 + 2],
                    z1, ref_phase, r0[id], dr[id], theta0[id], dtheta[id],
                    Nr[id], Ntheta[id], alias_fmod, idr, nchunk, zp_buf, dzp_buf,
                    dri_buf, dti_buf, rp_buf, tp_buf, cs_buf, sn_buf);
        } else {
            ffbp_merge2_geom_pass_cpu<false>(d, dz, theta1, dtheta1, tb,
                    dorigin[id * 3 + 0], dorigin[id * 3 + 1], dorigin[id * 3 + 2],
                    z1, ref_phase, r0[id], dr[id], theta0[id], dtheta[id],
                    Nr[id], Ntheta[id], alias_fmod, idr, nchunk, nullptr, nullptr,
                    dri_buf, dti_buf, rp_buf, tp_buf, cs_buf, sn_buf);
        }
        // Scalar pass: data-dependent interpolation gather.
        const float m2c = id == 0 ? m2_0 : m2_1;
        const float z0c = z1 + dorigin[id * 3 + 2];
        for (int q = 0; q < nchunk; q++) {
            const float dri = dri_buf[q];
            if (dri < 0.0f) {
                continue;
            }
            float nu = 0.0f;
            if (m2c != 0.0f) {
                const float rp = rp_buf[q];
                const float z0q = has_dem ? z0c - zp_buf[q] : z0c;
                const float rpz = sqrtf(z0q*z0q + rp*rp);
                nu = ffbp_merge2_range_fmod_cpu(m2c, rp, tp_buf[q], rpz,
                        ref_phase, dr[id]);
            }
            complex64_t v = interp_2d(img, Nr[id], Ntheta[id], dri, dti_buf[q], nu);
            accr[q] += v.real() * cs_buf[q] - v.imag() * sn_buf[q];
            acci[q] += v.real() * sn_buf[q] + v.imag() * cs_buf[q];
        }
    }
    apply_merge_alias(accr, acci, nchunk, alias, ref_phase, alias_fmod, dz, idr,
            has_dem ? dzp_buf : nullptr);
    complex64_t *out_row = out + (size_t)idr * Ntheta1 + tb;
#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        out_row[q] = complex64_t(accr[q], acci[q]);
    }
}

static void ffbp_merge2_kernel_lanczos_cpu(const complex64_t *img0, const complex64_t *img1,
        complex64_t *out, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, int order, int alias, float alias_fmod,
        const float *dem, float dem_r_scale, float dem_theta_scale,
        int dem_nr, int dem_ntheta, int idr, int tb) {
    ffbp_merge2_kernel_cpu(img0, img1, out, dorigin, ref_phase, r0, dr, theta0,
            dtheta, Nr, Ntheta, r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1,
            0.0f, 0.0f,
            alias, alias_fmod, dem, dem_r_scale, dem_theta_scale, dem_nr,
            dem_ntheta, idr, tb,
            [order](const complex64_t *img, int nr, int nt, float x, float y,
                    float) {
                return lanczos_interp_2d_cpu<complex64_t>(img, nr, nt, x, y, order);
            });
}

static void ffbp_merge2_kernel_knab_cpu(const complex64_t *img0, const complex64_t *img1,
        complex64_t *out, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, float m2_0, float m2_1,
        int order, float knab_v, int alias,
        float alias_fmod, const float *dem, float dem_r_scale,
        float dem_theta_scale, int dem_nr, int dem_ntheta, int idr, int tb) {
    const float knab_norm = knab_kernel_norm(order, knab_v);
    ffbp_merge2_kernel_cpu(img0, img1, out, dorigin, ref_phase, r0, dr, theta0,
            dtheta, Nr, Ntheta, r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1,
            m2_0, m2_1,
            alias, alias_fmod, dem, dem_r_scale, dem_theta_scale, dem_nr,
            dem_ntheta, idr, tb,
            [order, knab_v, knab_norm](const complex64_t *img, int nr, int nt,
                                       float x, float y, float nu) {
                return knab_interp_2d_fmod_cpu<complex64_t>(img, nr, nt, x, y, order,
                                                            knab_v, knab_norm, nu);
            });
}

template<int TAPS, class CTin = complex64_t>
static void ffbp_merge2_kernel_poly_cpu(const CTin *img0, const CTin *img1,
        void *out, int out_half, const float *dorigin,
        float ref_phase, const float *r0, const float *dr, const float *theta0,
        const float *dtheta, const int *Nr, const int *Ntheta, float r1, float dr1, float theta1,
        float dtheta1, int Nr1, int Ntheta1, float z1, float m2_0, float m2_1,
        const float *w_table,
        int alias, float alias_fmod, const float *dem, float dem_r_scale,
        float dem_theta_scale, int dem_nr, int dem_ntheta, int idr, int tb) {
    float dri_buf[MERGE_CHUNK], dti_buf[MERGE_CHUNK];
    float rp_buf[MERGE_CHUNK], tp_buf[MERGE_CHUNK];
    float cs_buf[MERGE_CHUNK], sn_buf[MERGE_CHUNK];
    float accr[MERGE_CHUNK], acci[MERGE_CHUNK];
    int ir_buf[MERGE_CHUNK], it_buf[MERGE_CHUNK];
    int pr_buf[MERGE_CHUNK], pt_buf[MERGE_CHUNK];

    const int nchunk = std::min(MERGE_CHUNK, Ntheta1 - tb);
    const float d = r1 + dr1 * idr;
    const float dz = sqrtf(z1*z1 + d*d);
    float zp_buf[MERGE_CHUNK], dzp_buf[MERGE_CHUNK];
    const bool has_dem = dem != nullptr;
    if (has_dem) {
        ffbp_merge2_dem_pass_cpu(dem, dem_r_scale, dem_theta_scale,
                dem_nr, dem_ntheta, d, z1, idr, tb, nchunk, zp_buf, dzp_buf);
    }

#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        accr[q] = 0.0f;
        acci[q] = 0.0f;
    }

    for (int id=0; id < 2; id++) {
        const CTin *img = id == 0 ? img0 : img1;
        if (has_dem) {
            ffbp_merge2_geom_pass_cpu<true>(d, dz, theta1, dtheta1, tb,
                    dorigin[id * 3 + 0], dorigin[id * 3 + 1], dorigin[id * 3 + 2],
                    z1, ref_phase, r0[id], dr[id], theta0[id], dtheta[id],
                    Nr[id], Ntheta[id], alias_fmod, idr, nchunk, zp_buf, dzp_buf,
                    dri_buf, dti_buf, rp_buf, tp_buf, cs_buf, sn_buf);
        } else {
            ffbp_merge2_geom_pass_cpu<false>(d, dz, theta1, dtheta1, tb,
                    dorigin[id * 3 + 0], dorigin[id * 3 + 1], dorigin[id * 3 + 2],
                    z1, ref_phase, r0[id], dr[id], theta0[id], dtheta[id],
                    Nr[id], Ntheta[id], alias_fmod, idr, nchunk, nullptr, nullptr,
                    dri_buf, dti_buf, rp_buf, tp_buf, cs_buf, sn_buf);
        }
        ffbp_merge2_table_index_pass_cpu<TAPS>(MERGE_INTERP_TABLE_PHASES,
                nchunk, dri_buf, dti_buf, ir_buf, it_buf, pr_buf, pt_buf);
        // Per-pixel pass: data-dependent interpolation gather.
        const float m2c = id == 0 ? m2_0 : m2_1;
        const float z0c = z1 + dorigin[id * 3 + 2];
        for (int q = 0; q < nchunk; q++) {
            if (dri_buf[q] < 0.0f) {
                continue;
            }
            float nu = 0.0f;
            if (m2c != 0.0f) {
                const float rp = rp_buf[q];
                const float z0q = has_dem ? z0c - zp_buf[q] : z0c;
                const float rpz = sqrtf(z0q*z0q + rp*rp);
                nu = ffbp_merge2_range_fmod_cpu(m2c, rp, tp_buf[q], rpz,
                        ref_phase, dr[id]);
            }
            complex64_t v = nu == 0.0f
                ? ffbp_merge2_table_taps_cpu<TAPS>(img, Nr[id], Ntheta[id],
                        ir_buf[q], it_buf[q],
                        w_table + (size_t)pr_buf[q] * TAPS,
                        w_table + (size_t)pt_buf[q] * TAPS)
                : ffbp_merge2_table_taps_fmod_cpu<TAPS>(img, Nr[id], Ntheta[id],
                        ir_buf[q], it_buf[q],
                        w_table + (size_t)pr_buf[q] * TAPS,
                        w_table + (size_t)pt_buf[q] * TAPS,
                        nu, dri_buf[q] - ir_buf[q]);
            accr[q] += v.real() * cs_buf[q] - v.imag() * sn_buf[q];
            acci[q] += v.real() * sn_buf[q] + v.imag() * cs_buf[q];
        }
    }
    apply_merge_alias(accr, acci, nchunk, alias, ref_phase, alias_fmod, dz, idr,
            has_dem ? dzp_buf : nullptr);
    merge2_store_row_cpu(out, out_half, (size_t)idr * Ntheta1 + tb,
            accr, acci, nchunk);
}

at::Tensor ffbp_merge2_lanczos_cpu(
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
    TORCH_CHECK(Nr0.dtype() == at::kInt);
    TORCH_CHECK(Ntheta0.dtype() == at::kInt);
    TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);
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
    const complex64_t* img0_ptr = img0_contig.data_ptr<complex64_t>();
    const complex64_t* img1_ptr = img1_contig.data_ptr<complex64_t>();
    complex64_t* out_ptr = out.data_ptr<complex64_t>();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CPU);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }


    omp_set_num_threads(omp_get_num_procs());

    const int ntchunks = (Ntheta1 + MERGE_CHUNK - 1) / MERGE_CHUNK;
#pragma omp parallel for collapse(2)
    for (int idr = 0; idr < Nr1; idr++) {
        for (int tc = 0; tc < ntchunks; tc++) {
            ffbp_merge2_kernel_lanczos_cpu(img0_ptr, img1_ptr, out_ptr, dorigin_ptr,
                    ref_phase, r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr,
                    r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1, order, alias, alias_fmod/kPI,
                    dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta,
                    idr, tc * MERGE_CHUNK);
        }
    }
    return out;
}

at::Tensor ffbp_merge2_knab_cpu(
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
    TORCH_CHECK(Nr0.dtype() == at::kInt);
    TORCH_CHECK(Ntheta0.dtype() == at::kInt);
    TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);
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
    const complex64_t* img0_ptr = img0_contig.data_ptr<complex64_t>();
    const complex64_t* img1_ptr = img1_contig.data_ptr<complex64_t>();
    complex64_t* out_ptr = out.data_ptr<complex64_t>();
    const float* r0_ptr = r0_contig.data_ptr<float>();
    const float* dr0_ptr = dr0_contig.data_ptr<float>();
    const float* theta0_ptr = theta0_contig.data_ptr<float>();
    const float* dtheta0_ptr = dtheta0_contig.data_ptr<float>();
    const int* Nr0_ptr = Nr0_contig.data_ptr<int>();
    const int* Ntheta0_ptr = Ntheta0_contig.data_ptr<int>();

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CPU);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }

    const float v = 1.0f - 1.0f / oversample;

    omp_set_num_threads(omp_get_num_procs());

    const int ntchunks = (Ntheta1 + MERGE_CHUNK - 1) / MERGE_CHUNK;
#pragma omp parallel for collapse(2)
    for (int idr = 0; idr < Nr1; idr++) {
        for (int tc = 0; tc < ntchunks; tc++) {
            ffbp_merge2_kernel_knab_cpu(img0_ptr, img1_ptr, out_ptr, dorigin_ptr,
                    ref_phase, r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr,
                    r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1,
                    (float)m2_0, (float)m2_1, order, v, alias, alias_fmod/kPI,
                    dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta,
                    idr, tc * MERGE_CHUNK);
        }
    }
    return out;
}

at::Tensor ffbp_merge2_poly_cpu(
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
    TORCH_CHECK(Nr0.dtype() == at::kInt);
    TORCH_CHECK(Ntheta0.dtype() == at::kInt);
    TORCH_CHECK(poly_coefs.dtype() == at::kFloat);
    TORCH_CHECK(order >= 2 && order <= 8,
        "ffbp_merge2_poly requires order in [2, 8], got ", order);
    TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);
    at::Tensor dorigin_contig = dorigin.contiguous();
    at::Tensor img0_contig = img0.contiguous();
    at::Tensor img1_contig = img1.contiguous();
    at::Tensor r0_contig = r0.contiguous();
    at::Tensor dr0_contig = dr0.contiguous();
    at::Tensor theta0_contig = theta0.contiguous();
    at::Tensor dtheta0_contig = dtheta0.contiguous();
    at::Tensor Nr0_contig = Nr0.contiguous();
    at::Tensor Ntheta0_contig = Ntheta0.contiguous();
    at::Tensor poly_coefs_contig = poly_coefs.contiguous();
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
    const float* coefs_ptr = poly_coefs_contig.data_ptr<float>();
    const int n_coefs = poly_coefs_contig.size(0);

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CPU);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }


    // Window capacity of the tap gather: order rounded up to even. Matches
    // the CUDA poly path's minimum image size.
    const int taps = (int)((order + 1) & ~(int64_t)1);
    for (int i = 0; i < 2; i++) {
        TORCH_CHECK(Nr0_ptr[i] >= taps && Ntheta0_ptr[i] >= taps,
            "ffbp_merge2_poly: input image ", i, " (", Nr0_ptr[i], "x",
            Ntheta0_ptr[i], ") smaller than interpolation window ", taps);
    }

    omp_set_num_threads(omp_get_num_procs());

    const int ntchunks = (Ntheta1 + MERGE_CHUNK - 1) / MERGE_CHUNK;

    TORCH_CHECK(n_coefs >= 4 && n_coefs <= 14,
        "ffbp_merge2_poly: n_coefs must be 4-14, got ", n_coefs);
    // The polynomial kernel is evaluated into a polyphase weight table once
    // per call; only the tap count needs a template dispatch for the
    // fixed-length gather. The CUDA path keeps the per-pixel polynomial
    // evaluation and its n_coefs dispatch.
    const std::vector<float> w_table = merge_interp_table(coefs_ptr, n_coefs,
            taps, (int)order, MERGE_INTERP_TABLE_PHASES);
    const float *w_table_ptr = w_table.data();

    #define LAUNCH_KERNEL(T, CTIN) \
        _Pragma("omp parallel for collapse(2) schedule(dynamic)") \
        for (int idr = 0; idr < Nr1; idr++) { \
            for (int tc = 0; tc < ntchunks; tc++) { \
                ffbp_merge2_kernel_poly_cpu<T, CTIN>( \
                        (const CTIN*)img0_vptr, (const CTIN*)img1_vptr, \
                        out_vptr, out_half, dorigin_ptr, \
                        ref_phase, r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr, \
                        r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1, \
                        (float)m2_0, (float)m2_1, w_table_ptr, \
                        alias, alias_fmod/kPI, \
                        dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta, idr, tc * MERGE_CHUNK); \
            } \
        }
    #define DISPATCH_TAPS(CTIN) \
    switch (taps) { \
        case 2: LAUNCH_KERNEL(2, CTIN); break; \
        case 4: LAUNCH_KERNEL(4, CTIN); break; \
        case 6: LAUNCH_KERNEL(6, CTIN); break; \
        case 8: LAUNCH_KERNEL(8, CTIN); break; \
    }
    if (img0.scalar_type() == at::kComplexFloat) {
        DISPATCH_TAPS(complex64_t)
    } else {
        DISPATCH_TAPS(c10::complex<c10::Half>)
    }
    #undef DISPATCH_TAPS
    #undef LAUNCH_KERNEL
    return out;
}

template<int TAPS, class CTin = complex64_t>
static void ffbp_merge2_kernel_poly_weighted_cpu(
        const CTin *img0, const CTin *img1,
        void *out, int out_half,
        float *w1_out,
        float *w2_out,
        const float *dorigin,
        float ref_phase,
        const float *r0, const float *dr, const float *theta0, const float *dtheta,
        const int *Nr, const int *Ntheta,
        float r1, float dr1, float theta1, float dtheta1, int Nr1, int Ntheta1,
        float z1, float m2_0, float m2_1,
        const float *w_table, int alias, float alias_fmod,
        const float *w1_map0, const float *w2_map0,
        float w_r0_0, float w_dr0, float w_theta0_0, float w_dtheta0,
        int w_nr0, int w_ntheta0,
        const float *w1_map1, const float *w2_map1,
        float w_r0_1, float w_dr1, float w_theta0_1, float w_dtheta1,
        int w_nr1, int w_ntheta1,
        int output_weight_decimation, const float *dem, float dem_r_scale,
        float dem_theta_scale, int dem_nr, int dem_ntheta, int idr, int tb) {
    float dri_buf[MERGE_CHUNK], dti_buf[MERGE_CHUNK];
    float rp_buf[MERGE_CHUNK], tp_buf[MERGE_CHUNK];
    float cs_buf[MERGE_CHUNK], sn_buf[MERGE_CHUNK];
    float accr[MERGE_CHUNK], acci[MERGE_CHUNK];
    float accw1[MERGE_CHUNK], accw2[MERGE_CHUNK];
    int ir_buf[MERGE_CHUNK], it_buf[MERGE_CHUNK];
    int pr_buf[MERGE_CHUNK], pt_buf[MERGE_CHUNK];

    const int nchunk = std::min(MERGE_CHUNK, Ntheta1 - tb);
    const float d = r1 + dr1 * idr;
    const float dz = sqrtf(z1*z1 + d*d);
    float zp_buf[MERGE_CHUNK], dzp_buf[MERGE_CHUNK];
    const bool has_dem = dem != nullptr;
    if (has_dem) {
        ffbp_merge2_dem_pass_cpu(dem, dem_r_scale, dem_theta_scale,
                dem_nr, dem_ntheta, d, z1, idr, tb, nchunk, zp_buf, dzp_buf);
    }

    const float *w1_maps[2] = {w1_map0, w1_map1};
    const float *w2_maps[2] = {w2_map0, w2_map1};
    const float w_r0[2] = {w_r0_0, w_r0_1};
    const float w_dr[2] = {w_dr0, w_dr1};
    const float w_theta0[2] = {w_theta0_0, w_theta0_1};
    const float w_dtheta[2] = {w_dtheta0, w_dtheta1};
    const int w_nr[2] = {w_nr0, w_nr1};
    const int w_ntheta[2] = {w_ntheta0, w_ntheta1};

#pragma omp simd
    for (int q = 0; q < nchunk; q++) {
        accr[q] = 0.0f;
        acci[q] = 0.0f;
        accw1[q] = 0.0f;
        accw2[q] = 0.0f;
    }

    for (int id=0; id < 2; id++) {
        const CTin *img = id == 0 ? img0 : img1;
        if (has_dem) {
            ffbp_merge2_geom_pass_cpu<true>(d, dz, theta1, dtheta1, tb,
                    dorigin[id * 3 + 0], dorigin[id * 3 + 1], dorigin[id * 3 + 2],
                    z1, ref_phase, r0[id], dr[id], theta0[id], dtheta[id],
                    Nr[id], Ntheta[id], alias_fmod, idr, nchunk, zp_buf, dzp_buf,
                    dri_buf, dti_buf, rp_buf, tp_buf, cs_buf, sn_buf);
        } else {
            ffbp_merge2_geom_pass_cpu<false>(d, dz, theta1, dtheta1, tb,
                    dorigin[id * 3 + 0], dorigin[id * 3 + 1], dorigin[id * 3 + 2],
                    z1, ref_phase, r0[id], dr[id], theta0[id], dtheta[id],
                    Nr[id], Ntheta[id], alias_fmod, idr, nchunk, nullptr, nullptr,
                    dri_buf, dti_buf, rp_buf, tp_buf, cs_buf, sn_buf);
        }
        ffbp_merge2_table_index_pass_cpu<TAPS>(MERGE_INTERP_TABLE_PHASES,
                nchunk, dri_buf, dti_buf, ir_buf, it_buf, pr_buf, pt_buf);
        // Per-pixel pass: data-dependent interpolation and weight map gathers.
        const float m2c = id == 0 ? m2_0 : m2_1;
        const float z0c = z1 + dorigin[id * 3 + 2];
        for (int q = 0; q < nchunk; q++) {
            if (dri_buf[q] < 0.0f) {
                continue;
            }
            float nu = 0.0f;
            if (m2c != 0.0f) {
                const float rp = rp_buf[q];
                const float z0q = has_dem ? z0c - zp_buf[q] : z0c;
                const float rpz = sqrtf(z0q*z0q + rp*rp);
                nu = ffbp_merge2_range_fmod_cpu(m2c, rp, tp_buf[q], rpz,
                        ref_phase, dr[id]);
            }
            complex64_t v = nu == 0.0f
                ? ffbp_merge2_table_taps_cpu<TAPS>(img, Nr[id], Ntheta[id],
                        ir_buf[q], it_buf[q],
                        w_table + (size_t)pr_buf[q] * TAPS,
                        w_table + (size_t)pt_buf[q] * TAPS)
                : ffbp_merge2_table_taps_fmod_cpu<TAPS>(img, Nr[id], Ntheta[id],
                        ir_buf[q], it_buf[q],
                        w_table + (size_t)pr_buf[q] * TAPS,
                        w_table + (size_t)pt_buf[q] * TAPS,
                        nu, dri_buf[q] - ir_buf[q]);

            const float vr = v.real() * cs_buf[q] - v.imag() * sn_buf[q];
            const float vi = v.real() * sn_buf[q] + v.imag() * cs_buf[q];

            float w1 = 0.0f;
            float w2 = 0.0f;
            if (w1_maps[id] != nullptr && w2_maps[id] != nullptr) {
                const float w_ri = (rp_buf[q] - w_r0[id]) / w_dr[id];
                const float w_ti = (tp_buf[q] - w_theta0[id]) / w_dtheta[id];

                const int w_ri_int = std::max(0, std::min((int)w_ri, w_nr[id] - 2));
                const int w_ti_int = std::max(0, std::min((int)w_ti, w_ntheta[id] - 2));
                const float w_ri_frac = std::max(0.0f, std::min(w_ri - (float)w_ri_int, 1.0f));
                const float w_ti_frac = std::max(0.0f, std::min(w_ti - (float)w_ti_int, 1.0f));

                w1 = interp2d<float>(w1_maps[id], w_nr[id], w_ntheta[id],
                                     w_ri_int, w_ri_frac, w_ti_int, w_ti_frac);
                w2 = interp2d<float>(w2_maps[id], w_nr[id], w_ntheta[id],
                                     w_ri_int, w_ri_frac, w_ti_int, w_ti_frac);
            }

            if (w1 > 0.0f && w2 > 0.0f) {
                accr[q] += vr;
                acci[q] += vi;
                accw1[q] += w1;
                accw2[q] += w2;
            } else if (w1_maps[id] == nullptr) {
                accr[q] += vr;
                acci[q] += vi;
            }
        }
    }

    // Normalize only at final output (when no weight maps are emitted).
    if (w1_out == nullptr) {
#pragma omp simd
        for (int q = 0; q < nchunk; q++) {
            const float scale = accw2[q] > 0.0f ? accw1[q] / accw2[q] : 1.0f;
            accr[q] *= scale;
            acci[q] *= scale;
        }
    }

    apply_merge_alias(accr, acci, nchunk, alias, ref_phase, alias_fmod, dz, idr,
            has_dem ? dzp_buf : nullptr);
    merge2_store_row_cpu(out, out_half, (size_t)idr * Ntheta1 + tb,
            accr, acci, nchunk);

    const int dec = output_weight_decimation;
    if (w1_out != nullptr && idr % dec == 0) {
        const int out_ntheta_dec = (Ntheta1 + dec - 1) / dec;
        float *w1_row = w1_out + (size_t)(idr / dec) * out_ntheta_dec;
        float *w2_row = w2_out + (size_t)(idr / dec) * out_ntheta_dec;
        for (int q = 0; q < nchunk; q++) {
            const int idtheta = tb + q;
            if (idtheta % dec == 0) {
                w1_row[idtheta / dec] = accw1[q];
                w2_row[idtheta / dec] = accw2[q];
            }
        }
    }
}

std::vector<at::Tensor> ffbp_merge2_poly_weighted_cpu(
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
          const at::Tensor &w1_map0,
          const at::Tensor &w2_map0,
          double w_r0_0, double w_dr0, double w_theta0_0, double w_dtheta0,
          int64_t w_nr0, int64_t w_ntheta0,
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
    TORCH_CHECK(Nr0.dtype() == at::kInt);
    TORCH_CHECK(Ntheta0.dtype() == at::kInt);
    TORCH_CHECK(poly_coefs.dtype() == at::kFloat);
    TORCH_CHECK(order >= 2 && order <= 8,
        "ffbp_merge2_poly_weighted requires order in [2, 8], got ", order);
    TORCH_INTERNAL_ASSERT(img0.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);

    bool has_weight0 = w1_map0.defined() && w1_map0.numel() > 0 && w2_map0.defined() && w2_map0.numel() > 0;
    bool has_weight1 = w1_map1.defined() && w1_map1.numel() > 0 && w2_map1.defined() && w2_map1.numel() > 0;

    at::Tensor dorigin_contig = dorigin.contiguous();
    at::Tensor img0_contig = img0.contiguous();
    at::Tensor img1_contig = img1.contiguous();
    at::Tensor r0_contig = r0.contiguous();
    at::Tensor dr0_contig = dr0.contiguous();
    at::Tensor theta0_contig = theta0.contiguous();
    at::Tensor dtheta0_contig = dtheta0.contiguous();
    at::Tensor Nr0_contig = Nr0.contiguous();
    at::Tensor Ntheta0_contig = Ntheta0.contiguous();
    at::Tensor poly_coefs_contig = poly_coefs.contiguous();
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
    const float* coefs_ptr = poly_coefs_contig.data_ptr<float>();
    const int n_coefs = poly_coefs_contig.size(0);

    at::Tensor w1_map0_contig, w2_map0_contig, w1_map1_contig, w2_map1_contig;
    const float* w1_map0_ptr = nullptr;
    const float* w2_map0_ptr = nullptr;
    const float* w1_map1_ptr = nullptr;
    const float* w2_map1_ptr = nullptr;
    if (has_weight0) {
        TORCH_CHECK(w1_map0.dtype() == at::kFloat);
        TORCH_CHECK(w2_map0.dtype() == at::kFloat);
        w1_map0_contig = w1_map0.contiguous();
        w2_map0_contig = w2_map0.contiguous();
        w1_map0_ptr = w1_map0_contig.data_ptr<float>();
        w2_map0_ptr = w2_map0_contig.data_ptr<float>();
    }
    if (has_weight1) {
        TORCH_CHECK(w1_map1.dtype() == at::kFloat);
        TORCH_CHECK(w2_map1.dtype() == at::kFloat);
        w1_map1_contig = w1_map1.contiguous();
        w2_map1_contig = w2_map1.contiguous();
        w1_map1_ptr = w1_map1_contig.data_ptr<float>();
        w2_map1_ptr = w2_map1_contig.data_ptr<float>();
    }

    at::Tensor w1_out, w2_out;
    float* w1_out_ptr = nullptr;
    float* w2_out_ptr = nullptr;
    int dec = output_weight_decimation > 0 ? output_weight_decimation : 1;
    if (output_weight_map) {
        int64_t out_nr_dec = (Nr1 + dec - 1) / dec;
        int64_t out_ntheta_dec = (Ntheta1 + dec - 1) / dec;
        w1_out = torch::empty({out_nr_dec, out_ntheta_dec},
                torch::TensorOptions().dtype(at::kFloat).device(img0.device()));
        w2_out = torch::empty({out_nr_dec, out_ntheta_dec},
                torch::TensorOptions().dtype(at::kFloat).device(img0.device()));
        w1_out_ptr = w1_out.data_ptr<float>();
        w2_out_ptr = w2_out.data_ptr<float>();
    }

    const float ref_phase = 4.0f * fc / kC0;
    const float* dem_ptr = nullptr;
    at::Tensor dem_contig;
    float dem_r_scale = 0.0f, dem_theta_scale = 0.0f;
    int dem_nr = 0, dem_ntheta = 0;
    if (dem.defined()) {
        TORCH_CHECK(dem.dtype() == at::kFloat);
        TORCH_CHECK(dem.dim() == 2);
        TORCH_INTERNAL_ASSERT(dem.device().type() == at::DeviceType::CPU);
        dem_contig = dem.contiguous();
        dem_ptr = dem_contig.data_ptr<float>();
        dem_nr = dem_contig.size(0);
        dem_ntheta = dem_contig.size(1);
        dem_r_scale = (float)dem_nr / Nr1;
        dem_theta_scale = (float)dem_ntheta / Ntheta1;
    }


    // Window capacity of the tap gather: order rounded up to even. Matches
    // the CUDA poly path's minimum image size.
    const int taps = (int)((order + 1) & ~(int64_t)1);
    for (int i = 0; i < 2; i++) {
        TORCH_CHECK(Nr0_ptr[i] >= taps && Ntheta0_ptr[i] >= taps,
            "ffbp_merge2_poly_weighted: input image ", i, " (", Nr0_ptr[i], "x",
            Ntheta0_ptr[i], ") smaller than interpolation window ", taps);
    }

    omp_set_num_threads(omp_get_num_procs());

    const int ntchunks = (Ntheta1 + MERGE_CHUNK - 1) / MERGE_CHUNK;

    TORCH_CHECK(n_coefs >= 4 && n_coefs <= 14,
        "ffbp_merge2_poly_weighted: n_coefs must be 4-14, got ", n_coefs);
    // The polynomial kernel is evaluated into a polyphase weight table once
    // per call; only the tap count needs a template dispatch for the
    // fixed-length gather. The CUDA path keeps the per-pixel polynomial
    // evaluation and its n_coefs dispatch.
    const std::vector<float> w_table = merge_interp_table(coefs_ptr, n_coefs,
            taps, (int)order, MERGE_INTERP_TABLE_PHASES);
    const float *w_table_ptr = w_table.data();

    #define LAUNCH_KERNEL(T, CTIN) \
        _Pragma("omp parallel for collapse(2) schedule(dynamic)") \
        for (int idr = 0; idr < Nr1; idr++) { \
            for (int tc = 0; tc < ntchunks; tc++) { \
                ffbp_merge2_kernel_poly_weighted_cpu<T, CTIN>( \
                        (const CTIN*)img0_vptr, (const CTIN*)img1_vptr, \
                        out_vptr, out_half, w1_out_ptr, w2_out_ptr, dorigin_ptr, ref_phase, \
                        r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr, \
                        r1, dr1, theta1, dtheta1, Nr1, Ntheta1, z1, \
                        (float)m2_0, (float)m2_1, w_table_ptr, \
                        alias, alias_fmod/kPI, \
                        w1_map0_ptr, w2_map0_ptr, w_r0_0, w_dr0, w_theta0_0, w_dtheta0, w_nr0, w_ntheta0, \
                        w1_map1_ptr, w2_map1_ptr, w_r0_1, w_dr1, w_theta0_1, w_dtheta1, w_nr1, w_ntheta1, \
                        dec, dem_ptr, dem_r_scale, dem_theta_scale, dem_nr, dem_ntheta, idr, tc * MERGE_CHUNK); \
            } \
        }
    #define DISPATCH_TAPS(CTIN) \
    switch (taps) { \
        case 2: LAUNCH_KERNEL(2, CTIN); break; \
        case 4: LAUNCH_KERNEL(4, CTIN); break; \
        case 6: LAUNCH_KERNEL(6, CTIN); break; \
        case 8: LAUNCH_KERNEL(8, CTIN); break; \
    }
    if (img0.scalar_type() == at::kComplexFloat) {
        DISPATCH_TAPS(complex64_t)
    } else {
        DISPATCH_TAPS(c10::complex<c10::Half>)
    }
    #undef DISPATCH_TAPS
    #undef LAUNCH_KERNEL

    std::vector<at::Tensor> ret;
    ret.push_back(out);
    ret.push_back(w1_out);
    ret.push_back(w2_out);
    return ret;
}

template<typename T>
static void polar_to_cart_kernel_lanczos_cpu(const T *img, T
        *out, const float *origin, float rotation, float rs, float rc,
        float ref_phase, float r0,
        float dr, float theta0, float dtheta, int Nr, int Ntheta, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float alias_fmod, int order,
        const GridCarrier &gc, int id1, int idbatch) {
    const int idy = id1 % Ny;
    const int idx = id1 / Ny;

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float x = x0 + dx * idx;
    const float y = y0 + dy * idy;
    const float d = sqrtf((x-orig0)*(x-orig0) + (y-orig1)*(y-orig1));
    const float dz = sqrtf(d*d + orig2*orig2);
    float t = (y - orig1) / d; // Sin of angle
    float tc = (x - orig0) / d; // Cos of angle
    float cosa = t*rs  + tc*rc;
    if (rotation != 0.0f) {
        t = rc * t - rs * tc;
    }
    const float dri = (d - r0) / dr;
    const float dti = (t - theta0) / dtheta;

    const int dri_int = dri;
    const int dti_int = dti;

    if (cosa >= 0 && dri >= 0.0f && dri_int < Nr-1 && dti >= 0.0f && dti_int < Ntheta-1) {
        T v = lanczos_interp_2d_cpu<T>(
                &img[idbatch * Nr * Ntheta], Nr, Ntheta, dri, dti, order);
        if constexpr (std::is_same_v<T, complex64_t>) {
            float ref_sin, ref_cos;
            grid_carrier_sincospi(gc, x, orig0, y, orig1, orig2, &ref_sin, &ref_cos);
            complex64_t ref = {ref_cos, ref_sin};
            out[idbatch * Nx * Ny + idx*Ny + idy] = v * ref;
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = v;
        }
    } else {
        if constexpr (std::is_same_v<T, complex64_t>) {
            out[idbatch * Nx * Ny + idx*Ny + idy] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nx * Ny + idx*Ny + idy] = 0.0f;
        }
    }
}

at::Tensor polar_to_cart_lanczos_cpu(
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
    TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CPU);
    at::Tensor origin_contig = origin.contiguous();
    at::Tensor img_contig = img.contiguous();
    at::Tensor out = torch::empty({nbatch, Nx, Ny}, img_contig.options());
    const float* origin_ptr = origin_contig.data_ptr<float>();

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, 1.0);

    omp_set_num_threads(omp_get_num_procs());

    // See polar_to_cart_linear_cpu: dispatch and trig hoisted out of the
    // hot loop.
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);

    if (img.dtype() == at::kComplexFloat) {
        const complex64_t* img_ptr = img_contig.data_ptr<complex64_t>();
        complex64_t* out_ptr = out.data_ptr<complex64_t>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nx * Ny; id1++) {
                polar_to_cart_kernel_lanczos_cpu<complex64_t>(
                        img_ptr, out_ptr, origin_ptr, rotation, rs, rc, ref_phase,
                        r0, dr, theta0, dtheta, Nr, Ntheta,
                        x0, dx, y0, dy, Nx, Ny, alias_fmod/kPI, order, gc, id1, idbatch);
            }
        }
    } else {
        const float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nx * Ny; id1++) {
                polar_to_cart_kernel_lanczos_cpu<float>(
                        img_ptr, out_ptr, origin_ptr, rotation, rs, rc, ref_phase,
                        r0, dr, theta0, dtheta, Nr, Ntheta,
                        x0, dx, y0, dy, Nx, Ny, alias_fmod/kPI, order, gc, id1, idbatch);
            }
        }
    }
    return out;
}

// Inverse of polar_to_cart_kernel_lanczos_cpu. See
// cart_to_polar_kernel_linear_cpu for why every tap is demodulated with its
// own carrier: the phase varies in both dimensions so the window does not
// factorize into cached per-row weights like lanczos_interp_2d_cpu.
template<typename T>
static void cart_to_polar_kernel_lanczos_cpu(const T *img, T *out,
        const float *origin, float rs, float rc, float ref_phase, float x0,
        float dx, float y0, float dy, int Nx, int Ny, float r0, float dr,
        float theta0, float dtheta, int Nr, int Ntheta, float alias_fmod,
        int order, const GridCarrier &gc, int id1, int idbatch) {
    const int idtheta = id1 % Ntheta;
    const int idr = id1 / Ntheta;

    const float orig0 = origin[idbatch * 3 + 0];
    const float orig1 = origin[idbatch * 3 + 1];
    const float orig2 = origin[idbatch * 3 + 2];
    const float d = r0 + dr * idr;
    const float t = theta0 + dtheta * idtheta;
    const float cost = sqrtf(1.0f - t*t);
    const float sina = rc * t + rs * cost;
    const float cosa = rc * cost - rs * t;
    const float x = orig0 + d * cosa;
    const float y = orig1 + d * sina;
    const float xi = (x - x0) / dx;
    const float yi = (y - y0) / dy;

    const int xi_int = xi;
    const int yi_int = yi;

    if (t >= -1.0f && t <= 1.0f && xi >= 0.0f && xi_int < Nx-1 && yi >= 0.0f && yi_int < Ny-1) {
        if constexpr (std::is_same_v<T, complex64_t>) {
            const float a = 0.5f * order;
            const int start_x = std::max(0, (int)ceilf(xi - a));
            const int end_x = std::min(Nx-1, (int)floorf(xi + a));
            const int start_y = std::max(0, (int)ceilf(yi - a));
            const int end_y = std::min(Ny-1, (int)floorf(yi + a));
            const int ny_count = std::min(end_y - start_y + 1, INTERP_MAX_TAPS);
            float wy[INTERP_MAX_TAPS];
            for (int j = 0; j < ny_count; j++) {
                wy[j] = lanczos_kernel(yi - (start_y + j), a);
            }
            complex64_t sum = {0.0f, 0.0f};
            for (int i = start_x; i <= end_x; i++) {
                const float wx = lanczos_kernel(xi - i, a);
                const float xk = x0 + dx * i;
                const float xk2 = (xk-orig0)*(xk-orig0);
                const complex64_t *row = &img[idbatch * Nx * Ny + i*Ny + start_y];
                complex64_t row_sum = {0.0f, 0.0f};
                for (int j = 0; j < ny_count; j++) {
                    const float yk = y0 + dy * (start_y + j);
                    const float dk = sqrtf(xk2 + (yk-orig1)*(yk-orig1));
                    const float dzk = sqrtf(dk*dk + orig2*orig2);
                    float ref_sin, ref_cos;
                    grid_carrier_sincospi(gc, xk, orig0, yk, orig1, orig2, &ref_sin, &ref_cos);
                    const complex64_t ref = {ref_cos, ref_sin};
                    row_sum += wy[j] * ref * row[j];
                }
                sum += wx * row_sum;
            }
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = sum;
        } else {
            T v = lanczos_interp_2d_cpu<T>(
                    &img[idbatch * Nx * Ny], Nx, Ny, xi, yi, order);
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = v;
        }
    } else {
        if constexpr (std::is_same_v<T, complex64_t>) {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = {0.0f, 0.0f};
        } else {
            out[idbatch * Nr * Ntheta + idr*Ntheta + idtheta] = 0.0f;
        }
    }
}

at::Tensor cart_to_polar_lanczos_cpu(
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
    TORCH_INTERNAL_ASSERT(img.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(origin.device().type() == at::DeviceType::CPU);
    at::Tensor origin_contig = origin.contiguous();
    at::Tensor img_contig = img.contiguous();
    at::Tensor out = torch::empty({nbatch, Nr, Ntheta}, img_contig.options());
    const float* origin_ptr = origin_contig.data_ptr<float>();

    const float ref_phase = 4.0f * fc / kC0;
    const GridCarrier gc = make_grid_carrier(fc, alias_fmod, r0, dr, -1.0);

    omp_set_num_threads(omp_get_num_procs());

    // See polar_to_cart_linear_cpu: dispatch and trig hoisted out of the
    // hot loop.
    const float rs = sinf(rotation);
    const float rc = cosf(rotation);

    if (img.dtype() == at::kComplexFloat) {
        const complex64_t* img_ptr = img_contig.data_ptr<complex64_t>();
        complex64_t* out_ptr = out.data_ptr<complex64_t>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nr * Ntheta; id1++) {
                cart_to_polar_kernel_lanczos_cpu<complex64_t>(
                        img_ptr, out_ptr, origin_ptr, rs, rc, ref_phase,
                        x0, dx, y0, dy, Nx, Ny,
                        r0, dr, theta0, dtheta, Nr, Ntheta,
                        alias_fmod/kPI, order, gc, id1, idbatch);
            }
        }
    } else {
        const float* img_ptr = img_contig.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
#pragma omp parallel for collapse(2)
        for(int idbatch = 0; idbatch < nbatch; idbatch++) {
            for(int id1 = 0; id1 < Nr * Ntheta; id1++) {
                cart_to_polar_kernel_lanczos_cpu<float>(
                        img_ptr, out_ptr, origin_ptr, rs, rc, ref_phase,
                        x0, dx, y0, dy, Nx, Ny,
                        r0, dr, theta0, dtheta, Nr, Ntheta,
                        alias_fmod/kPI, order, gc, id1, idbatch);
            }
        }
    }
    return out;
}

static void ffbp_tx_power_merge2_kernel_cpu(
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
          int out_psi,
          int idx) {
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

at::Tensor ffbp_tx_power_merge2_cpu(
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
    TORCH_INTERNAL_ASSERT(acc0.device().type() == at::DeviceType::CPU);
    TORCH_INTERNAL_ASSERT(dorigin.device().type() == at::DeviceType::CPU);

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

    omp_set_num_threads(omp_get_num_procs());

#pragma omp parallel for
    for(int idx = 0; idx < Nr1 * Ntheta1; idx++) {
        ffbp_tx_power_merge2_kernel_cpu(
                acc0_ptr, acc1_ptr, out_ptr, dorigin_ptr,
                r0_ptr, dr0_ptr, theta0_ptr, dtheta0_ptr, Nr0_ptr, Ntheta0_ptr,
                r1, dr1, theta1, dtheta1, Nr1, Ntheta1,
                static_cast<float>(altitude),
                static_cast<int>(in_psi), static_cast<int>(out_psi), idx);
    }
    return out;
}

// Registers CPU implementations
TORCH_LIBRARY_IMPL(torchbp, CPU, m) {
  m.impl("polar_interp_linear", &polar_interp_linear_cpu);
  m.impl("polar_interp_lanczos", &polar_interp_lanczos_cpu);
  m.impl("polar_interp_linear_grad", &polar_interp_linear_grad_cpu);
  m.impl("polar_to_cart_linear", &polar_to_cart_linear_cpu);
  m.impl("polar_to_cart_linear_grad", &polar_to_cart_linear_grad_cpu);
  m.impl("polar_to_cart_lanczos", &polar_to_cart_lanczos_cpu);
  m.impl("cart_to_polar_linear", &cart_to_polar_linear_cpu);
  m.impl("cart_to_polar_linear_grad", &cart_to_polar_linear_grad_cpu);
  m.impl("cart_to_polar_lanczos", &cart_to_polar_lanczos_cpu);
  m.impl("ffbp_merge2_lanczos", &ffbp_merge2_lanczos_cpu);
  m.impl("ffbp_merge2_knab", &ffbp_merge2_knab_cpu);
  m.impl("ffbp_merge2_poly", &ffbp_merge2_poly_cpu);
  m.impl("ffbp_merge2_poly_weighted", &ffbp_merge2_poly_weighted_cpu);
  m.impl("ffbp_tx_power_merge2", &ffbp_tx_power_merge2_cpu);
}

}
