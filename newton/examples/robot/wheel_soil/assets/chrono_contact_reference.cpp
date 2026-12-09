// Extracted verbatim from local Chrono SCMGpuKernels.hip.cpp; only __device__ removed.
// BSD-3-Clause: see LICENSE_CHRONO. Source SHA256: c69a7d511efc6082b2f42106522d7cb337a93e519558caeab14a3eba52b43e30
#include <cmath>
#include <iostream>
#include <iomanip>
struct SoilParamsDev {
    double bekker_kphi;
    double bekker_kc;
    double bekker_n;
    double mohr_cohesion;
    double mohr_mu;
    double janosi_shear;
    double elastic_k;
    double damping_r;
    double area;
    double dt;
};

struct HitInputDev {
    double level_initial;
    double level;
    double sinkage_plastic;
    double kshear;
    double sigma_yield;
    double normal_z;
    double hit_level;
    double patch_oob;
    double vn;
    double vt;
    double nx, ny, nz;
    double tx, ty, tz;
    double px, py, pz;
    double bx, by, bz;
    double c_cohesion;
    double c_mu;
    double c_janosi;
    double area_ratio;
    int body_id;
    int grid_ix;
    int grid_iy;
    int active;
};

struct HitOutputDev {
    double level;
    double sinkage;
    double sinkage_plastic;
    double sinkage_elastic;
    double sigma;
    double sigma_yield;
    double kshear;
    double tau;
    double step_plastic_flow;
    double fn_x, fn_y, fn_z;
    double ft_x, ft_y, ft_z;
    int active;
};

void scm_compute_one(const SoilParamsDev& s, const HitInputDev& in, HitOutputDev& out) {
    out = {};
    if (!in.active) {
        out.active = 0;
        return;
    }

    const double ca = in.normal_z;
    const double p_hit_offset = ca * (in.level_initial - in.hit_level);

    double sigma = s.elastic_k * (p_hit_offset - in.sinkage_plastic);
    if (sigma < 0.0) {
        out.active = 0;
        out.sigma = 0.0;
        return;
    }

    const double level = in.hit_level;
    const double sinkage = p_hit_offset;
    double sinkage_plastic = in.sinkage_plastic;
    double kshear = in.kshear;
    double sigma_yield = in.sigma_yield;

    kshear += in.vt * s.dt;

    double step_plastic_flow = 0.0;
    if (sigma > sigma_yield) {
        sigma = (in.patch_oob * s.bekker_kc + s.bekker_kphi) * pow(sinkage, s.bekker_n);
        sigma_yield = sigma;
        const double old_plastic = sinkage_plastic;
        sinkage_plastic = sinkage - sigma / s.elastic_k;
        step_plastic_flow = (sinkage_plastic - old_plastic) / s.dt;
    }

    const double sinkage_elastic = sinkage - sinkage_plastic;
    sigma += -in.vn * s.damping_r;

    const double tau_max = s.mohr_cohesion + sigma * s.mohr_mu;
    const double tau_soil = tau_max * (1.0 - exp(-(kshear / s.janosi_shear)));

    double tau = tau_soil;
    if (in.area_ratio > 0.0 && in.c_janosi > 0.0) {
        const double c_tau_max = in.c_cohesion + sigma * in.c_mu;
        const double c_tau = c_tau_max * (1.0 - exp(-(kshear / in.c_janosi)));
        tau = (1.0 - in.area_ratio) * tau_soil + in.area_ratio * c_tau;
    }

    const double fn_scale = s.area * sigma;
    const double ft_scale = s.area * tau;

    out.level = level;
    out.sinkage = sinkage;
    out.sinkage_plastic = sinkage_plastic;
    out.sinkage_elastic = sinkage_elastic;
    out.sigma = sigma;
    out.sigma_yield = sigma_yield;
    out.kshear = kshear;
    out.tau = tau;
    out.step_plastic_flow = step_plastic_flow;
    out.active = 1;

    out.fn_x = in.nx * fn_scale;
    out.fn_y = in.ny * fn_scale;
    out.fn_z = in.nz * fn_scale;
    out.ft_x = in.tx * ft_scale;
    out.ft_y = in.ty * ft_scale;
    out.ft_z = in.tz * ft_scale;
}


int main() {
    SoilParamsDev s{5.301e6,1.02e5,.793,1.3e3,std::tan(31.1*std::acos(-1)/180),.012,2e8,3e4,.0025,.0002};
    HitInputDev in{};
    double sinkage;
    std::cout << std::setprecision(17);
    while(std::cin >> sinkage >> in.sinkage_plastic >> in.sigma_yield >> in.kshear >> in.vn >> in.vt >> in.patch_oob) {
        in.level_initial=0; in.hit_level=-sinkage; in.normal_z=1; in.nz=1; in.tx=1; in.active=1;
        HitOutputDev out{}; scm_compute_one(s,in,out);
        std::cout << out.sigma << ' ' << out.tau << ' ' << out.sinkage_plastic << ' ' << out.sigma_yield << ' ' << out.kshear << '\n';
    }
}
