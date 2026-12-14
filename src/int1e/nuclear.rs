//! Nuclear attraction integral <i|V_nuc|j> = Σ_A Z_A <i|1/|r-R_A||j>.
//!
//! Uses a 1-centre Rys quadrature (Boys function) approach.
//! Follows libcint's `CINTg1e_nuc` logic.

use std::f64::consts::PI;
use crate::types::{
    AtmSlot, BasSlot, Env, SQRTPI, common_fac_sp, cart_comp_l, ncart,
    ATM_SLOTS,
};
use crate::rys::rys_roots;

const POINT_NUC: i32 = 1;

/// Compute nuclear attraction integrals `<i|V|j>` for shell pair `(shls[0], shls[1])`.
///
/// `out` has shape `[nfi*nctr_i × nfj*nctr_j]` in column-major order.
pub fn int1e_nuc_cart(
    out:  *mut f64,
    dims: *const i32,
    shls: *const i32,
    atm:  *const i32,
    natm: i32,
    bas:  *const i32,
    nbas: i32,
    env:  *const f64,
) -> i32 {
    unsafe {
        let shls = std::slice::from_raw_parts(shls, 2);
        let ev   = Env::from_raw(env, 10000);
        let i_sh  = shls[0] as usize;
        let j_sh  = shls[1] as usize;
        let bi    = BasSlot::from_raw(bas, i_sh);
        let bj    = BasSlot::from_raw(bas, j_sh);

        let i_l    = bi.ang_of();
        let j_l    = bj.ang_of();
        let nfi    = ncart(i_l);
        let nfj    = ncart(j_l);
        let nprim_i = bi.nprim_of();
        let nprim_j = bj.nprim_of();
        let nctr_i  = bi.nctr_of();
        let nctr_j  = bj.nctr_of();

        let ai_s = AtmSlot::from_raw(atm, bi.atom_of());
        let aj_s = AtmSlot::from_raw(atm, bj.atom_of());
        let ri = ev.coords(ai_s.ptr_coord());
        let rj = ev.coords(aj_s.ptr_coord());

        let expi = ev.exps(bi.ptr_exp(), nprim_i);
        let expj = ev.exps(bj.ptr_exp(), nprim_j);
        let coei = ev.coeffs(bi.ptr_coeff(), nprim_i, nctr_i);
        let coej = ev.coeffs(bj.ptr_coeff(), nprim_j, nctr_j);

        let rirj = [ri[0]-rj[0], ri[1]-rj[1], ri[2]-rj[2]];
        let r2ij = rirj[0]*rirj[0] + rirj[1]*rirj[1] + rirj[2]*rirj[2];

        let out_ni: usize;
        let out_nj: usize;
        if dims.is_null() {
            out_ni = nfi * nctr_i;
            out_nj = nfj * nctr_j;
        } else {
            let d = std::slice::from_raw_parts(dims, 2);
            out_ni = d[0] as usize;
            out_nj = d[1] as usize;
        }
        let out_sl = std::slice::from_raw_parts_mut(out, out_ni * out_nj);
        for v in out_sl.iter_mut() { *v = 0.0; }

        let common_fac = common_fac_sp(i_l) * common_fac_sp(j_l);

        let mut has_value = false;
        let nroots = (i_l + j_l) / 2 + 1;

        for jp in 0..nprim_j {
            let aj = expj[jp];
            for ip in 0..nprim_i {
                let ai   = expi[ip];
                let aij  = ai + aj;
                let exp_ij = -(ai * aj / aij) * r2ij;
                if exp_ij < -50.0 { continue; }
                let expij = exp_ij.exp();

                let rij = [
                    (ai*ri[0] + aj*rj[0]) / aij,
                    (ai*ri[1] + aj*rj[1]) / aij,
                    (ai*ri[2] + aj*rj[2]) / aij,
                ];
                let fac_prim = common_fac * expij;

                // Sum over all nuclei
                for ia in 0..natm as usize {
                    let atm_a = AtmSlot::from_raw(atm, ia);
                    let za = atm_a.charge();
                    if za == 0 { continue; }
                    let charge = -(za as f64);
                    let rc = ev.coords(atm_a.ptr_coord());
                    let crij = [rc[0]-rij[0], rc[1]-rij[1], rc[2]-rij[2]];
                    let x = aij * (crij[0]*crij[0] + crij[1]*crij[1] + crij[2]*crij[2]);

                    let mut u = [0.0f64; 8];
                    let mut w = [0.0f64; 8];
                    rys_roots(nroots, x, &mut u[..nroots], &mut w[..nroots]);

                    let fac1 = 2.0 * PI / aij * charge * fac_prim;
                    has_value = true;

                    for ic in 0..nctr_i {
                        let ci = coei[ip + ic * nprim_i];
                        for jc in 0..nctr_j {
                            let cj = coej[jp + jc * nprim_j];
                            let cij = ci * cj * fac1;
                            nuc_primitive_sum(
                                out_sl, out_ni,
                                i_l, j_l, nfi, nfj,
                                nfi * ic, nfj * jc,
                                &ri, &rj, &rij, &rirj, &crij,
                                aij, &u[..nroots], &w[..nroots], nroots, cij,
                            );
                        }
                    }
                }
            }
        }

        if has_value { 1 } else { 0 }
    }
}

/// Sum Rys-quadrature contributions for a single primitive pair and single nucleus.
#[allow(clippy::too_many_arguments)]
fn nuc_primitive_sum(
    out:    &mut [f64],
    out_ni: usize,
    i_l: usize,
    j_l: usize,
    nfi: usize,
    nfj: usize,
    i_off: usize,
    j_off: usize,
    ri: &[f64; 3],
    rj: &[f64; 3],
    rij: &[f64; 3],
    rirj: &[f64; 3],
    crij: &[f64; 3],
    aij: f64,
    u: &[f64],
    w: &[f64],
    nroots: usize,
    fac: f64,
) {
    let (i_nx, i_ny, i_nz) = cart_comp_l(i_l);
    let (j_nx, j_ny, j_nz) = cart_comp_l(j_l);

    let aij2 = 0.5 / aij;

    // For each Rys root, compute the g-polynomial at this (u, w) point
    for irys in 0..nroots {
        let ui = u[irys];
        let wi = w[irys];
        // Modified t^2: t2 = u/(1+u)
        let t2 = ui / (1.0 + ui);
        let rt = aij2 * (1.0 - t2);  // aij2 - aij2*t2
        // Polynomial origins shifted by Rys parameter
        let r0x = rij[0] - ri[0] + t2 * crij[0];
        let r0y = rij[1] - ri[1] + t2 * crij[1];
        let r0z = rij[2] - ri[2] + t2 * crij[2];
        let rbx = rirj[0];
        let rby = rirj[1];
        let rbz = rirj[2];

        // Compute 1D g-polynomial for given (m, n): g1d(m, n, r0, rb, rt)
        let g1d = |m: usize, n: usize, r0: f64, rb: f64| -> f64 {
            // Based on CINTg1e_nuc single-root upward recursion:
            //   g[0] = 1
            //   g[1] = r0 * g[0]
            //   g[i+1] = i*rt * g[i-1] + r0 * g[i]
            // then j-transfer:
            //   g[n, j] = g[n+1, j-1] + rb * g[n, j-1]
            let nmax = m + n;
            if nmax == 0 { return 1.0; }
            let mut g = vec![0.0f64; (nmax + 2) * (nmax + 2)];
            let s = nmax + 2;
            g[0] = 1.0;
            for i in 0..nmax {
                let ii = i as f64;
                g[i+1] = r0 * g[i] + if i > 0 { ii * rt * g[i-1] } else { 0.0 };
            }
            // j-transfer
            for j in 1..=n {
                for i in 0..=(nmax-j) {
                    g[j * s + i] = g[(j-1)*s + i + 1] + rb * g[(j-1)*s + i];
                }
            }
            g[n * s + m]
        };

        for ni in 0..nfi {
            for nj in 0..nfj {
                let v = wi
                    * g1d(i_nx[ni] as usize, j_nx[nj] as usize, r0x, rbx)
                    * g1d(i_ny[ni] as usize, j_ny[nj] as usize, r0y, rby)
                    * g1d(i_nz[ni] as usize, j_nz[nj] as usize, r0z, rbz);
                let row = i_off + ni;
                let col = j_off + nj;
                out[row + col * out_ni] += fac * v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Full contracted d-O × s-H1 nuclear integral using nuc_primitive_sum directly,
    /// with all 3 H1 primitives and all 3 nuclei.
    #[test]
    fn debug_nuc_d_s_contracted() {
        // H2O cc-pVDZ shell 4 (d, O) vs shell 5 (s, H1)
        let ai_list = [1.185_f64];
        let ci_list = [3.51185438_f64];
        let aj_list = [13.01_f64, 1.962, 0.4446];
        let cj_list = [0.57976406_f64, 0.98341958, 1.11930215];
        let ri = [0.0_f64, 0.0, 0.0];
        let rj = [0.0_f64, 0.0, 1.8];
        let nuclei: Vec<([f64;3], i32)> = vec![
            ([0.,0.,0.], 8), ([0.,0.,1.8], 1), ([0.,1.4,-0.3], 1)
        ];
        let i_l: usize = 2; let j_l: usize = 0;
        let nfi = ncart(i_l); let nfj = ncart(j_l);
        let common_fac = common_fac_sp(i_l) * common_fac_sp(j_l);
        let nroots = (i_l + j_l) / 2 + 1;

        let rirj = [ri[0]-rj[0], ri[1]-rj[1], ri[2]-rj[2]];
        let r2ij = rirj.iter().map(|v| v*v).sum::<f64>();

        let mut out = vec![0.0f64; nfi * nfj];

        for (jp, (&aj, &cj)) in aj_list.iter().zip(cj_list.iter()).enumerate() {
            for (ip, (&ai, &ci)) in ai_list.iter().zip(ci_list.iter()).enumerate() {
                let aij = ai + aj;
                let exp_ij = -(ai * aj / aij) * r2ij;
                if exp_ij < -50.0 { continue; }
                let expij = exp_ij.exp();
                let rij = [
                    (ai*ri[0] + aj*rj[0]) / aij,
                    (ai*ri[1] + aj*rj[1]) / aij,
                    (ai*ri[2] + aj*rj[2]) / aij,
                ];
                let fac_prim = common_fac * expij;

                for (rc, z) in &nuclei {
                    let charge = -(*z as f64);
                    let crij = [rc[0]-rij[0], rc[1]-rij[1], rc[2]-rij[2]];
                    let x = aij * (crij[0]*crij[0] + crij[1]*crij[1] + crij[2]*crij[2]);
                    let mut u = [0.0f64; 8];
                    let mut w = [0.0f64; 8];
                    rys_roots(nroots, x, &mut u[..nroots], &mut w[..nroots]);
                    let fac1 = 2.0 * PI / aij * charge * fac_prim * ci * cj;
                    println!("  jp={} Z={} x={:.6} u=[{:.8},{:.8}] w=[{:.8},{:.8}]",
                             jp, z, x, u[0], u[1], w[0], w[1]);
                    nuc_primitive_sum(
                        &mut out, nfi,
                        i_l, j_l, nfi, nfj, 0, 0,
                        &ri, &rj, &rij, &rirj, &crij,
                        aij, &u[..nroots], &w[..nroots], nroots, fac1,
                    );
                }
                println!("jp={} aj={}: dzz={:.10} dxx={:.10}", jp, aj, out[5], out[0]);
            }
        }

        println!("Rust contracted output: {:?}", out);
        // Python reference: [-2.76354431, 0., 0., -2.81037387, -0.02696752, -5.69618743]
        let reference = [-2.76354431_f64, 0., 0., -2.81037387, -0.02696752, -5.69618743];
        let max_err = out.iter().zip(reference.iter()).map(|(a,b)| (a-b).abs()).fold(0.0_f64, f64::max);
        println!("Max abs error vs reference: {:.2e}", max_err);
        assert!(max_err < 1e-5, "Contracted d-s nuclear error too large: {:.2e}", max_err);
    }

    /// Compare Rys quadrature output for a single d-s primitive pair against
    /// the Python reference values computed above.
    #[test]
    fn debug_nuc_d_s_single_prim() {
        // H2O cc-pVDZ: shell 4 (d on O, l=2, ai=1.185) vs shell 5 (s on H1, l=0, aj=0.4446)
        // One nucleus: H1 at (0,0,1.8), Z=1
        let ai = 1.185_f64;
        let aj = 0.4446_f64;
        let ri = [0.0_f64, 0.0, 0.0];
        let rj = [0.0_f64, 0.0, 1.8];
        let rc = [0.0_f64, 0.0, 1.8];
        let i_l: usize = 2;
        let j_l: usize = 0;
        let nfi = ncart(i_l);  // 6
        let nfj = ncart(j_l);  // 1

        let aij = ai + aj;
        let rirj = [ri[0]-rj[0], ri[1]-rj[1], ri[2]-rj[2]];
        let r2ij = rirj[0]*rirj[0] + rirj[1]*rirj[1] + rirj[2]*rirj[2];
        let rij = [
            (ai*ri[0] + aj*rj[0]) / aij,
            (ai*ri[1] + aj*rj[1]) / aij,
            (ai*ri[2] + aj*rj[2]) / aij,
        ];
        let crij = [rc[0]-rij[0], rc[1]-rij[1], rc[2]-rij[2]];
        let x = aij * (crij[0]*crij[0] + crij[1]*crij[1] + crij[2]*crij[2]);

        let expij = (-(ai*aj/aij)*r2ij).exp();
        let common_fac = common_fac_sp(i_l) * common_fac_sp(j_l);
        let fac_prim = common_fac * expij;
        let fac1 = 2.0 * PI / aij * (-1.0) * fac_prim;  // Z=1, charge=-1

        let nroots = (i_l + j_l) / 2 + 1;  // =2
        let mut u = [0.0f64; 8];
        let mut w = [0.0f64; 8];
        rys_roots(nroots, x, &mut u[..nroots], &mut w[..nroots]);

        println!("aij={:.6}, P_z={:.6}", aij, rij[2]);
        println!("crij_z={:.6}, x={:.6}", crij[2], x);
        println!("Rys u=[{:.8}, {:.8}]", u[0], u[1]);
        println!("Rys w=[{:.8}, {:.8}]", w[0], w[1]);
        println!("fac_prim={:.8}, fac1={:.8}", fac_prim, fac1);

        // compute output (ci=cj=1 for single prim test)
        let mut out = vec![0.0f64; nfi * nfj];
        nuc_primitive_sum(
            &mut out, nfi,
            i_l, j_l, nfi, nfj,
            0, 0,
            &ri, &rj, &rij, &rirj, &crij,
            aij, &u[..nroots], &w[..nroots], nroots, fac1,
        );

        println!("output (ci=cj=1): {:?}", out);

        // Reference from Python (ci=cj=1, single prim, H1 nucleus only):
        // d_zz (index 5 in libcint order xx,xy,xz,yy,yz,zz): -0.1613470132
        let ref_dzz = -0.1613470132_f64;
        // In cart_comp_l(2), the order is xx,xy,xz,yy,yz,zz
        // zz corresponds to nx=0,ny=0,nz=2, which should be index 5
        let dzz_idx = {
            let (nx, ny, nz) = cart_comp_l(2);
            let mut idx = 0;
            for k in 0..6 {
                if nx[k]==0 && ny[k]==0 && nz[k]==2 { idx = k; }
            }
            idx
        };
        println!("d_zz index={}, val={:.10}, ref={:.10}", dzz_idx, out[dzz_idx], ref_dzz);

        let err = (out[dzz_idx] - ref_dzz).abs();
        println!("d_zz absolute error = {:.2e}", err);
        assert!(err < 1e-6, "d_zz nuclear integral error too large: {:.2e}", err);
    }
}
