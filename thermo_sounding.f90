! ==============================================================================
! thermo_sounding.f90 - High-Performance Thermodynamic & Kinematic Integrals
! Part of JRA-3Q AI Forecaster & OpenMythos HPC Dynamic Core
! Modern Fortran 2008 / Sub-microsecond parcel integration
! ==============================================================================

module thermo_sounding_mod
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none
  private
  public :: compute_thermodynamics_core

contains

  subroutine compute_thermodynamics_core(nz, p_levels, T_c, q_kgkg, u, v, &
                                         ivt, cape, cin, shear_0_6, srh, ehi, k_index) &
             bind(c, name="compute_thermodynamics_core")
    integer(c_int), value, intent(in) :: nz
    real(c_double), intent(in)  :: p_levels(nz)
    real(c_double), intent(in)  :: T_c(nz)
    real(c_double), intent(in)  :: q_kgkg(nz)
    real(c_double), intent(in)  :: u(nz)
    real(c_double), intent(in)  :: v(nz)

    real(c_double), intent(out) :: ivt
    real(c_double), intent(out) :: cape
    real(c_double), intent(out) :: cin
    real(c_double), intent(out) :: shear_0_6
    real(c_double), intent(out) :: srh
    real(c_double), intent(out) :: ehi
    real(c_double), intent(out) :: k_index

    integer :: i, j, n_sub
    real(c_double) :: g, dp, q_mid, u_mid, v_mid, ivt_u, ivt_v, ws(nz)
    real(c_double) :: e_hpa, T_d_c(nz), lcl_p, env_T, parcel_T, buoyancy
    real(c_double) :: t_850, td_850, t_700, td_700, t_500
    real(c_double) :: Rd, Rv, cp, Lv, eps_w, T_k(nz), Tv(nz), Tv_mean, dz_i, z(nz)
    real(c_double) :: T0, Td0, T_lcl, p_curr, curr_p, curr_T, dp_sub, es, rs, gamma_m
    real(c_double) :: parcel_Tv, b_mean, u_mean_6, v_mean_6, u_shr_6, v_shr_6, shr_norm
    real(c_double) :: c_x, c_y, z_top, frac, u_top, v_top, u_mid_srh, v_mid_srh, du_srh, dv_srh
    integer :: count_6km

    g = 9.80665_c_double
    Rd = 287.058_c_double
    Rv = 461.5_c_double
    cp = 1005.7_c_double
    Lv = 2.501e6_c_double
    eps_w = 0.622_c_double

    ! 1. Wind speeds, Dewpoint & Virtual Temperature
    z(1) = 0.0_c_double
    do i = 1, nz
      ws(i) = sqrt(u(i)**2 + v(i)**2)
      e_hpa = (p_levels(i) * q_kgkg(i)) / (0.622_c_double + 0.378_c_double * q_kgkg(i))
      if (e_hpa < 1.0e-4_c_double) e_hpa = 1.0e-4_c_double
      T_d_c(i) = (243.04_c_double * log(e_hpa / 6.1078_c_double)) / (17.625_c_double - log(e_hpa / 6.1078_c_double))
      if (T_d_c(i) > T_c(i)) T_d_c(i) = T_c(i)
      T_k(i) = T_c(i) + 273.15_c_double
      Tv(i) = T_k(i) * (1.0_c_double + 0.608_c_double * q_kgkg(i))
    end do

    ! 2. Geopotential Height via Hypsometric Equation
    do i = 1, nz - 1
      Tv_mean = 0.5_c_double * (Tv(i) + Tv(i+1))
      dz_i = (Rd * Tv_mean / g) * log(p_levels(i) / p_levels(i+1))
      z(i+1) = z(i) + dz_i
    end do

    ! 3. Integrated Vapor Transport (IVT) - True Vector Integration
    ivt_u = 0.0_c_double
    ivt_v = 0.0_c_double
    do i = 1, nz - 1
      dp = abs(p_levels(i) - p_levels(i+1)) * 100.0_c_double
      q_mid = (q_kgkg(i) + q_kgkg(i+1)) * 0.5_c_double
      u_mid = (u(i) + u(i+1)) * 0.5_c_double
      v_mid = (v(i) + v(i+1)) * 0.5_c_double
      ivt_u = ivt_u + (q_mid * u_mid * dp) / g
      ivt_v = ivt_v + (q_mid * v_mid * dp) / g
    end do
    ivt = sqrt(ivt_u**2 + ivt_v**2)

    ! 4. Pseudoadiabatic Parcel Ascent CAPE / CIN via Bolton (1980) LCL
    cape = 0.0_c_double
    cin  = 0.0_c_double
    T0 = T_k(1)
    Td0 = T_d_c(1) + 273.15_c_double
    T_lcl = 56.0_c_double + 1.0_c_double / (1.0_c_double / max(Td0 - 56.0_c_double, 1.0_c_double) + log(T0 / max(Td0, 1.0_c_double)) / 800.0_c_double)
    lcl_p = p_levels(1) * (T_lcl / T0) ** (cp / Rd)

    do i = 1, nz - 1
      p_curr = p_levels(i)
      if (p_curr >= lcl_p) then
        parcel_T = T0 * (p_curr / p_levels(1)) ** (Rd / cp)
      else
        curr_p = lcl_p
        curr_T = T_lcl
        n_sub = 15
        dp_sub = (p_curr - lcl_p) / real(n_sub, c_double)
        do j = 1, n_sub
          es = 6.112_c_double * exp(17.67_c_double * (curr_T - 273.15_c_double) / max(curr_T - 29.65_c_double, 1.0_c_double))
          rs = eps_w * es / max(curr_p - es, 1.0_c_double)
          gamma_m = (Rd * curr_T / (curr_p * cp)) * (1.0_c_double + Lv * rs / (Rd * curr_T)) / &
                    (1.0_c_double + (Lv**2 * rs) / (cp * Rv * curr_T**2))
          curr_T = curr_T + gamma_m * dp_sub
          curr_p = curr_p + dp_sub
        end do
        parcel_T = curr_T
      end if

      parcel_Tv = parcel_T * (1.0_c_double + 0.608_c_double * q_kgkg(i))
      buoyancy = g * (parcel_Tv - Tv(i)) / Tv(i)
      dz_i = z(i+1) - z(i)
      if (buoyancy > 0.0_c_double) then
        cape = cape + buoyancy * dz_i
      else if (p_levels(i) >= 550.0_c_double) then
        cin = cin + abs(buoyancy) * dz_i
      end if
    end do

    ! 5. Kinematics (0-6km Bulk Shear & Davies-Jones / Bunkers SRH 0-3km)
    count_6km = 0
    u_mean_6 = 0.0_c_double
    v_mean_6 = 0.0_c_double
    do i = 1, nz
      if (z(i) <= 6000.0_c_double) then
        count_6km = count_6km + 1
        u_mean_6 = u_mean_6 + u(i)
        v_mean_6 = v_mean_6 + v(i)
      end if
    end do
    if (count_6km > 0) then
      u_mean_6 = u_mean_6 / real(count_6km, c_double)
      v_mean_6 = v_mean_6 / real(count_6km, c_double)
      u_shr_6 = u(min(count_6km, nz)) - u(1)
      v_shr_6 = v(min(count_6km, nz)) - v(1)
    else
      u_shr_6 = u(nz) - u(1)
      v_shr_6 = v(nz) - v(1)
    end if

    shear_0_6 = sqrt(u_shr_6**2 + v_shr_6**2)
    shr_norm = max(shear_0_6, 1.0e-3_c_double)
    c_x = u_mean_6 + 7.5_c_double * (v_shr_6 / shr_norm)
    c_y = v_mean_6 - 7.5_c_double * (u_shr_6 / shr_norm)

    srh = 0.0_c_double
    do i = 1, nz - 1
      if (z(i) >= 3000.0_c_double) exit
      z_top = min(z(i+1), 3000.0_c_double)
      frac = (z_top - z(i)) / max(z(i+1) - z(i), 1.0_c_double)
      u_top = u(i) + frac * (u(i+1) - u(i))
      v_top = v(i) + frac * (v(i+1) - v(i))
      u_mid_srh = 0.5_c_double * (u(i) + u_top) - c_x
      v_mid_srh = 0.5_c_double * (v(i) + v_top) - c_y
      du_srh = u_top - u(i)
      dv_srh = v_top - v(i)
      srh = srh - (u_mid_srh * dv_srh - v_mid_srh * du_srh)
    end do

    if (srh < 0.0_c_double) srh = 0.0_c_double
    ehi = (cape * srh) / 160000.0_c_double

    ! 6. K-Index
    if (nz >= 6) then
      t_850 = T_c(3)
      td_850 = T_d_c(3)
      t_700 = T_c(4)
      td_700 = T_d_c(4)
      t_500 = T_c(6)
      k_index = (t_850 - t_500) + td_850 - (t_700 - td_700)
    else if (nz >= 3) then
      k_index = T_c(1) - T_c(nz)
    else
      k_index = 0.0_c_double
    end if

  end subroutine compute_thermodynamics_core

end module thermo_sounding_mod
