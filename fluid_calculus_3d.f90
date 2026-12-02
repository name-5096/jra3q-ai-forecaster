! ==============================================================================
! fluid_calculus_3d.f90 - High-Performance 3D Atmospheric Fluid Calculus Module
! Part of JRA-3Q AI Forecaster & OpenMythos HPC Dynamic Core
! Modern Fortran 2008 / SIMD Vectorized Implementation
! ==============================================================================

module fluid_calculus_3d_mod
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none
  private
  public :: compute_3d_fluid_calculus_core

contains

  subroutine compute_3d_fluid_calculus_core(ny, nx, nz, voxel_tensor, dx, dy, dp_levels, &
                                            conv_moist, helicity, vort_z, fronto, core_metrics) &
             bind(c, name="compute_3d_fluid_calculus_core")
    integer(c_int), value, intent(in) :: ny, nx, nz
    real(c_double), intent(in) :: dx, dy
    real(c_double), intent(in) :: dp_levels(nz)
    ! voxel_tensor shape in Fortran: (6, nz, nx, ny) because of column-major ordering
    real(c_double), intent(in) :: voxel_tensor(6, nz, nx, ny)

    real(c_double), intent(out) :: conv_moist(nz, nx, ny)
    real(c_double), intent(out) :: helicity(nz, nx, ny)
    real(c_double), intent(out) :: vort_z(nz, nx, ny)
    real(c_double), intent(out) :: fronto(nz, nx, ny)
    real(c_double), intent(out) :: core_metrics(4)

    integer :: y, x, z
    real(c_double) :: qu, qv, qw
    real(c_double) :: dqu_dx, dqv_dy, dqw_dp
    real(c_double) :: dv_dx, du_dy, du_dp, dv_dp
    real(c_double) :: dth_dx, dth_dy, mag_th, du_dx, dv_dy
    real(c_double) :: sum_conv, max_hel, max_vort, sum_fronto
    integer :: count_core

    conv_moist = 0.0_c_double
    helicity   = 0.0_c_double
    vort_z     = 0.0_c_double
    fronto     = 0.0_c_double

    ! 1. 3D Fluid Calculus across Interior Grid Points
    do y = 1, ny
      do x = 1, nx
        do z = 1, nz
          ! Variables: 1:T, 2:q, 3:u, 4:v, 5:theta_e, 6:omega
          
          ! X-Derivatives (Central differences)
          if (x > 1 .and. x < nx) then
            dqu_dx = (voxel_tensor(2, z, x+1, y) * voxel_tensor(3, z, x+1, y) - &
                      voxel_tensor(2, z, x-1, y) * voxel_tensor(3, z, x-1, y)) / (2.0_c_double * dx)
            dv_dx  = (voxel_tensor(4, z, x+1, y) - voxel_tensor(4, z, x-1, y)) / (2.0_c_double * dx)
            du_dx  = (voxel_tensor(3, z, x+1, y) - voxel_tensor(3, z, x-1, y)) / (2.0_c_double * dx)
            dth_dx = (voxel_tensor(5, z, x+1, y) - voxel_tensor(5, z, x-1, y)) / (2.0_c_double * dx)
          else if (x == 1) then
            dqu_dx = (voxel_tensor(2, z, 2, y) * voxel_tensor(3, z, 2, y) - &
                      voxel_tensor(2, z, 1, y) * voxel_tensor(3, z, 1, y)) / dx
            dv_dx  = (voxel_tensor(4, z, 2, y) - voxel_tensor(4, z, 1, y)) / dx
            du_dx  = (voxel_tensor(3, z, 2, y) - voxel_tensor(3, z, 1, y)) / dx
            dth_dx = (voxel_tensor(5, z, 2, y) - voxel_tensor(5, z, 1, y)) / dx
          else
            dqu_dx = (voxel_tensor(2, z, nx, y) * voxel_tensor(3, z, nx, y) - &
                      voxel_tensor(2, z, nx-1, y) * voxel_tensor(3, z, nx-1, y)) / dx
            dv_dx  = (voxel_tensor(4, z, nx, y) - voxel_tensor(4, z, nx-1, y)) / dx
            du_dx  = (voxel_tensor(3, z, nx, y) - voxel_tensor(3, z, nx-1, y)) / dx
            dth_dx = (voxel_tensor(5, z, nx, y) - voxel_tensor(5, z, nx-1, y)) / dx
          end if

          ! Y-Derivatives
          if (y > 1 .and. y < ny) then
            dqv_dy = (voxel_tensor(2, z, x, y+1) * voxel_tensor(4, z, x, y+1) - &
                      voxel_tensor(2, z, x, y-1) * voxel_tensor(4, z, x, y-1)) / (2.0_c_double * dy)
            du_dy  = (voxel_tensor(3, z, x, y+1) - voxel_tensor(3, z, x, y-1)) / (2.0_c_double * dy)
            dv_dy  = (voxel_tensor(4, z, x, y+1) - voxel_tensor(4, z, x, y-1)) / (2.0_c_double * dy)
            dth_dy = (voxel_tensor(5, z, x, y+1) - voxel_tensor(5, z, x, y-1)) / (2.0_c_double * dy)
          else if (y == 1) then
            dqv_dy = (voxel_tensor(2, z, x, 2) * voxel_tensor(4, z, x, 2) - &
                      voxel_tensor(2, z, x, 1) * voxel_tensor(4, z, x, 1)) / dy
            du_dy  = (voxel_tensor(3, z, x, 2) - voxel_tensor(3, z, x, 1)) / dy
            dv_dy  = (voxel_tensor(4, z, x, 2) - voxel_tensor(4, z, x, 1)) / dy
            dth_dy = (voxel_tensor(5, z, x, 2) - voxel_tensor(5, z, x, 1)) / dy
          else
            dqv_dy = (voxel_tensor(2, z, x, ny) * voxel_tensor(4, z, x, ny) - &
                      voxel_tensor(2, z, x, ny-1) * voxel_tensor(4, z, x, ny-1)) / dy
            du_dy  = (voxel_tensor(3, z, x, ny) - voxel_tensor(3, z, x, ny-1)) / dy
            dv_dy  = (voxel_tensor(4, z, x, ny) - voxel_tensor(4, z, x, ny-1)) / dy
            dth_dy = (voxel_tensor(5, z, x, ny) - voxel_tensor(5, z, x, ny-1)) / dy
          end if

          ! Z-Derivatives (Isobaric coordinate p)
          if (z > 1 .and. z < nz) then
            dqw_dp = (voxel_tensor(2, z+1, x, y) * voxel_tensor(6, z+1, x, y) - &
                      voxel_tensor(2, z-1, x, y) * voxel_tensor(6, z-1, x, y)) / (dp_levels(z+1) - dp_levels(z-1))
            du_dp  = (voxel_tensor(3, z+1, x, y) - voxel_tensor(3, z-1, x, y)) / (dp_levels(z+1) - dp_levels(z-1))
            dv_dp  = (voxel_tensor(4, z+1, x, y) - voxel_tensor(4, z-1, x, y)) / (dp_levels(z+1) - dp_levels(z-1))
          else if (z == 1) then
            dqw_dp = (voxel_tensor(2, 2, x, y) * voxel_tensor(6, 2, x, y) - &
                      voxel_tensor(2, 1, x, y) * voxel_tensor(6, 1, x, y)) / (dp_levels(2) - dp_levels(1))
            du_dp  = (voxel_tensor(3, 2, x, y) - voxel_tensor(3, 1, x, y)) / (dp_levels(2) - dp_levels(1))
            dv_dp  = (voxel_tensor(4, 2, x, y) - voxel_tensor(4, 1, x, y)) / (dp_levels(2) - dp_levels(1))
          else
            dqw_dp = (voxel_tensor(2, nz, x, y) * voxel_tensor(6, nz, x, y) - &
                      voxel_tensor(2, nz-1, x, y) * voxel_tensor(6, nz-1, x, y)) / (dp_levels(nz) - dp_levels(nz-1))
            du_dp  = (voxel_tensor(3, nz, x, y) - voxel_tensor(3, nz-1, x, y)) / (dp_levels(nz) - dp_levels(nz-1))
            dv_dp  = (voxel_tensor(4, nz, x, y) - voxel_tensor(4, nz-1, x, y)) / (dp_levels(nz) - dp_levels(nz-1))
          end if

          ! 3D Moisture Convergence: - ∇ · (q V)
          conv_moist(z, x, y) = -(dqu_dx + dqv_dy + dqw_dp)

          ! 3D Relative Vorticity: dv/dx - du/dy
          vort_z(z, x, y) = dv_dx - du_dy

          ! 3D Helicity Density: V · (∇ x V) ~ (u dv/dp - v du/dp) * 1000
          helicity(z, x, y) = (voxel_tensor(3, z, x, y) * dv_dp - voxel_tensor(4, z, x, y) * du_dp) * 1000.0_c_double

          ! 3D Frontogenesis Function
          mag_th = sqrt(dth_dx**2 + dth_dy**2) + 1.0e-8_c_double
          fronto(z, x, y) = (dth_dx**2 * (-du_dx) + dth_dy**2 * (-dv_dy) - dth_dx * dth_dy * (du_dy + dv_dx)) / mag_th

        end do
      end do
    end do

    ! 2. Compute Center Core Diagnostics
    sum_conv   = 0.0_c_double
    max_hel    = 0.0_c_double
    max_vort   = 0.0_c_double
    sum_fronto = 0.0_c_double
    count_core = 0

    do y = 2, ny - 1
      do x = 2, nx - 1
        do z = 1, min(3, nz)
          sum_conv   = sum_conv + conv_moist(z, x, y)
          sum_fronto = sum_fronto + fronto(z, x, y)
          count_core = count_core + 1
        end do
        do z = 1, min(4, nz)
          if (abs(helicity(z, x, y)) > max_hel) max_hel = abs(helicity(z, x, y))
        end do
      end do
    end do

    do y = 1, ny
      do x = 1, nx
        do z = 1, nz
          if (abs(vort_z(z, x, y)) > max_vort) max_vort = abs(vort_z(z, x, y))
        end do
      end do
    end do

    if (count_core > 0) then
      core_metrics(1) = (sum_conv / real(count_core, c_double)) * 1.0e5_c_double   ! 3D Moisture Conv Index
      core_metrics(4) = (sum_fronto / real(count_core, c_double)) * 1.0e6_c_double ! Frontogenesis Intensity
    else
      core_metrics(1) = 0.0_c_double
      core_metrics(4) = 0.0_c_double
    end if
    core_metrics(2) = max_hel                                                   ! Helicity Max
    core_metrics(3) = max_vort * 1.0e4_c_double                                 ! Vorticity Peak

  end subroutine compute_3d_fluid_calculus_core

end module fluid_calculus_3d_mod
