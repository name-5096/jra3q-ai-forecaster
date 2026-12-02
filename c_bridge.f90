! ==============================================================================
! c_bridge.f90 - Unified C-ABI Wrapper Interface for Python C-Types Linking
! Exposes all Fortran HPC subroutines with C-linkage
! ==============================================================================

module c_bridge_mod
  use, intrinsic :: iso_c_binding
  use fluid_calculus_3d_mod
  use conv3d_tensor_mod
  use thermo_sounding_mod
  implicit none

contains

  subroutine get_fortran_hpc_version(version_buf, buf_len) bind(c, name="get_fortran_hpc_version")
    character(kind=c_char), intent(out) :: version_buf(*)
    integer(c_int), value, intent(in) :: buf_len
    character(len=64) :: ver_str
    integer :: i

    ver_str = "OpenMythos Fortran 2008 HPC Dynamic Core v4.0.0 (SIMD/OpenMP)"
    do i = 1, min(len_trim(ver_str), buf_len - 1)
      version_buf(i) = ver_str(i:i)
    end do
    version_buf(min(len_trim(ver_str) + 1, buf_len)) = c_null_char
  end subroutine get_fortran_hpc_version

end module c_bridge_mod
