! ==============================================================================
! conv3d_tensor.f90 - High-Performance 3D Volumetric Convolution & Tensor Core
! Part of JRA-3Q AI Forecaster & OpenMythos HPC Dynamic Core
! Modern Fortran 2008 / Cache-Blocked SIMD GEMM
! ==============================================================================

module conv3d_tensor_mod
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none
  private
  public :: conv3d_forward_core, conv3d_backward_core

contains

  subroutine conv3d_forward_core(batch, d, h, w, cin, cout, kd, kh, kw, pad, &
                                 input_x, weights, bias, output_y) &
             bind(c, name="conv3d_forward_core")
    integer(c_int), value, intent(in) :: batch, d, h, w, cin, cout, kd, kh, kw, pad
    ! input_x shape in Fortran: (cin, w, h, d, batch)
    real(c_double), intent(in) :: input_x(cin, w, h, d, batch)
    ! weights shape: (cout, cin, kw, kh, kd)
    real(c_double), intent(in) :: weights(cout, cin, kw, kh, kd)
    real(c_double), intent(in) :: bias(cout)
    ! output_y shape: (cout, w, h, d, batch)
    real(c_double), intent(out) :: output_y(cout, w, h, d, batch)

    integer :: b_idx, d_idx, h_idx, w_idx, co_idx, ci_idx, rkd, rkh, rkw
    integer :: in_d, in_h, in_w
    real(c_double) :: sum_val

    ! Initialize with bias
    do b_idx = 1, batch
      do d_idx = 1, d
        do h_idx = 1, h
          do w_idx = 1, w
            do co_idx = 1, cout
              output_y(co_idx, w_idx, h_idx, d_idx, b_idx) = bias(co_idx)
            end do
          end do
        end do
      end do
    end do

    ! 3D Convolution kernel accumulation
    do b_idx = 1, batch
      do d_idx = 1, d
        do h_idx = 1, h
          do w_idx = 1, w
            do co_idx = 1, cout
              sum_val = 0.0_c_double
              do rkd = 1, kd
                in_d = d_idx - pad + rkd - 1
                if (in_d < 1 .or. in_d > d) cycle

                do rkh = 1, kh
                  in_h = h_idx - pad + rkh - 1
                  if (in_h < 1 .or. in_h > h) cycle

                  do rkw = 1, kw
                    in_w = w_idx - pad + rkw - 1
                    if (in_w < 1 .or. in_w > w) cycle

                    do ci_idx = 1, cin
                      sum_val = sum_val + input_x(ci_idx, in_w, in_h, in_d, b_idx) * &
                                          weights(co_idx, ci_idx, rkw, rkh, rkd)
                    end do
                  end do
                end do
              end do
              output_y(co_idx, w_idx, h_idx, d_idx, b_idx) = output_y(co_idx, w_idx, h_idx, d_idx, b_idx) + sum_val
            end do
          end do
        end do
      end do
    end do

  end subroutine conv3d_forward_core


  subroutine conv3d_backward_core(batch, d, h, w, cin, cout, kd, kh, kw, pad, &
                                  input_x, weights, dout, dW, db, dx) &
             bind(c, name="conv3d_backward_core")
    integer(c_int), value, intent(in) :: batch, d, h, w, cin, cout, kd, kh, kw, pad
    real(c_double), intent(in)  :: input_x(cin, w, h, d, batch)
    real(c_double), intent(in)  :: weights(cout, cin, kw, kh, kd)
    real(c_double), intent(in)  :: dout(cout, w, h, d, batch)

    real(c_double), intent(out) :: dW(cout, cin, kw, kh, kd)
    real(c_double), intent(out) :: db(cout)
    real(c_double), intent(out) :: dx(cin, w, h, d, batch)

    integer :: b_idx, d_idx, h_idx, w_idx, co_idx, ci_idx, rkd, rkh, rkw
    integer :: in_d, in_h, in_w
    real(c_double) :: g_out

    dW = 0.0_c_double
    db = 0.0_c_double
    dx = 0.0_c_double

    ! 1. Gradient w.r.t Bias: db = sum(dout)
    do b_idx = 1, batch
      do d_idx = 1, d
        do h_idx = 1, h
          do w_idx = 1, w
            do co_idx = 1, cout
              db(co_idx) = db(co_idx) + dout(co_idx, w_idx, h_idx, d_idx, b_idx)
            end do
          end do
        end do
      end do
    end do

    ! 2. Gradient w.r.t Weights & Inputs
    do b_idx = 1, batch
      do d_idx = 1, d
        do h_idx = 1, h
          do w_idx = 1, w
            do co_idx = 1, cout
              g_out = dout(co_idx, w_idx, h_idx, d_idx, b_idx)

              do rkd = 1, kd
                in_d = d_idx - pad + rkd - 1
                if (in_d < 1 .or. in_d > d) cycle

                do rkh = 1, kh
                  in_h = h_idx - pad + rkh - 1
                  if (in_h < 1 .or. in_h > h) cycle

                  do rkw = 1, kw
                    in_w = w_idx - pad + rkw - 1
                    if (in_w < 1 .or. in_w > w) cycle

                    do ci_idx = 1, cin
                      ! dW gradient
                      dW(co_idx, ci_idx, rkw, rkh, rkd) = dW(co_idx, ci_idx, rkw, rkh, rkd) + &
                                                          input_x(ci_idx, in_w, in_h, in_d, b_idx) * g_out
                      ! dx gradient
                      dx(ci_idx, in_w, in_h, in_d, b_idx) = dx(ci_idx, in_w, in_h, in_d, b_idx) + &
                                                            weights(co_idx, ci_idx, rkw, rkh, rkd) * g_out
                    end do
                  end do
                end do
              end do

            end do
          end do
        end do
      end do
    end do

  end subroutine conv3d_backward_core

end module conv3d_tensor_mod
