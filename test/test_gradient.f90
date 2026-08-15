!
! Finite-difference check on every analytic gradient.
!
! This is the test to run after any edit and never skip. Hand-coded gradients
! fail silently: a sign error in dK/d(rho_k) does not raise, it just makes NUTS
! sample the wrong posterior while the optimizer keeps returning plausible
! points. A central difference catches it in milliseconds.
!
program test_gradient

  use, intrinsic :: iso_fortran_env, only: real64
  use gp_mo,     only: gp_ty, dk_dr2_matern52
  use saasbo_mo, only: saas_target_ty

  implicit none

  integer, parameter  :: dp = real64
  real(dp), parameter :: TOL = 1.0e-5_dp
  real(dp), parameter :: H   = 1.0e-6_dp

  ! Irrational multiplier: mod( n * <integer>, 1 ) is exactly 0 in floating
  ! point, which collapses every fixture point onto the origin.
  real(dp), parameter :: GOLDEN = 0.6180339887498949_dp

  integer  :: nfail
  nfail = 0

  write( *, '(a)' ) 'gradient checks (central difference, h=1e-6, rel tol=1e-5)'
  call test_kernel_diagonal( nfail )
  call test_logml_grad( nfail )
  call test_posterior_grad( nfail )

  write( *, '(a)' ) ''
  if ( nfail == 0 ) then
    write( *, '(a)' ) '  ALL GRADIENT CHECKS PASSED'
  else
    write( *, '(a,i0,a)' ) '  ', nfail, ' CHECK(S) FAILED'
    error stop 1
  end if

contains

  pure real(dp) function frac( v ) result( f )
    real(dp), intent(in) :: v
    f = v - real( floor( v ), dp )
  end function

  subroutine verdict( label, err, nf )
    character(*), intent(in)    :: label
    real(dp),     intent(in)    :: err
    integer,      intent(inout) :: nf
    ! A non-finite error is a BROKEN TEST, not a passing one. Without this
    ! guard `err < TOL` is true for -Infinity and NaN comparisons are false,
    ! so degenerate fixtures report success.
    if ( .not. ( err == err ) .or. abs( err ) > huge( 1.0_dp ) / 2.0_dp ) then
      write( *, '(a,a,a,es12.4)' ) '  FAIL  ', label, '  NON-FINITE error = ', err
      nf = nf + 1
      return
    end if
    if ( err < TOL ) then
      write( *, '(a,a,a,es12.4)' ) '  PASS  ', label, '  max rel err = ', err
    else
      write( *, '(a,a,a,es12.4)' ) '  FAIL  ', label, '  max rel err = ', err
      nf = nf + 1
    end if
  end subroutine

  ! dk/dr2 must stay finite at r2 = 0 -- the whole diagonal sits there.
  subroutine test_kernel_diagonal( nf )
    integer, intent(inout) :: nf
    real(dp) :: v(3)
    v = dk_dr2_matern52( [ 0.0_dp, 1.0e-16_dp, 1.0_dp ], 1.7_dp )
    if ( all( v == v ) .and. all( abs( v ) < huge( 1.0_dp ) ) ) then
      write( *, '(a,3f12.6)' ) '  PASS  dk/dr2 finite at r2=0        values =', v
    else
      write( *, '(a)' ) '  FAIL  dk/dr2 not finite at r2=0'
      nf = nf + 1
    end if
  end subroutine

  subroutine test_logml_grad( nf )
    integer, intent(inout) :: nf
    integer, parameter :: n = 14, d = 5
    type(gp_ty) :: gp
    real(dp) :: x(n,d), y(n), theta(d+2), grad(d+2), num(d+2)
    real(dp) :: tp(d+2), tm(d+2), fp, fm, err
    integer  :: i, j, seed_i

    ! Deterministic pseudo-data: no RNG dependence in a correctness test.
    do i = 1, n
      do j = 1, d
        seed_i = i * 7 + j * 13
        x(i,j) = frac( real( seed_i, dp ) * GOLDEN )
      end do
      y(i) = sin( 3.0_dp * x(i,1) ) + 0.3_dp * x(i,2)**2
    end do
    call standardize( y )
    call gp%set_data( x, y )

    theta(1) = 0.3_dp                       ! log s2
    theta(2) = -4.0_dp                      ! log noise
    do j = 1, d
      theta(2+j) = 0.2_dp * j - 0.5_dp      ! log rho
    end do

    call eval_logml( gp, theta, fp, grad )

    do i = 1, d + 2
      tp = theta; tm = theta
      tp(i) = tp(i) + H
      tm(i) = tm(i) - H
      call eval_logml( gp, tp, fp )
      call eval_logml( gp, tm, fm )
      num(i) = ( fp - fm ) / ( 2.0_dp * H )
    end do

    err = maxval( abs( grad - num ) / max( abs( num ), 1.0_dp ) )
    call verdict( 'd logML / d[log s2, log noise, log rho]', err, nf )
  end subroutine

  subroutine standardize( y )
    real(dp), intent(inout) :: y(:)
    real(dp) :: mu, sd
    mu = sum( y ) / size( y )
    sd = sqrt( sum( ( y - mu )**2 ) / size( y ) )
    if ( sd < 1.0e-12_dp ) error stop 'test fixture is degenerate: zero variance in y'
    y = ( y - mu ) / sd
  end subroutine

  subroutine eval_logml( gp, theta, val, grad )
    type(gp_ty), intent(inout) :: gp
    real(dp),    intent(in)    :: theta(:)
    real(dp),    intent(out)   :: val
    real(dp), optional, intent(out) :: grad(:)
    real(dp), allocatable :: rho(:)
    integer :: d, j
    d = size( theta ) - 2
    allocate( rho(d) )
    do j = 1, d
      rho(j) = exp( theta(2+j) )
    end do
    if ( present( grad ) ) then
      call gp%logml( rho, exp( theta(1) ), exp( theta(2) ), val, grad )
    else
      call gp%logml( rho, exp( theta(1) ), exp( theta(2) ), val )
    end if
  end subroutine

  ! The exact callable NUTS receives: GP marginal likelihood plus SAAS prior.
  subroutine test_posterior_grad( nf )
    integer, intent(inout) :: nf
    integer, parameter :: n = 12, d = 4
    type(saas_target_ty) :: tgt
    real(dp) :: x(n,d), y(n), theta(d+3), grad(d+3), num(d+3)
    real(dp) :: tp(d+3), tm(d+3), fp, fm, gdum(d+3), err
    integer  :: i, j, seed_i

    do i = 1, n
      do j = 1, d
        seed_i = i * 11 + j * 5
        x(i,j) = frac( real( seed_i, dp ) * GOLDEN )
      end do
      y(i) = ( x(i,1) - 0.4_dp )**2 + 0.2_dp * x(i,2)
    end do
    call standardize( y )
    call tgt%gp%set_data( x, y )
    tgt%d    = d
    tgt%tau0 = 0.1_dp

    theta(1) = 0.2_dp
    theta(2) = -5.0_dp
    theta(3) = log( 0.1_dp )
    do j = 1, d
      theta(3+j) = 0.15_dp * j - 0.3_dp
    end do

    call tgt%logp_grad( theta, fp, grad )

    do i = 1, d + 3
      tp = theta; tm = theta
      tp(i) = tp(i) + H
      tm(i) = tm(i) - H
      call tgt%logp_grad( tp, fp, gdum )
      call tgt%logp_grad( tm, fm, gdum )
      num(i) = ( fp - fm ) / ( 2.0_dp * H )
    end do

    err = maxval( abs( grad - num ) / max( abs( num ), 1.0_dp ) )
    call verdict( 'd logPosterior / d theta (as NUTS sees it)', err, nf )
  end subroutine

end program test_gradient
