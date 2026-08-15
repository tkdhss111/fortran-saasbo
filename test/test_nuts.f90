!
! Validate NUTS against distributions whose moments are known in closed form.
!
! A sampler that is subtly wrong still produces plausible-looking draws. The
! only way to catch it is to sample something whose answer you already know and
! check the moments -- including the correlations, since a sampler that ignores
! the geometry often gets the marginals right and the covariance wrong.
!
!
! Multivariate normal test target. It lives in a module because a type-bound
! procedure must be a module procedure -- an internal procedure of a PROGRAM
! cannot be bound to a type.
!
module mvn_test_mo

  use, intrinsic :: iso_fortran_env, only: real64
  use nuts_mo, only: target_ty

  implicit none

  private
  public :: mvn_ty

  integer, parameter :: dp = real64

  type, extends(target_ty) :: mvn_ty
    integer               :: d = 0
    real(dp), allocatable :: mu(:)
    real(dp), allocatable :: prec(:,:)
  contains
    procedure :: logp_grad => mvn_logp_grad
  end type

contains

  subroutine mvn_logp_grad( this, theta, logp, grad )
    class(mvn_ty), intent(inout) :: this
    real(dp),      intent(in)    :: theta(:)
    real(dp),      intent(out)   :: logp
    real(dp),      intent(out)   :: grad(:)
    real(dp), allocatable :: dv(:)
    allocate( dv, source = theta - this%mu )
    grad = -matmul( this%prec, dv )
    logp = -0.5_dp * dot_product( dv, matmul( this%prec, dv ) )
  end subroutine

end module mvn_test_mo


program test_nuts

  use, intrinsic :: iso_fortran_env, only: real64
  use nuts_mo,     only: nuts_sample, nuts_info_ty
  use mvn_test_mo, only: mvn_ty

  implicit none

  integer, parameter :: dp = real64

  ! A handful of divergences in thousands of iterations is normal for NUTS and
  ! does not indicate a broken sampler; a sustained RATE does. Note that s == 0
  ! also marks a U-turn, which is the NORMAL way a trajectory ends -- counting
  ! those as divergences reports a correct sampler as thousands of failures.
  real(dp), parameter :: MAX_DIV_RATE = 0.01_dp

  integer :: nfail
  nfail = 0

  write( *, '(a)' ) 'NUTS validation against closed-form moments'
  call test_standard_normal( nfail )
  call test_correlated( nfail )
  call test_ill_conditioned( nfail )

  write( *, '(a)' ) ''
  if ( nfail == 0 ) then
    write( *, '(a)' ) '  ALL SAMPLER CHECKS PASSED'
  else
    write( *, '(a,i0,a)' ) '  ', nfail, ' CHECK(S) FAILED'
    error stop 1
  end if

contains

  logical function div_rate_ok( info, n ) result( okd )
    type(nuts_info_ty), intent(in) :: info
    integer,            intent(in) :: n
    okd = real( info%divergences, dp ) <= max( 5.0_dp, MAX_DIV_RATE * real( n, dp ) )
  end function

  ! 2x2 / small-matrix inverse by Gauss-Jordan; adequate for test fixtures.
  subroutine invert( a, ainv )
    real(dp), intent(in)  :: a(:,:)
    real(dp), intent(out) :: ainv(:,:)
    real(dp), allocatable :: w(:,:)
    integer :: n, i, j, k
    real(dp) :: piv
    n = size( a, 1 )
    allocate( w(n,2*n) )
    w = 0.0_dp
    w(:,1:n) = a
    do i = 1, n
      w(i,n+i) = 1.0_dp
    end do
    do k = 1, n
      piv = w(k,k)
      w(k,:) = w(k,:) / piv
      do i = 1, n
        if ( i /= k ) w(i,:) = w(i,:) - w(i,k) * w(k,:)
      end do
    end do
    ainv = w(:,n+1:2*n)
    deallocate( w )
  end subroutine

  subroutine test_standard_normal( nf )
    integer, intent(inout) :: nf
    integer, parameter :: d = 4, n = 4000
    type(mvn_ty)       :: tgt
    type(nuts_info_ty) :: info
    real(dp) :: draws(n,d), theta0(d), mean(d), sd(d), m_err, s_err
    integer  :: j

    allocate( tgt%mu(d), tgt%prec(d,d) )
    tgt%d    = d
    tgt%mu   = 0.0_dp
    tgt%prec = 0.0_dp
    do j = 1, d
      tgt%prec(j,j) = 1.0_dp
    end do
    theta0 = 0.0_dp

    call nuts_sample( tgt, theta0, n, 1000, 1, 0.8_dp, draws, info )

    do j = 1, d
      mean(j) = sum( draws(:,j) ) / n
      sd(j)   = sqrt( sum( ( draws(:,j) - mean(j) )**2 ) / n )
    end do
    m_err = maxval( abs( mean ) )
    s_err = maxval( abs( sd - 1.0_dp ) )

    if ( m_err < 0.08_dp .and. s_err < 0.08_dp .and. div_rate_ok( info, n ) ) then
      write( *, '(a)' ) '  PASS  standard normal d=4'
    else
      write( *, '(a)' ) '  FAIL  standard normal d=4'
      nf = nf + 1
    end if
    write( *, '(a,f8.4,a,f8.4,a,i0,a,f6.3)' ) &
      '          mean err ', m_err, '  sd err ', s_err, &
      '  div ', info%divergences, '  accept ', info%accept_rate
  end subroutine

  subroutine test_correlated( nf )
    integer, intent(inout) :: nf
    integer, parameter :: d = 2, n = 6000
    type(mvn_ty)       :: tgt
    type(nuts_info_ty) :: info
    real(dp) :: draws(n,d), theta0(d), cov(d,d), emp(d,d), mean(d)
    real(dp) :: m_err, c_err, rho_emp
    integer  :: i, j

    cov = reshape( [ 1.0_dp, 0.9_dp, 0.9_dp, 1.0_dp ], [ 2, 2 ] )
    allocate( tgt%mu(d), tgt%prec(d,d) )
    tgt%d  = d
    tgt%mu = [ 1.0_dp, -2.0_dp ]
    call invert( cov, tgt%prec )
    theta0 = 0.0_dp

    call nuts_sample( tgt, theta0, n, 1500, 2, 0.8_dp, draws, info )

    do j = 1, d
      mean(j) = sum( draws(:,j) ) / n
    end do
    do j = 1, d
      do i = 1, d
        emp(i,j) = sum( ( draws(:,i) - mean(i) ) * ( draws(:,j) - mean(j) ) ) / n
      end do
    end do
    m_err   = maxval( abs( mean - tgt%mu ) )
    c_err   = maxval( abs( emp - cov ) )
    rho_emp = emp(1,2) / sqrt( emp(1,1) * emp(2,2) )

    if ( m_err < 0.10_dp .and. c_err < 0.12_dp .and. div_rate_ok( info, n ) ) then
      write( *, '(a)' ) '  PASS  correlated normal rho=0.9'
    else
      write( *, '(a)' ) '  FAIL  correlated normal rho=0.9'
      nf = nf + 1
    end if
    write( *, '(a,f8.4,a,f8.4,a,f7.3,a,i0)' ) &
      '          mean err ', m_err, '  cov err ', c_err, &
      '  empirical rho ', rho_emp, '  div ', info%divergences
  end subroutine

  subroutine test_ill_conditioned( nf )
    integer, intent(inout) :: nf
    integer, parameter :: d = 3, n = 6000
    type(mvn_ty)       :: tgt
    type(nuts_info_ty) :: info
    real(dp) :: draws(n,d), theta0(d), sdv(d), mean(d), ratio(d)
    integer  :: j

    sdv = [ 0.01_dp, 1.0_dp, 10.0_dp ]
    allocate( tgt%mu(d), tgt%prec(d,d) )
    tgt%d    = d
    tgt%mu   = 0.0_dp
    tgt%prec = 0.0_dp
    do j = 1, d
      tgt%prec(j,j) = 1.0_dp / sdv(j)**2
    end do
    theta0 = 0.0_dp

    call nuts_sample( tgt, theta0, n, 2000, 3, 0.8_dp, draws, info )

    do j = 1, d
      mean(j)  = sum( draws(:,j) ) / n
      ratio(j) = sqrt( sum( ( draws(:,j) - mean(j) )**2 ) / n ) / sdv(j)
    end do

    if ( all( abs( ratio - 1.0_dp ) < 0.25_dp ) .and. div_rate_ok( info, n ) ) then
      write( *, '(a)' ) '  PASS  ill-conditioned normal (sd spread 1000x)'
    else
      write( *, '(a)' ) '  FAIL  ill-conditioned normal (sd spread 1000x)'
      nf = nf + 1
    end if
    write( *, '(a,3f8.3,a,es9.2,a,i0)' ) &
      '          sd ratios ', ratio, '  step ', info%step_size, '  div ', info%divergences
  end subroutine

end program test_nuts
