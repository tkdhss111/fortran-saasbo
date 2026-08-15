!
! Gaussian process with a Matern-5/2 ARD kernel, and the analytic gradients of
! its log marginal likelihood.
!
!   k(x, x') = s2 * (1 + u + u^2/3) * exp(-u),   u = sqrt(5 * r2)
!   r2       = sum_k rho_k * (x_k - x'_k)^2
!
! rho_k is the INVERSE SQUARED LENGTHSCALE of dimension k. Small rho_k means a
! long lengthscale, so the objective barely varies along k, so k is irrelevant.
!
! There is no automatic differentiation here and none is needed: every gradient
! below is a closed form. That is what makes this tractable in Fortran, and it
! is also why test_gradient must be run after any edit -- a sign error in
! dK/d(rho_k) does not raise, it silently samples the wrong posterior.
!
! Linear algebra uses the Fortran-95 BLAS/LAPACK interfaces (MKL's blas95 /
! lapack95, or netlib LAPACK95). They carry the shapes themselves, so the
! n / lda / ldb arguments disappear -- and with them the commonest source of
! silent errors in this kind of code.
!
module gp_mo

  use, intrinsic :: iso_fortran_env, only: real64
  use blas95,   only: gemm, syrk, gemv
  use lapack95, only: potrf, potrs, potri, trtrs

  implicit none

  private
  public :: gp_ty, matern52_ard, dk_dr2_matern52

  integer, parameter :: dp = real64

  real(dp), parameter :: LOG_2PI = log( 2.0_dp * acos( -1.0_dp ) )
  real(dp), parameter :: JITTER  = 1.0e-10_dp

  !
  ! Holds the data and every workspace array, so that the thousands of
  ! likelihood evaluations NUTS performs allocate nothing.
  !
  type gp_ty
    integer               :: n = 0        ! observations
    integer               :: d = 0        ! dimensions
    real(dp), allocatable :: x(:,:)       ! (n,d) inputs, expected in [0,1]
    real(dp), allocatable :: y(:)         ! (n)   standardized targets
    real(dp), allocatable :: kf(:,:)      ! (n,n) kernel without noise
    real(dp), allocatable :: k(:,:)       ! (n,n) kernel with noise, then its Cholesky
    real(dp), allocatable :: kinv(:,:)    ! (n,n)
    real(dp), allocatable :: w(:,:)       ! (n,n) alpha alpha^T - Kinv, then W .* dk/dr2
    real(dp), allocatable :: r2(:,:)      ! (n,n) squared scaled distance
    real(dp), allocatable :: g(:,:)       ! (n,n) Gram scratch for syrk
    real(dp), allocatable :: xs(:,:)      ! (n,d) x scaled by sqrt(rho)
    real(dp), allocatable :: m(:,:)       ! (n,d) Wd * X, from gemm
    real(dp), allocatable :: rs(:)        ! (n)   row sums of Wd
    real(dp), allocatable :: alpha(:)     ! (n)
  contains
    procedure :: set_data => gp_set_data
    procedure :: logml    => gp_logml
    procedure :: predict  => gp_predict
  end type

contains

  !
  ! d k / d(r2). With u = sqrt(5*r2) and k = s2*(1 + u + u^2/3)*exp(-u):
  !
  !   dk/du  = -(s2/3) * u * (1 + u) * exp(-u)
  !   du/dr2 = sqrt(5) / (2*sqrt(r2))
  !
  ! The 1/sqrt(r2) singularity cancels against the leading u, so the result is
  ! finite at r2 = 0. That matters: the whole diagonal sits there.
  !
  elemental real(dp) function dk_dr2_matern52( r2, s2 ) result( gg )
    real(dp), intent(in) :: r2
    real(dp), intent(in) :: s2
    real(dp) :: u
    u  = sqrt( max( 5.0_dp * r2, 0.0_dp ) )
    gg = -( 5.0_dp / 6.0_dp ) * s2 * ( 1.0_dp + u ) * exp( -u )
  end function

  !
  ! Cross-covariance between two point sets, via gemm rather than a triple
  ! loop: r2_ij = |xs_i|^2 + |xs_j|^2 - 2 <xs_i, xs_j>.
  !
  subroutine matern52_ard( x1, x2, rho, s2, kout )
    real(dp), intent(in)  :: x1(:,:)      ! (n,d)
    real(dp), intent(in)  :: x2(:,:)      ! (m,d)
    real(dp), intent(in)  :: rho(:)       ! (d)
    real(dp), intent(in)  :: s2
    real(dp), intent(out) :: kout(:,:)    ! (n,m)

    integer  :: i, j, kk, n, m, d
    real(dp) :: u, r2
    real(dp), allocatable :: a(:,:), b(:,:), cross(:,:), na(:), nb(:)

    n = size( x1, 1 )
    m = size( x2, 1 )
    d = size( x1, 2 )
    allocate( a(n,d), b(m,d), cross(n,m), na(n), nb(m) )

    do kk = 1, d
      a(:,kk) = x1(:,kk) * sqrt( rho(kk) )
      b(:,kk) = x2(:,kk) * sqrt( rho(kk) )
    end do
    do i = 1, n
      na(i) = sum( a(i,:) * a(i,:) )
    end do
    do j = 1, m
      nb(j) = sum( b(j,:) * b(j,:) )
    end do

    call gemm( a, b, cross, transb = 'T' )

    do j = 1, m
      do i = 1, n
        r2 = max( na(i) + nb(j) - 2.0_dp * cross(i,j), 0.0_dp )
        u  = sqrt( 5.0_dp * r2 )
        kout(i,j) = s2 * ( 1.0_dp + u + u * u / 3.0_dp ) * exp( -u )
      end do
    end do

    deallocate( a, b, cross, na, nb )
  end subroutine

  subroutine gp_set_data( this, x, y )
    class(gp_ty), intent(inout) :: this
    real(dp),     intent(in)    :: x(:,:)
    real(dp),     intent(in)    :: y(:)
    integer :: n, d

    n = size( x, 1 )
    d = size( x, 2 )

    if ( allocated( this%x ) ) deallocate( this%x, this%y )
    if ( allocated( this%kf ) ) deallocate( this%kf, this%k, this%kinv, this%w, &
                                            this%r2, this%g, this%xs, this%m, this%rs, this%alpha )

    allocate( this%x, source = x )
    allocate( this%y, source = y )
    allocate( this%kf(n,n), this%k(n,n), this%kinv(n,n), this%w(n,n), this%r2(n,n), this%g(n,n) )
    allocate( this%xs(n,d), this%m(n,d), this%rs(n), this%alpha(n) )
    this%n = n
    this%d = d
  end subroutine

  !
  ! Log marginal likelihood and, optionally, its gradient with respect to
  ! [ log s2, log noise, log rho(1:d) ].
  !
  !   logML = -0.5 y' Kinv y - sum(log diag L) - n/2 log(2 pi)
  !   dlogML/dtheta = 0.5 * trace( (alpha alpha' - Kinv) dK/dtheta )
  !
  ! ok = .false. signals a non-positive-definite K, which NUTS must treat as
  ! -infinity rather than as an error.
  !
  subroutine gp_logml( this, rho, s2, noise, val, grad, ok )
    class(gp_ty), intent(inout) :: this
    real(dp),     intent(in)    :: rho(:)
    real(dp),     intent(in)    :: s2
    real(dp),     intent(in)    :: noise
    real(dp),     intent(out)   :: val
    real(dp), optional, intent(out) :: grad(:)   ! (d+2)
    logical,  optional, intent(out) :: ok

    integer  :: i, j, kk, n, d, info
    real(dp) :: u, logdet, tr, quad, sq_rs

    n = this%n
    d = this%d
    if ( present( ok ) ) ok = .true.

    ! ---- r2 via one BLAS-3 Gram product -------------------------------------
    do kk = 1, d
      this%xs(:,kk) = this%x(:,kk) * sqrt( rho(kk) )
    end do
    call syrk( this%xs, this%g, uplo = 'L', trans = 'N' )
    do j = 1, n
      do i = 1, j - 1
        this%g(i,j) = this%g(j,i)
      end do
    end do

    do j = 1, n
      do i = 1, n
        this%r2(i,j) = max( this%g(i,i) + this%g(j,j) - 2.0_dp * this%g(i,j), 0.0_dp )
        u = sqrt( 5.0_dp * this%r2(i,j) )
        this%kf(i,j) = s2 * ( 1.0_dp + u + u * u / 3.0_dp ) * exp( -u )
      end do
    end do

    this%k = this%kf
    do i = 1, n
      this%k(i,i) = this%k(i,i) + noise + JITTER
    end do

    ! ---- Cholesky ------------------------------------------------------------
    call potrf( this%k, uplo = 'L', info = info )
    if ( info /= 0 ) then
      val = -huge( 1.0_dp )
      if ( present( grad ) ) grad = 0.0_dp
      if ( present( ok ) ) ok = .false.
      return
    end if

    logdet = 0.0_dp
    do i = 1, n
      logdet = logdet + log( this%k(i,i) )
    end do

    this%alpha = this%y
    call potrs( this%k, this%alpha, uplo = 'L', info = info )

    val = -0.5_dp * dot_product( this%y, this%alpha ) - logdet - 0.5_dp * n * LOG_2PI

    if ( .not. present( grad ) ) return

    ! ---- Kinv from the Cholesky factor --------------------------------------
    this%kinv = this%k
    call potri( this%kinv, uplo = 'L', info = info )
    if ( info /= 0 ) then
      val = -huge( 1.0_dp )
      grad = 0.0_dp
      if ( present( ok ) ) ok = .false.
      return
    end if
    do j = 1, n
      do i = 1, j - 1
        this%kinv(i,j) = this%kinv(j,i)
      end do
    end do

    ! W = alpha alpha' - Kinv, so that dlogML/dtheta = 0.5 * sum( W * dK/dtheta )
    do j = 1, n
      do i = 1, n
        this%w(i,j) = this%alpha(i) * this%alpha(j) - this%kinv(i,j)
      end do
    end do

    ! log s2: Kf is linear in s2, hence dKf/d(log s2) = Kf
    grad(1) = 0.5_dp * sum( this%w * this%kf )

    ! log noise: dK/d(log noise) = noise * I
    tr = 0.0_dp
    do i = 1, n
      tr = tr + this%w(i,i)
    end do
    grad(2) = 0.5_dp * noise * tr

    ! ---- log rho_k, as BLAS-3 rather than an O(n^2 d) scalar loop -----------
    !
    !   sum_ij Wd_ij (x_ik - x_jk)^2
    !     = sum_i x_ik^2 rowsum_i + sum_j x_jk^2 colsum_j - 2 x_k' Wd x_k
    !     = 2 sum_i x_ik^2 rowsum_i - 2 dot( x_k, (Wd X)_k )
    !
    ! using Wd = W .* dk/dr2, which is symmetric because W and r2 both are.
    ! One gemm replaces the whole per-dimension double loop.
    !
    this%w = this%w * dk_dr2_matern52( this%r2, s2 )
    do i = 1, n
      this%rs(i) = sum( this%w(i,:) )
    end do
    call gemm( this%w, this%x, this%m )

    do kk = 1, d
      quad  = dot_product( this%x(:,kk), this%m(:,kk) )
      sq_rs = sum( this%x(:,kk) * this%x(:,kk) * this%rs )
      grad(2+kk) = 0.5_dp * ( 2.0_dp * sq_rs - 2.0_dp * quad ) * rho(kk)
    end do
  end subroutine

  !
  ! Posterior mean and standard deviation at new points. Assumes logml has been
  ! called with the same hyperparameters, so that this%k holds their Cholesky
  ! factor and this%alpha the corresponding solve.
  !
  subroutine gp_predict( this, xstar, rho, s2, mu, sd )
    class(gp_ty), intent(inout) :: this
    real(dp),     intent(in)    :: xstar(:,:)   ! (m,d)
    real(dp),     intent(in)    :: rho(:)
    real(dp),     intent(in)    :: s2
    real(dp),     intent(out)   :: mu(:)        ! (m)
    real(dp),     intent(out)   :: sd(:)        ! (m)

    integer  :: m, n, i, info
    real(dp) :: var
    real(dp), allocatable :: ks(:,:), v(:,:)

    n = this%n
    m = size( xstar, 1 )
    allocate( ks(n,m), v(n,m) )

    call matern52_ard( this%x, xstar, rho, s2, ks )

    call gemv( ks, this%alpha, mu, trans = 'T' )

    ! v = L^-1 Ks, so that var = s2 - sum(v*v)
    v = ks
    call trtrs( this%k, v, uplo = 'L', trans = 'N', diag = 'N', info = info )

    do i = 1, m
      var   = s2 - sum( v(:,i) * v(:,i) )
      sd(i) = sqrt( max( var, 1.0e-12_dp ) )
    end do

    deallocate( ks, v )
  end subroutine

end module gp_mo
