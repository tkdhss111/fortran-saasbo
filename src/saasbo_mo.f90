!
! SAASBO -- Sparse Axis-Aligned Subspace Bayesian Optimization.
!
! Eriksson & Jankowiak (2021), "High-Dimensional Bayesian Optimization with
! Sparse Axis-Aligned Subspaces", UAI.
!
!   tau    ~ HalfCauchy(tau0)      global shrinkage
!   rho_k  ~ HalfCauchy(tau)       local, one per dimension
!
! This hierarchy is the whole of "SAAS". It only works under full posterior
! sampling -- a MAP estimate collapses the funnel and the shrinkage is lost --
! which is why NUTS is required rather than optional.
!
! Axis alignment must be preserved by the caller: relevance() reports per
! dimension, so dimension k has to correspond to a quantity of interest. Do not
! apply a transform that mixes coordinates (a softmax over the whole vector,
! say) or the sparsity becomes uninterpretable. For a sum-to-one constraint,
! pin one coordinate and normalize at evaluation time instead.
!
! Unconstrained parameterization handed to NUTS, length d+3:
!   theta(1)       = log s2
!   theta(2)       = log noise
!   theta(3)       = log tau
!   theta(4:3+d)   = log rho_k
!
module saasbo_mo

  use, intrinsic :: iso_fortran_env, only: real64
  use rng_mo,  only: rng_ty, rng_selftest
  use gp_mo,   only: gp_ty
  use nuts_mo, only: target_ty, nuts_sample, nuts_info_ty

  implicit none

  private
  public :: saasbo_ty, saas_target_ty, norm_cdf, norm_pdf

  integer, parameter :: dp = real64

  real(dp), parameter :: LOG_2_OVER_PI = log( 2.0_dp / acos( -1.0_dp ) )

  !
  ! The NUTS target: GP marginal likelihood plus the SAAS prior.
  !
  type, extends(target_ty) :: saas_target_ty
    type(gp_ty) :: gp
    integer     :: d           = 0
    real(dp)    :: tau0        = 0.1_dp
    real(dp)    :: s2_loc      = 0.0_dp
    real(dp)    :: s2_scale    = 2.0_dp
    real(dp)    :: noise_loc   = -6.0_dp
    real(dp)    :: noise_scale = 2.0_dp
  contains
    procedure :: logp_grad => saas_logp_grad
    procedure :: log_prior => saas_log_prior
  end type

  type saasbo_ty
    integer               :: d            = 0
    integer               :: n            = 0
    real(dp), allocatable :: lo(:), hi(:)
    real(dp), allocatable :: x(:,:)          ! (n,d) observations, original units
    real(dp), allocatable :: y(:)            ! (n)   objective values, minimized
    real(dp), allocatable :: draws(:,:)      ! (n_draws, d+3) posterior samples
    real(dp)              :: y_mu         = 0.0_dp
    real(dp)              :: y_sd         = 1.0_dp
    integer               :: n_draws      = 64
    integer               :: n_warmup     = 256
    integer               :: n_candidates = 2000
    !
    ! Observations required before ask() will fit a GP and start choosing.
    !
    ! This MUST be visible to the caller. Previously it was a hidden internal
    ! rule of 2*ndim which silently overrode the caller's initial-design size:
    ! a run seeded with 20 points in 21 dimensions kept sampling at random up
    ! to observation 42 while appearing to have started the search. The only
    ! symptom was relevance() returning its never-fitted sentinel.
    !
    integer               :: n_min_fit    = 0      ! 0 = derive as max(d+2, 8)
    !
    ! Geometry of the acquisition candidates.
    !
    !   'box'      uniform in [lo,hi] -- correct when the objective really is
    !              defined on a box
    !   'simplex'  Dirichlet(cand_alpha) -- for objectives that NORMALIZE the
    !              vector before use
    !
    ! This is not cosmetic. Uniform draws in a box, once normalized, pile up
    ! hard at the centre of the simplex: the normalized sum of iid uniforms
    ! concentrates. In 'box' mode on a normalizing objective the optimizer can
    ! therefore only ever propose near-uniform vectors, and no amount of good
    ! training data will help -- measured: 46 consecutive evaluations with zero
    ! improvement while the optimum sat well outside the reachable region.
    !
    character(8)          :: cand_mode    = 'box'
    real(dp)              :: cand_alpha   = 0.3_dp
    integer               :: seed         = 0
    real(dp)              :: tau0         = 0.1_dp
    integer               :: fit_n        = -1
    logical               :: fitted       = .false.
    type(saas_target_ty)  :: tgt
    type(rng_ty)          :: rng
  contains
    procedure :: init      => saasbo_init
    procedure :: tell      => saasbo_tell
    procedure :: ask       => saasbo_ask
    procedure :: relevance => saasbo_relevance
    procedure :: best      => saasbo_best
    procedure :: report_plan => saasbo_report_plan
    procedure, private :: fit => saasbo_fit
    procedure, private :: ei  => saasbo_ei
  end type

contains

  ! ------------------------------------------------------------------------
  ! Normal CDF / PDF. Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 -- ample
  ! for ranking candidates by expected improvement.
  ! ------------------------------------------------------------------------
  elemental real(dp) function erf_as( x ) result( y )
    real(dp), intent(in) :: x
    real(dp), parameter :: a1 =  0.254829592_dp, a2 = -0.284496736_dp
    real(dp), parameter :: a3 =  1.421413741_dp, a4 = -1.453152027_dp
    real(dp), parameter :: a5 =  1.061405429_dp, p  =  0.3275911_dp
    real(dp) :: t, ax, s
    ax = abs( x )
    s  = sign( 1.0_dp, x )
    t  = 1.0_dp / ( 1.0_dp + p * ax )
    y  = 1.0_dp - ( ( ( ( ( a5 * t + a4 ) * t ) + a3 ) * t + a2 ) * t + a1 ) * t * exp( -ax * ax )
    y  = s * y
  end function

  elemental real(dp) function norm_cdf( z ) result( c )
    real(dp), intent(in) :: z
    c = 0.5_dp * ( 1.0_dp + erf_as( z / sqrt( 2.0_dp ) ) )
  end function

  elemental real(dp) function norm_pdf( z ) result( p )
    real(dp), intent(in) :: z
    p = exp( -0.5_dp * z * z ) / sqrt( 2.0_dp * acos( -1.0_dp ) )
  end function

  ! ------------------------------------------------------------------------
  ! SAAS prior, in the unconstrained parameterization.
  !
  ! HalfCauchy(scale=s) with x = exp(v):
  !   log p(v)   = log(2/pi) - log(s) - log(1 + (x/s)^2) + v     [+v = Jacobian]
  !   d/dv       = 1 - 2 x^2 / (s^2 + x^2)
  !   d/d(log s) = -1 + 2 x^2 / (s^2 + x^2)                      [scale is itself a parameter]
  ! ------------------------------------------------------------------------
  subroutine saas_log_prior( this, theta, lp, grad )
    class(saas_target_ty), intent(inout) :: this
    real(dp),              intent(in)    :: theta(:)
    real(dp),              intent(out)   :: lp
    real(dp),              intent(out)   :: grad(:)

    integer  :: d, kk
    real(dp) :: log_s2, log_noise, log_tau, tau, t2, r2k, rk

    d         = this%d
    log_s2    = theta(1)
    log_noise = theta(2)
    log_tau   = theta(3)
    tau       = exp( log_tau )
    t2        = tau * tau

    grad = 0.0_dp

    ! Normal priors placed directly on the unconstrained scale -> no Jacobian.
    lp = -0.5_dp * ( ( log_s2 - this%s2_loc ) / this%s2_scale )**2
    grad(1) = -( log_s2 - this%s2_loc ) / this%s2_scale**2

    lp = lp - 0.5_dp * ( ( log_noise - this%noise_loc ) / this%noise_scale )**2
    grad(2) = -( log_noise - this%noise_loc ) / this%noise_scale**2

    ! tau ~ HalfCauchy(tau0)
    lp = lp + LOG_2_OVER_PI - log( this%tau0 ) &
            - log( 1.0_dp + t2 / ( this%tau0 * this%tau0 ) ) + log_tau
    grad(3) = 1.0_dp - 2.0_dp * t2 / ( this%tau0 * this%tau0 + t2 )

    ! rho_k ~ HalfCauchy(tau) -- the shrinkage that makes this SAAS
    do kk = 1, d
      rk  = exp( theta(3+kk) )
      r2k = rk * rk
      lp  = lp + LOG_2_OVER_PI - log_tau - log( 1.0_dp + r2k / t2 ) + theta(3+kk)
      grad(3+kk) = 1.0_dp - 2.0_dp * r2k / ( t2 + r2k )
      ! tau is the SCALE of every rho_k, so each contributes to grad(3).
      grad(3) = grad(3) - 1.0_dp + 2.0_dp * r2k / ( t2 + r2k )
    end do
  end subroutine

  subroutine saas_logp_grad( this, theta, logp, grad )
    class(saas_target_ty), intent(inout) :: this
    real(dp),              intent(in)    :: theta(:)
    real(dp),              intent(out)   :: logp
    real(dp),              intent(out)   :: grad(:)

    integer  :: d, kk
    real(dp) :: s2, noise, lml, lp
    real(dp), allocatable :: rho(:), g_lml(:), g_lp(:)
    logical  :: ok

    d = this%d
    allocate( rho(d), g_lml(d+2), g_lp(d+3) )

    ! Guard the exp() before it can become a NaN kernel that LAPACK reports as
    ! a bad factorization rather than as an out-of-range proposal.
    if ( any( theta(1:3+d) > 30.0_dp ) .or. any( theta(1:3+d) < -30.0_dp ) ) then
      logp = -huge( 1.0_dp )
      grad = 0.0_dp
      return
    end if

    s2    = exp( theta(1) )
    noise = exp( theta(2) )
    do kk = 1, d
      rho(kk) = exp( theta(3+kk) )
    end do

    call this%gp%logml( rho, s2, noise, lml, g_lml, ok )
    if ( .not. ok ) then
      logp = -huge( 1.0_dp )
      grad = 0.0_dp
      return
    end if

    call this%log_prior( theta, lp, g_lp )

    logp = lml + lp
    grad = g_lp
    grad(1) = grad(1) + g_lml(1)
    grad(2) = grad(2) + g_lml(2)
    do kk = 1, d
      grad(3+kk) = grad(3+kk) + g_lml(2+kk)
    end do
  end subroutine

  ! ------------------------------------------------------------------------
  ! Optimizer
  ! ------------------------------------------------------------------------
  subroutine saasbo_init( this, ndim, lo, hi, seed, tau0, n_draws, n_warmup, n_candidates )
    class(saasbo_ty), intent(inout) :: this
    integer,          intent(in)    :: ndim
    real(dp),         intent(in)    :: lo(:), hi(:)
    integer,  optional, intent(in)  :: seed, n_draws, n_warmup, n_candidates
    real(dp), optional, intent(in)  :: tau0

    ! A build without wrapping integer arithmetic makes every RNG seed produce
    ! an identical stream, silently. Refuse to run rather than return results
    ! that look fine and are not.
    if ( .not. rng_selftest() ) error stop &
      'saasbo: RNG self-test failed -- rebuild with -fno-strict-overflow (ifx) or -fwrapv (gfortran)'

    this%d = ndim
    allocate( this%lo, source = lo )
    allocate( this%hi, source = hi )
    if ( any( this%hi <= this%lo ) ) error stop 'saasbo: hi must exceed lo in every dimension'

    if ( present( seed ) )         this%seed         = seed
    if ( present( tau0 ) )         this%tau0         = tau0
    if ( present( n_draws ) )      this%n_draws      = n_draws
    if ( present( n_warmup ) )     this%n_warmup     = n_warmup
    if ( present( n_candidates ) ) this%n_candidates = n_candidates

    allocate( this%x(0,ndim), this%y(0) )
    this%n      = 0
    this%fit_n  = -1
    this%fitted = .false.
    this%tgt%d    = ndim
    this%tgt%tau0 = this%tau0
    if ( this%n_min_fit <= 0 ) this%n_min_fit = max( ndim + 2, 8 )
    call this%rng%seed( this%seed )
  end subroutine

  !
  ! Report when the GP will actually take over. Call this after init and before
  ! the loop: a caller who seeds fewer points than n_min_fit is still sampling
  ! at random long after they believe the search began, and nothing else in the
  ! output says so.
  !
  subroutine saasbo_report_plan( this, n_init )
    class(saasbo_ty), intent(in) :: this
    integer,          intent(in) :: n_init
    write( *, '(a,i0,a,i0)' ) '  dimensions ', this%d, '   GP fits from observation ', this%n_min_fit
    if ( n_init < this%n_min_fit ) then
      write( *, '(a,i0,a,i0,a)' ) &
        '  NOTE initial design is ', n_init, ' points but the GP needs ', this%n_min_fit, &
        ' -- evaluations in between are RANDOM, not chosen'
    end if
  end subroutine

  subroutine saasbo_tell( this, x, y )
    class(saasbo_ty), intent(inout) :: this
    real(dp),         intent(in)    :: x(:,:)     ! (m,d) original units
    real(dp),         intent(in)    :: y(:)       ! (m)

    integer :: m, nn
    real(dp), allocatable :: xt(:,:), yt(:)

    m = size( x, 1 )
    if ( size( x, 2 ) /= this%d ) error stop 'saasbo: x has the wrong number of columns'
    if ( size( y ) /= m )         error stop 'saasbo: x and y have different lengths'

    nn = this%n + m
    allocate( xt(nn,this%d), yt(nn) )
    if ( this%n > 0 ) then
      xt(1:this%n,:) = this%x
      yt(1:this%n)   = this%y
    end if
    xt(this%n+1:nn,:) = x
    yt(this%n+1:nn)   = y

    call move_alloc( xt, this%x )
    call move_alloc( yt, this%y )
    this%n = nn
  end subroutine

  subroutine saasbo_fit( this )
    class(saasbo_ty), intent(inout) :: this
    real(dp), allocatable :: z(:,:), ys(:), theta0(:)
    type(nuts_info_ty) :: info
    integer :: i, kk

    allocate( z(this%n,this%d), ys(this%n) )
    do kk = 1, this%d
      z(:,kk) = ( this%x(:,kk) - this%lo(kk) ) / ( this%hi(kk) - this%lo(kk) )
    end do

    this%y_mu = sum( this%y ) / real( this%n, dp )
    this%y_sd = sqrt( sum( ( this%y - this%y_mu )**2 ) / real( this%n, dp ) )
    if ( this%y_sd < 1.0e-12_dp ) this%y_sd = 1.0_dp
    ys = ( this%y - this%y_mu ) / this%y_sd

    call this%tgt%gp%set_data( z, ys )
    this%tgt%d    = this%d
    this%tgt%tau0 = this%tau0

    allocate( theta0(this%d+3) )
    theta0(1) = 0.0_dp
    theta0(2) = -6.0_dp
    theta0(3) = log( this%tau0 )
    do i = 4, this%d + 3
      theta0(i) = 0.0_dp
    end do

    if ( allocated( this%draws ) ) deallocate( this%draws )
    allocate( this%draws(this%n_draws, this%d+3) )

    ! target_accept high: the half-Cauchy hierarchy induces a funnel.
    call nuts_sample( this%tgt, theta0, this%n_draws, this%n_warmup, &
                      this%seed + this%n, 0.9_dp, this%draws, info )

    this%fit_n  = this%n
    this%fitted = .true.
  end subroutine

  !
  ! Expected improvement, averaged over the hyperparameter posterior.
  !
  subroutine saasbo_ei( this, zc, out )
    class(saasbo_ty), intent(inout) :: this
    real(dp),         intent(in)    :: zc(:,:)    ! (m,d) unit cube
    real(dp),         intent(out)   :: out(:)     ! (m)

    integer  :: m, i, j, kk
    real(dp) :: s2, noise, best, lml, zz
    real(dp), allocatable :: rho(:), mu(:), sd(:)
    logical  :: ok

    m = size( zc, 1 )
    allocate( rho(this%d), mu(m), sd(m) )
    out  = 0.0_dp
    best = minval( this%tgt%gp%y )

    do j = 1, this%n_draws
      s2    = exp( this%draws(j,1) )
      noise = exp( this%draws(j,2) )
      do kk = 1, this%d
        rho(kk) = exp( this%draws(j,3+kk) )
      end do
      ! Refresh the Cholesky factor and alpha for this draw before predicting.
      call this%tgt%gp%logml( rho, s2, noise, lml, ok = ok )
      if ( .not. ok ) cycle
      call this%tgt%gp%predict( zc, rho, s2, mu, sd )
      do i = 1, m
        zz = ( best - mu(i) ) / sd(i)
        out(i) = out(i) + ( best - mu(i) ) * norm_cdf( zz ) + sd(i) * norm_pdf( zz )
      end do
    end do
    out = out / real( this%n_draws, dp )
  end subroutine

  function saasbo_ask( this ) result( xnext )
    class(saasbo_ty), intent(inout) :: this
    real(dp) :: xnext(this%d)

    integer  :: i, kk, ibest, pass
    real(dp) :: step, ei_inc
    real(dp), allocatable :: zc(:,:), ei(:), z(:), trial(:,:), etr(:), alph(:)

    allocate( z(this%d) )

    if ( this%n < this%n_min_fit ) then
      ! Too little data for a GP worth trusting -- stay random, but in the
      ! SAME geometry the search will use, or the initial design explores a
      ! different space from the optimizer.
      if ( this%cand_mode == 'simplex' ) then
        allocate( alph(this%d), source = this%cand_alpha )
        call this%rng%dirichlet( alph, z )
        deallocate( alph )
        xnext = z
      else
        do kk = 1, this%d
          z(kk) = this%rng%uniform()
        end do
        xnext = this%lo + z * ( this%hi - this%lo )
      end if
      return
    end if

    if ( this%fit_n /= this%n ) call this%fit()

    allocate( zc(this%n_candidates, this%d), ei(this%n_candidates), alph(this%d) )
    if ( this%cand_mode == 'simplex' ) then
      alph = this%cand_alpha
      do i = 1, this%n_candidates
        call this%rng%dirichlet( alph, zc(i,:) )
      end do
    else
      do i = 1, this%n_candidates
        do kk = 1, this%d
          zc(i,kk) = this%rng%uniform()
        end do
      end do
    end if
    call this%ei( zc, ei )
    ibest  = maxloc( ei, dim = 1 )
    z      = zc(ibest,:)
    ei_inc = ei(ibest)

    ! Coordinate-wise local refinement around the incumbent best candidate.
    allocate( trial(2,this%d), etr(2) )
    step = 0.05_dp
    do pass = 1, 3
      do kk = 1, this%d
        trial(1,:) = z
        trial(2,:) = z
        trial(1,kk) = max( 0.0_dp, z(kk) - step )
        trial(2,kk) = min( 1.0_dp, z(kk) + step )
        call this%ei( trial, etr )
        i = maxloc( etr, dim = 1 )
        if ( etr(i) > ei_inc ) then
          z      = trial(i,:)
          ei_inc = etr(i)
        end if
      end do
    end do

    xnext = this%lo + z * ( this%hi - this%lo )
  end function

  !
  ! Posterior mean inverse squared lengthscale per dimension. Large means the
  ! objective varies along that dimension, i.e. it matters.
  !
  function saasbo_relevance( this ) result( rel )
    class(saasbo_ty), intent(in) :: this
    real(dp) :: rel(this%d)
    integer  :: kk
    if ( .not. this%fitted ) then
      rel = -1.0_dp
      return
    end if
    do kk = 1, this%d
      rel(kk) = sum( exp( this%draws(:,3+kk) ) ) / real( this%n_draws, dp )
    end do
  end function

  subroutine saasbo_best( this, xbest, ybest )
    class(saasbo_ty), intent(in)  :: this
    real(dp),         intent(out) :: xbest(:)
    real(dp),         intent(out) :: ybest
    integer :: i
    i = minloc( this%y, dim = 1 )
    xbest = this%x(i,:)
    ybest = this%y(i)
  end subroutine

end module saasbo_mo
