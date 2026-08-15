!
! No-U-Turn Sampler with dual-averaging step-size adaptation.
!
! Hoffman & Gelman (2014), "The No-U-Turn Sampler", Algorithm 6.
!
! The sampler carries no model knowledge. It talks to an abstract target type
! exposing logp_grad, so the same code samples a GP posterior, a test Gaussian,
! or anything else with a differentiable log density.
!
! Note on divergences: s == 0 has two quite different causes -- an energy
! divergence, and a U-turn -- and a U-turn is the NORMAL way a trajectory ends.
! They are tracked separately below. Conflating them reports a correct sampler
! as thousands of divergences, which is exactly what happened in the reference
! implementation before it was caught by checking the moments instead.
!
module nuts_mo

  use, intrinsic :: iso_fortran_env, only: real64
  use rng_mo, only: rng_ty

  implicit none

  private
  public :: target_ty, nuts_sample, nuts_info_ty

  integer, parameter :: dp = real64

  integer,  parameter :: MAX_TREE_DEPTH = 10
  real(dp), parameter :: DELTA_MAX      = 1000.0_dp

  type, abstract :: target_ty
  contains
    procedure(logp_grad_i), deferred :: logp_grad
  end type

  abstract interface
    subroutine logp_grad_i( this, theta, logp, grad )
      import :: target_ty, dp
      class(target_ty), intent(inout) :: this
      real(dp),         intent(in)    :: theta(:)
      real(dp),         intent(out)   :: logp
      real(dp),         intent(out)   :: grad(:)
    end subroutine
  end interface

  type nuts_info_ty
    real(dp) :: step_size   = 0.0_dp
    integer  :: divergences = 0
    real(dp) :: accept_rate = 0.0_dp
  end type

  ! Bundles the state threaded through the recursion, so that build_tree keeps
  ! a readable signature instead of twelve separate arguments.
  type tree_ty
    real(dp), allocatable :: tm(:), rm(:), gm(:)   ! leftmost  theta, momentum, grad
    real(dp), allocatable :: tp(:), rp(:), gp(:)   ! rightmost
    real(dp), allocatable :: tprime(:)             ! proposal
    real(dp)              :: logp_prime = 0.0_dp
    integer               :: n          = 0        ! slice-valid points
    integer               :: s          = 1        ! continue flag
    real(dp)              :: alpha      = 0.0_dp
    integer               :: n_alpha    = 0
    logical               :: diverged   = .false.
  end type

contains

  subroutine leapfrog( tgt, theta, r, grad, eps, theta_new, r_new, grad_new, logp_new )
    class(target_ty), intent(inout) :: tgt
    real(dp),         intent(in)    :: theta(:), r(:), grad(:), eps
    real(dp),         intent(out)   :: theta_new(:), r_new(:), grad_new(:), logp_new
    real(dp), allocatable :: r_half(:)

    allocate( r_half, source = r + 0.5_dp * eps * grad )
    theta_new = theta + eps * r_half
    call tgt%logp_grad( theta_new, logp_new, grad_new )
    r_new = r_half + 0.5_dp * eps * grad_new
  end subroutine

  pure real(dp) function joint_of( logp, r ) result( j )
    real(dp), intent(in) :: logp, r(:)
    j = logp - 0.5_dp * dot_product( r, r )
  end function

  recursive subroutine build_tree( tgt, theta, r, grad, logu, v, depth, eps, joint0, rng, t )
    class(target_ty), intent(inout) :: tgt
    real(dp),         intent(in)    :: theta(:), r(:), grad(:), logu, eps, joint0
    integer,          intent(in)    :: v, depth
    type(rng_ty),     intent(inout) :: rng
    type(tree_ty),    intent(out)   :: t

    type(tree_ty) :: t2
    real(dp), allocatable :: tn(:), rn(:), gn(:), dtheta(:)
    real(dp) :: logp_n, joint
    integer  :: d
    logical  :: no_uturn

    d = size( theta )
    allocate( tn(d), rn(d), gn(d) )

    if ( depth == 0 ) then
      call leapfrog( tgt, theta, r, grad, v * eps, tn, rn, gn, logp_n )
      joint = joint_of( logp_n, rn )

      t%diverged = .not. ( ( joint - logu ) > -DELTA_MAX )
      t%s        = merge( 0, 1, t%diverged )
      t%n        = merge( 1, 0, logu <= joint )
      if ( joint - joint0 < 0.0_dp ) then
        t%alpha = exp( min( joint - joint0, 0.0_dp ) )
      else
        t%alpha = 1.0_dp
      end if
      if ( .not. ( t%alpha == t%alpha ) ) t%alpha = 0.0_dp   ! NaN guard
      t%n_alpha = 1

      allocate( t%tm, source = tn ); allocate( t%rm, source = rn ); allocate( t%gm, source = gn )
      allocate( t%tp, source = tn ); allocate( t%rp, source = rn ); allocate( t%gp, source = gn )
      allocate( t%tprime, source = tn )
      t%logp_prime = logp_n
      return
    end if

    call build_tree( tgt, theta, r, grad, logu, v, depth - 1, eps, joint0, rng, t )

    if ( t%s == 1 ) then
      if ( v == -1 ) then
        call build_tree( tgt, t%tm, t%rm, t%gm, logu, v, depth - 1, eps, joint0, rng, t2 )
        t%tm = t2%tm; t%rm = t2%rm; t%gm = t2%gm
      else
        call build_tree( tgt, t%tp, t%rp, t%gp, logu, v, depth - 1, eps, joint0, rng, t2 )
        t%tp = t2%tp; t%rp = t2%rp; t%gp = t2%gp
      end if

      ! Progressive multinomial update across the two subtrees.
      if ( t2%n > 0 ) then
        if ( rng%uniform() < real( t2%n, dp ) / real( max( t%n + t2%n, 1 ), dp ) ) then
          t%tprime     = t2%tprime
          t%logp_prime = t2%logp_prime
        end if
      end if

      t%alpha    = t%alpha + t2%alpha
      t%n_alpha  = t%n_alpha + t2%n_alpha
      t%n        = t%n + t2%n
      t%diverged = t%diverged .or. t2%diverged

      allocate( dtheta, source = t%tp - t%tm )
      no_uturn = ( dot_product( dtheta, t%rm ) >= 0.0_dp ) .and. &
                 ( dot_product( dtheta, t%rp ) >= 0.0_dp )
      t%s = merge( 1, 0, t2%s == 1 .and. no_uturn )
    end if
  end subroutine

  ! Heuristic initial step size, Hoffman & Gelman Algorithm 4.
  real(dp) function find_reasonable_epsilon( tgt, theta0, rng ) result( eps )
    class(target_ty), intent(inout) :: tgt
    real(dp),         intent(in)    :: theta0(:)
    type(rng_ty),     intent(inout) :: rng

    real(dp), allocatable :: r0(:), grad0(:), tn(:), rn(:), gn(:)
    real(dp) :: logp0, logp1, joint0, joint1, a
    integer  :: d, i

    d = size( theta0 )
    allocate( r0(d), grad0(d), tn(d), rn(d), gn(d) )

    eps = 1.0_dp
    call tgt%logp_grad( theta0, logp0, grad0 )
    do i = 1, d
      r0(i) = rng%normal()
    end do
    joint0 = joint_of( logp0, r0 )

    call leapfrog( tgt, theta0, r0, grad0, eps, tn, rn, gn, logp1 )
    joint1 = joint_of( logp1, rn )
    if ( .not. ( joint1 == joint1 ) ) joint1 = -huge( 1.0_dp )

    a = merge( 1.0_dp, -1.0_dp, ( joint1 - joint0 ) > log( 0.5_dp ) )
    do i = 1, 100
      if ( a * ( joint1 - joint0 ) <= a * log( 0.5_dp ) ) exit
      eps = eps * 2.0_dp**a
      call leapfrog( tgt, theta0, r0, grad0, eps, tn, rn, gn, logp1 )
      joint1 = joint_of( logp1, rn )
      if ( .not. ( joint1 == joint1 ) ) joint1 = -huge( 1.0_dp )
    end do
  end function

  !
  ! Draw n_draws samples after n_warmup adaptation steps.
  !
  ! target_accept 0.8 is the usual choice; raise toward 0.9-0.95 for the funnel
  ! geometry a half-Cauchy hierarchy induces.
  !
  subroutine nuts_sample( tgt, theta0, n_draws, n_warmup, seed, target_accept, draws, info )
    class(target_ty), intent(inout) :: tgt
    real(dp),         intent(in)    :: theta0(:)
    integer,          intent(in)    :: n_draws, n_warmup, seed
    real(dp),         intent(in)    :: target_accept
    real(dp),         intent(out)   :: draws(:,:)      ! (n_draws, d)
    type(nuts_info_ty), intent(out) :: info

    type(rng_ty)  :: rng
    type(tree_ty) :: t
    real(dp), allocatable :: theta(:), grad(:), r0(:), dtheta(:)
    real(dp), allocatable :: tm(:), rm(:), gm(:), tp(:), rp(:), gp(:), theta_new(:)
    real(dp) :: logp, logp_new, joint0, logu, eps, mu, log_eps_bar, h_bar
    real(dp) :: log_eps, eta, frac, accept_sum, alpha_bar
    integer  :: d, i, it, n_total, depth, n, s
    logical  :: iter_diverged, no_uturn

    real(dp), parameter :: GAMMA_DA = 0.05_dp, T0_DA = 10.0_dp, KAPPA_DA = 0.75_dp

    d = size( theta0 )
    n_total = n_warmup + n_draws
    call rng%seed( seed )

    allocate( theta, source = theta0 )
    allocate( grad(d), r0(d), theta_new(d) )
    allocate( tm(d), rm(d), gm(d), tp(d), rp(d), gp(d) )

    call tgt%logp_grad( theta, logp, grad )

    eps         = find_reasonable_epsilon( tgt, theta, rng )
    mu          = log( 10.0_dp * eps )
    log_eps_bar = 0.0_dp
    h_bar       = 0.0_dp
    accept_sum  = 0.0_dp
    info%divergences = 0

    do it = 1, n_total

      do i = 1, d
        r0(i) = rng%normal()
      end do
      joint0 = joint_of( logp, r0 )
      logu   = joint0 - rng%exponential()      ! slice variable, kept in log space

      tm = theta; tp = theta
      rm = r0;    rp = r0
      gm = grad;  gp = grad
      depth = 0; n = 1; s = 1
      theta_new = theta; logp_new = logp
      alpha_bar = 0.0_dp
      iter_diverged = .false.

      do while ( s == 1 .and. depth < MAX_TREE_DEPTH )
        if ( rng%uniform() < 0.5_dp ) then
          call build_tree( tgt, tp, rp, gp, logu, 1, depth, eps, joint0, rng, t )
          tp = t%tp; rp = t%rp; gp = t%gp
        else
          call build_tree( tgt, tm, rm, gm, logu, -1, depth, eps, joint0, rng, t )
          tm = t%tm; rm = t%rm; gm = t%gm
        end if

        if ( t%s == 1 ) then
          if ( rng%uniform() < min( 1.0_dp, real( t%n, dp ) / real( n, dp ) ) ) then
            theta_new = t%tprime
            logp_new  = t%logp_prime
          end if
        end if

        iter_diverged = iter_diverged .or. t%diverged
        alpha_bar     = t%alpha / real( t%n_alpha, dp )
        n             = n + t%n

        if ( allocated( dtheta ) ) deallocate( dtheta )
        allocate( dtheta, source = tp - tm )
        no_uturn = ( dot_product( dtheta, rm ) >= 0.0_dp ) .and. &
                   ( dot_product( dtheta, rp ) >= 0.0_dp )
        s = merge( 1, 0, t%s == 1 .and. no_uturn )
        depth = depth + 1
      end do

      if ( iter_diverged ) info%divergences = info%divergences + 1

      theta = theta_new
      call tgt%logp_grad( theta, logp, grad )
      accept_sum = accept_sum + alpha_bar

      if ( it <= n_warmup ) then
        frac        = 1.0_dp / ( real( it, dp ) + T0_DA )
        h_bar       = ( 1.0_dp - frac ) * h_bar + frac * ( target_accept - alpha_bar )
        log_eps     = mu - sqrt( real( it, dp ) ) / GAMMA_DA * h_bar
        eta         = real( it, dp )**( -KAPPA_DA )
        log_eps_bar = eta * log_eps + ( 1.0_dp - eta ) * log_eps_bar
        eps         = exp( log_eps )
      else
        if ( it == n_warmup + 1 ) eps = exp( log_eps_bar )
        draws(it - n_warmup, :) = theta
      end if
    end do

    info%step_size   = eps
    info%accept_rate = accept_sum / real( n_total, dp )
  end subroutine

end module nuts_mo
