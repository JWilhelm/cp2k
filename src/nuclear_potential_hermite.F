!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2027 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Integrals of two Cartesian Gaussians with the screened potential of many nuclei C,
!>
!>          V(r) = -Σ_C Z_C erfc(κ^(1/2) |r - C|)/|r - C|,
!>
!>        and their derivatives. The product of two primitive Gaussians is a sum of Hermite Gaussians
!>        Λ_tuv(r - P) at one point P (McMurchie and Davidson, J. Comput. Phys. 26, 218 (1978)),
!>
!>          χ_a(r) χ_b(r) = Σ_tuv E^x_t E^y_u E^z_v Λ_tuv(r - P),   p = ζ_a + ζ_b.
!>
!>        The integrals of Λ_tuv with V are summed over all nuclei first,
!>
!>          H_tuv = Σ_C ∂^t_x ∂^u_y ∂^v_z v_C(P),
!>          v_C(P) = -Z_C 2π/p [F_0(p R²) - (ρ/p)^(1/2) F_0(ρ R²)],  R = |P - C|,  ρ = pκ/(p + κ),
!>
!>        so that the sum over the nuclei does not depend on the number of functions χ_a χ_b.
!> \par History
!>      01.2027 created
! **************************************************************************************************
MODULE nuclear_potential_hermite
   USE gamma,                           ONLY: fgamma => fgamma_0
   USE kinds,                           ONLY: dp
   USE mathconstants,                   ONLY: pi
   USE orbital_pointers,                ONLY: coset,&
                                              indco,&
                                              ncoset
#include "./base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'nuclear_potential_hermite'

   ! nuclei treated together in the innermost loops
   INTEGER, PARAMETER, PRIVATE          :: nuclei_per_batch = 32

   PUBLIC :: screened_nuclei_type, potential_integrals_of_nuclei, potential_gradient_of_nuclei

   ! nuclei C around the atom A
   TYPE screened_nuclei_type
      INTEGER                                            :: n = 0
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atom
      ! C - A and Z_C
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: rac
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: z
   END TYPE screened_nuclei_type

CONTAINS

! **************************************************************************************************
!> \brief Integrals of the primitive Gaussians of two sets a and b with the potential V of all
!>        nuclei, <a|V|b> and <∇a|V|∇b>, and Σ_C Z_C <a|exp(-κ|r - C|²)|b>.
!> \param la_min smallest l of the set a
!> \param la_max largest l of the set a
!> \param zeta exponents ζ_a
!> \param lb_min smallest l of the set b
!> \param lb_max largest l of the set b
!> \param zetb exponents ζ_b
!> \param rab B - A
!> \param nuclei nuclei C
!> \param kappa κ
!> \param eps_integral nuclei with a smaller estimate of the integral are left out
!> \param v_ab <a|V|b>, indexed (Cartesian functions with l = 0, ..., l_max of every primitive); added
!> \param pvp_ab <∇a|V|∇b>, added
!> \param gaussian_ab Σ_C Z_C <a|exp(-κ|r - C|²)|b>, added
!> \param pvxp_ab Σ_βγ ε_αβγ <∂_β a|V|∂_γ b>, third index α; added
! **************************************************************************************************
   SUBROUTINE potential_integrals_of_nuclei(la_min, la_max, zeta, lb_min, lb_max, zetb, rab, nuclei, &
                                            kappa, eps_integral, v_ab, pvp_ab, gaussian_ab, pvxp_ab)
      INTEGER, INTENT(IN)                                :: la_min, la_max
      REAL(KIND=dp), INTENT(IN)                          :: zeta(:)
      INTEGER, INTENT(IN)                                :: lb_min, lb_max
      REAL(KIND=dp), INTENT(IN)                          :: zetb(:), rab(3)
      TYPE(screened_nuclei_type), INTENT(IN)             :: nuclei
      REAL(KIND=dp), INTENT(IN)                          :: kappa, eps_integral
      REAL(KIND=dp), INTENT(INOUT)                       :: v_ab(:, :), pvp_ab(:, :), &
                                                            gaussian_ab(:, :)
      REAL(KIND=dp), INTENT(INOUT), OPTIONAL             :: pvxp_ab(:, :, :)

      INTEGER                                            :: a(3), alpha, axis_a, axis_b, b(3), i, &
                                                            ico, ipgf, jco, jpgf, l_sum, m(3), &
                                                            n(3), na, nb, sign
      LOGICAL                                            :: negligible
      REAL(KIND=dp)                                      :: p, prefactor, rap(3)
      REAL(KIND=dp), DIMENSION(0:la_max+lb_max+2, 0:&
         la_max+1, 0:lb_max+1, 3)                        :: e, e_da, e_dadb, e_db
      REAL(KIND=dp), DIMENSION(0:la_max+lb_max+2, 3)     :: factor
      REAL(KIND=dp), DIMENSION(ncoset(la_max+lb_max+2))  :: h_gaussian, h_potential

      l_sum = la_max + lb_max + 2
      DO jpgf = 1, SIZE(zetb)
         nb = (jpgf - 1)*ncoset(lb_max)
         DO ipgf = 1, SIZE(zeta)
            na = (ipgf - 1)*ncoset(la_max)
            p = zeta(ipgf) + zetb(jpgf)
            rap(:) = zetb(jpgf)/p*rab
            prefactor = EXP(-zeta(ipgf)*zetb(jpgf)/p*SUM(rab**2))
            IF (prefactor*(pi/p)**1.5_dp*MAXVAL(nuclei%z(1:nuclei%n)) < eps_integral) CYCLE
            CALL hermite_integrals_summed_over_nuclei(p, rap, nuclei, kappa, l_sum, &
                                                      eps_integral/(prefactor*(pi/p)**1.5_dp), &
                                                      h_potential, h_gaussian, negligible)
            IF (negligible) CYCLE
            ! E_t, and E_t of the products ∂a b, a ∂b and ∂a ∂b in every direction
            CALL hermite_coefficients(p, rap, rap - rab, e)
            CALL differentiate_first_function(zeta(ipgf), e, e_da)
            CALL differentiate_second_function(zetb(jpgf), e, e_db)
            CALL differentiate_second_function(zetb(jpgf), e_da, e_dadb)
            DO jco = ncoset(lb_min - 1) + 1, ncoset(lb_max)
               b(:) = indco(:, jco)
               DO ico = ncoset(la_min - 1) + 1, ncoset(la_max)
                  a(:) = indco(:, ico)
                  n(:) = a + b
                  ASSOCIATE (x => e(:, a(1), b(1), 1), y => e(:, a(2), b(2), 2), z => e(:, a(3), b(3), 3))
                     v_ab(na + ico, nb + jco) = v_ab(na + ico, nb + jco) + &
                                                prefactor*sum_of_hermite_integrals(x, y, z, n, h_potential)
                     gaussian_ab(na + ico, nb + jco) = gaussian_ab(na + ico, nb + jco) + &
                                                       prefactor*sum_of_hermite_integrals(x, y, z, n, h_gaussian)
                     pvp_ab(na + ico, nb + jco) = &
                        pvp_ab(na + ico, nb + jco) + prefactor* &
                        (sum_of_hermite_integrals(e_dadb(:, a(1), b(1), 1), y, z, n + [2, 0, 0], h_potential) + &
                         sum_of_hermite_integrals(x, e_dadb(:, a(2), b(2), 2), z, n + [0, 2, 0], h_potential) + &
                         sum_of_hermite_integrals(x, y, e_dadb(:, a(3), b(3), 3), n + [0, 0, 2], h_potential))
                  END ASSOCIATE
                  IF (.NOT. PRESENT(pvxp_ab)) CYCLE
                  ! ε_αβγ is the sign of the permutation: (β, γ) = (α + 1, α + 2) and (α + 2, α + 1)
                  DO alpha = 1, 3
                     DO sign = 1, -1, -2
                        axis_a = MODULO(alpha + MERGE(0, 1, sign == 1), 3) + 1
                        axis_b = MODULO(alpha + MERGE(1, 0, sign == 1), 3) + 1
                        DO i = 1, 3
                           factor(:, i) = e(:, a(i), b(i), i)
                        END DO
                        factor(:, axis_a) = e_da(:, a(axis_a), b(axis_a), axis_a)
                        factor(:, axis_b) = e_db(:, a(axis_b), b(axis_b), axis_b)
                        m(:) = n + 1
                        m(alpha) = n(alpha)
                        pvxp_ab(na + ico, nb + jco, alpha) = &
                           pvxp_ab(na + ico, nb + jco, alpha) + sign*prefactor* &
                           sum_of_hermite_integrals(factor(:, 1), factor(:, 2), factor(:, 3), m, h_potential)
                     END DO
                  END DO
               END DO
            END DO
         END DO
      END DO

   END SUBROUTINE potential_integrals_of_nuclei

! **************************************************************************************************
!> \brief Derivatives of
!>
!>          E = Σ_ab [W^V_ab <a|V|b> + W^pVp_ab <∇a|V|∇b> + W^G_ab Σ_C Z_C <a|exp(-κ|r - C|²)|b>]
!>
!>        with respect to A and to every nucleus C. With the Hermite weights
!>        D_tuv = Σ_ab W_ab E^x_t E^y_u E^z_v, dE/dC_x = -Σ_tuv D_tuv ∂^(t+1)_x ∂^u_y ∂^v_z v_C(P);
!>        dE/dB follows from the translation of all atoms.
!> \param la_min smallest l of the set a
!> \param la_max largest l of the set a
!> \param zeta exponents ζ_a
!> \param lb_min smallest l of the set b
!> \param lb_max largest l of the set b
!> \param zetb exponents ζ_b
!> \param rab B - A
!> \param nuclei nuclei C
!> \param kappa κ
!> \param eps_energy nuclei with a smaller estimate of the energy are left out
!> \param weight W^V, W^pVp, W^G (third index), indexed as v_ab of potential_integrals_of_nuclei
!> \param dE_dA dE/dA
!> \param dE_dC dE/dC of every nucleus, added
! **************************************************************************************************
   SUBROUTINE potential_gradient_of_nuclei(la_min, la_max, zeta, lb_min, lb_max, zetb, rab, nuclei, &
                                           kappa, eps_energy, weight, dE_dA, dE_dC)
      INTEGER, INTENT(IN)                                :: la_min, la_max
      REAL(KIND=dp), INTENT(IN)                          :: zeta(:)
      INTEGER, INTENT(IN)                                :: lb_min, lb_max
      REAL(KIND=dp), INTENT(IN)                          :: zetb(:), rab(3)
      TYPE(screened_nuclei_type), INTENT(IN)             :: nuclei
      REAL(KIND=dp), INTENT(IN)                          :: kappa, eps_energy, weight(:, :, :)
      REAL(KIND=dp), INTENT(OUT)                         :: dE_dA(3)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dC(:, :)

      INTEGER                                            :: a(3), axis, b(3), i, ico, ipgf, jco, &
                                                            jpgf, k, l_sum, m(3), n(3), na, nb
      LOGICAL                                            :: negligible
      REAL(KIND=dp)                                      :: gradient, largest, p, prefactor, rap(3), &
                                                            w(3)
      REAL(KIND=dp), DIMENSION(0:la_max+lb_max+3, 0:&
         la_max+2, 0:lb_max+1, 3)                        :: e, e_da, e_dada_db, e_dadb
      REAL(KIND=dp), DIMENSION(0:la_max+lb_max+3, 3)     :: factor
      REAL(KIND=dp), DIMENSION(ncoset(la_max+lb_max+3))  :: d_gaussian, d_potential, h_gaussian, &
                                                            h_potential

      dE_dA(:) = 0.0_dp
      ! D_tuv is zero for t + u + v > l_a + l_b + 2
      l_sum = la_max + lb_max + 3
      DO jpgf = 1, SIZE(zetb)
         nb = (jpgf - 1)*ncoset(lb_max)
         DO ipgf = 1, SIZE(zeta)
            na = (ipgf - 1)*ncoset(la_max)
            p = zeta(ipgf) + zetb(jpgf)
            rap(:) = zetb(jpgf)/p*rab
            ASSOCIATE (w_ab => weight(na + 1:na + ncoset(la_max), nb + 1:nb + ncoset(lb_max), :))
               ! ∇a ∇b is at most of the order of 4 ζ_a ζ_b a b
               largest = MAX(MAXVAL(ABS(w_ab(:, :, 1))), 4.0_dp*zeta(ipgf)*zetb(jpgf)*MAXVAL(ABS(w_ab(:, :, 2))), &
                             MAXVAL(ABS(w_ab(:, :, 3))))
            END ASSOCIATE
            IF (largest == 0.0_dp) CYCLE
            prefactor = EXP(-zeta(ipgf)*zetb(jpgf)/p*SUM(rab**2))
            IF (largest*prefactor*(pi/p)**1.5_dp*MAXVAL(nuclei%z(1:nuclei%n)) < eps_energy) CYCLE
            CALL hermite_coefficients(p, rap, rap - rab, e)
            CALL differentiate_first_function(zeta(ipgf), e, e_da)
            CALL differentiate_second_function(zetb(jpgf), e_da, e_dadb)
            CALL differentiate_first_function(zeta(ipgf), e_dadb, e_dada_db)

            ! D_tuv
            d_potential(:) = 0.0_dp
            d_gaussian(:) = 0.0_dp
            DO jco = ncoset(lb_min - 1) + 1, ncoset(lb_max)
               b(:) = indco(:, jco)
               DO ico = ncoset(la_min - 1) + 1, ncoset(la_max)
                  a(:) = indco(:, ico)
                  n(:) = a + b
                  w(:) = prefactor*weight(na + ico, nb + jco, :)
                  ASSOCIATE (x => e(:, a(1), b(1), 1), y => e(:, a(2), b(2), 2), z => e(:, a(3), b(3), 3))
                     CALL add_hermite_product(w(1), x, y, z, n, d_potential)
                     CALL add_hermite_product(w(3), x, y, z, n, d_gaussian)
                     CALL add_hermite_product(w(2), e_dadb(:, a(1), b(1), 1), y, z, n + [2, 0, 0], d_potential)
                     CALL add_hermite_product(w(2), x, e_dadb(:, a(2), b(2), 2), z, n + [0, 2, 0], d_potential)
                     CALL add_hermite_product(w(2), x, y, e_dadb(:, a(3), b(3), 3), n + [0, 0, 2], d_potential)
                  END ASSOCIATE
               END DO
            END DO
            CALL hermite_integrals_summed_over_nuclei(p, rap, nuclei, kappa, l_sum, &
                                                      eps_energy/(largest*prefactor*(pi/p)**1.5_dp), &
                                                      h_potential, h_gaussian, negligible, &
                                                      d_potential, d_gaussian, dE_dC)
            IF (negligible) CYCLE

            ! dE/dA with ∂a/∂A = -∂a/∂r
            DO jco = ncoset(lb_min - 1) + 1, ncoset(lb_max)
               b(:) = indco(:, jco)
               DO ico = ncoset(la_min - 1) + 1, ncoset(la_max)
                  a(:) = indco(:, ico)
                  w(:) = prefactor*weight(na + ico, nb + jco, :)
                  DO axis = 1, 3
                     ! <a|V|b> and the overlap
                     DO i = 1, 3
                        factor(:, i) = e(:, a(i), b(i), i)
                     END DO
                     factor(:, axis) = e_da(:, a(axis), b(axis), axis)
                     m(:) = a + b
                     m(axis) = m(axis) + 1
                     gradient = w(1)*sum_of_hermite_integrals(factor(:, 1), factor(:, 2), factor(:, 3), m, &
                                                              h_potential) + &
                                w(3)*sum_of_hermite_integrals(factor(:, 1), factor(:, 2), factor(:, 3), m, &
                                                              h_gaussian)
                     ! <∂_k a|V|∂_k b>
                     DO k = 1, 3
                        DO i = 1, 3
                           factor(:, i) = e(:, a(i), b(i), i)
                        END DO
                        factor(:, axis) = e_da(:, a(axis), b(axis), axis)
                        factor(:, k) = e_dadb(:, a(k), b(k), k)
                        IF (k == axis) factor(:, k) = e_dada_db(:, a(k), b(k), k)
                        m(:) = a + b
                        m(axis) = m(axis) + 1
                        m(k) = m(k) + 2
                        gradient = gradient + w(2)*sum_of_hermite_integrals(factor(:, 1), factor(:, 2), &
                                                                            factor(:, 3), m, h_potential)
                     END DO
                     dE_dA(axis) = dE_dA(axis) - gradient
                  END DO
               END DO
            END DO
         END DO
      END DO

   END SUBROUTINE potential_gradient_of_nuclei

! **************************************************************************************************
!> \brief H_tuv = Σ_C ∂^t_x ∂^u_y ∂^v_z v_C(P) and the same for the Gaussians of the nuclei,
!>        g_C(P) = Z_C (π/(p + κ))^(3/2) exp(-ρR²), from the recursion
!>
!>          R^n_(t+1)uv = (P - C)_x R^(n+1)_tuv + t R^(n+1)_(t-1)uv,
!>          R^n_000 = -Z_C 2π/p [(-2p)^n F_n(pR²) - (ρ/p)^(1/2) (-2ρ)^n F_n(ρR²)],
!>
!>        or Z_C (π/(p + κ))^(3/2) (-2ρ)^n exp(-ρR²), R^0_tuv = ∂^t_x ∂^u_y ∂^v_z v_C(P).
!> \param p ζ_a + ζ_b
!> \param rap P - A
!> \param nuclei nuclei C
!> \param kappa κ
!> \param l_sum largest t + u + v
!> \param eps nuclei with Z_C exp(-ρR²) < eps are left out
!> \param h_potential H_tuv
!> \param h_gaussian H_tuv of the Gaussians of the nuclei
!> \param negligible all nuclei are left out
!> \param d_potential D_tuv, zero for t + u + v = l_sum
!> \param d_gaussian D_tuv of the Gaussians of the nuclei, zero for t + u + v = l_sum
!> \param dE_dC -Σ_tuv D_tuv R^0_(t+1)uv of every nucleus, added
! **************************************************************************************************
   SUBROUTINE hermite_integrals_summed_over_nuclei(p, rap, nuclei, kappa, l_sum, eps, h_potential, &
                                                   h_gaussian, negligible, d_potential, d_gaussian, &
                                                   dE_dC)
      REAL(KIND=dp), INTENT(IN)                          :: p, rap(3)
      TYPE(screened_nuclei_type), INTENT(IN)             :: nuclei
      REAL(KIND=dp), INTENT(IN)                          :: kappa
      INTEGER, INTENT(IN)                                :: l_sum
      REAL(KIND=dp), INTENT(IN)                          :: eps
      REAL(KIND=dp), INTENT(OUT)                         :: h_potential(:), h_gaussian(:)
      LOGICAL, INTENT(OUT)                               :: negligible
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: d_potential(:), d_gaussian(:)
      REAL(KIND=dp), INTENT(INOUT), OPTIONAL             :: dE_dC(:, :)

      INTEGER                                            :: axis, c, i, l, n, n_batch, next(3), &
                                                            nucleus(nuclei_per_batch), tuv
      REAL(KIND=dp)                                      :: f_bare(0:l_sum), f_smeared(0:l_sum), &
                                                            factor, gaussian, r2, rho, rpc(3)
      REAL(KIND=dp), DIMENSION(nuclei_per_batch, 0:l_sum&
         , ncoset(l_sum))                                :: r_gaussian, r_potential
      REAL(KIND=dp), DIMENSION(nuclei_per_batch, 3)      :: pc

      h_potential(:) = 0.0_dp
      h_gaussian(:) = 0.0_dp
      negligible = .TRUE.
      rho = p*kappa/(p + kappa)
      n_batch = 0
      DO c = 1, nuclei%n
         rpc(:) = rap - nuclei%rac(:, c)
         r2 = SUM(rpc**2)
         gaussian = nuclei%z(c)*EXP(-rho*r2)
         IF (gaussian >= eps) THEN
            negligible = .FALSE.
            n_batch = n_batch + 1
            nucleus(n_batch) = c
            pc(n_batch, :) = rpc
            CALL fgamma(l_sum, p*r2, f_bare)
            CALL fgamma(l_sum, rho*r2, f_smeared)
            DO n = 0, l_sum
               r_potential(n_batch, n, 1) = -nuclei%z(c)*2.0_dp*pi/p*((-2.0_dp*p)**n*f_bare(n) - &
                                                                      SQRT(rho/p)*(-2.0_dp*rho)**n*f_smeared(n))
               r_gaussian(n_batch, n, 1) = (pi/(p + kappa))**1.5_dp*(-2.0_dp*rho)**n*gaussian
            END DO
         END IF
         IF (n_batch == 0 .OR. (n_batch < nuclei_per_batch .AND. c < nuclei%n)) CYCLE

         DO tuv = 2, ncoset(l_sum)
            next(:) = indco(:, tuv)
            l = SUM(next)
            axis = MAXLOC(next, 1)
            next(axis) = next(axis) - 1
            factor = REAL(next(axis), KIND=dp)
            ASSOCIATE (lower => coset(next(1), next(2), next(3)))
               DO n = 0, l_sum - l
                  DO i = 1, n_batch
                     r_potential(i, n, tuv) = pc(i, axis)*r_potential(i, n + 1, lower)
                     r_gaussian(i, n, tuv) = pc(i, axis)*r_gaussian(i, n + 1, lower)
                  END DO
               END DO
            END ASSOCIATE
            IF (next(axis) == 0) CYCLE
            next(axis) = next(axis) - 1
            ASSOCIATE (lowest => coset(next(1), next(2), next(3)))
               DO n = 0, l_sum - l
                  DO i = 1, n_batch
                     r_potential(i, n, tuv) = r_potential(i, n, tuv) + factor*r_potential(i, n + 1, lowest)
                     r_gaussian(i, n, tuv) = r_gaussian(i, n, tuv) + factor*r_gaussian(i, n + 1, lowest)
                  END DO
               END DO
            END ASSOCIATE
         END DO
         DO tuv = 1, ncoset(l_sum)
            h_potential(tuv) = h_potential(tuv) + SUM(r_potential(1:n_batch, 0, tuv))
            h_gaussian(tuv) = h_gaussian(tuv) + SUM(r_gaussian(1:n_batch, 0, tuv))
         END DO
         IF (PRESENT(dE_dC)) THEN
            DO tuv = 1, ncoset(l_sum - 1)
               DO axis = 1, 3
                  next(:) = indco(:, tuv)
                  next(axis) = next(axis) + 1
                  ASSOCIATE (higher => coset(next(1), next(2), next(3)))
                     DO i = 1, n_batch
                        dE_dC(axis, nucleus(i)) = dE_dC(axis, nucleus(i)) - &
                                                  d_potential(tuv)*r_potential(i, 0, higher) - &
                                                  d_gaussian(tuv)*r_gaussian(i, 0, higher)
                     END DO
                  END ASSOCIATE
               END DO
            END DO
         END IF
         n_batch = 0
      END DO

   END SUBROUTINE hermite_integrals_summed_over_nuclei

! **************************************************************************************************
!> \brief Coefficients E_t^ij of (x - A_x)^i (x - B_x)^j exp(-p(x - P_x)²) = Σ_t E_t^ij Λ_t(x - P_x),
!>        E_t^(i+1)j = E_(t-1)^ij/(2p) + (P - A)_x E_t^ij + (t + 1) E_(t+1)^ij, for all directions.
!> \param p ζ_a + ζ_b
!> \param rap P - A
!> \param rbp P - B
!> \param e E_t^ij, indexed (t, i, j, direction), zero for t > i + j
! **************************************************************************************************
   PURE SUBROUTINE hermite_coefficients(p, rap, rbp, e)
      REAL(KIND=dp), INTENT(IN)                          :: p, rap(3), rbp(3)
      REAL(KIND=dp), INTENT(OUT)                         :: e(0:, 0:, 0:, :)

      INTEGER                                            :: axis, i, j

      e(:, :, :, :) = 0.0_dp
      DO axis = 1, 3
         e(0, 0, 0, axis) = 1.0_dp
         DO j = 0, UBOUND(e, 3)
            IF (j > 0) CALL multiply_with_coordinate(p, rbp(axis), e(:, 0, j - 1, axis), e(:, 0, j, axis))
            DO i = 1, UBOUND(e, 2)
               CALL multiply_with_coordinate(p, rap(axis), e(:, i - 1, j, axis), e(:, i, j, axis))
            END DO
         END DO
      END DO

   END SUBROUTINE hermite_coefficients

! **************************************************************************************************
!> \brief Hermite coefficients after the multiplication with x - A_x or x - B_x.
!> \param p ζ_a + ζ_b
!> \param distance (P - A)_x or (P - B)_x
!> \param lower E_t
!> \param higher E_(t-1)/(2p) + distance E_t + (t + 1) E_(t+1)
! **************************************************************************************************
   PURE SUBROUTINE multiply_with_coordinate(p, distance, lower, higher)
      REAL(KIND=dp), INTENT(IN)                          :: p, distance, lower(0:)
      REAL(KIND=dp), INTENT(OUT)                         :: higher(0:)

      INTEGER                                            :: t, t_max

      t_max = UBOUND(lower, 1)
      DO t = 0, t_max
         higher(t) = distance*lower(t)
         IF (t > 0) higher(t) = higher(t) + lower(t - 1)/(2.0_dp*p)
         IF (t < t_max) higher(t) = higher(t) + REAL(t + 1, KIND=dp)*lower(t + 1)
      END DO

   END SUBROUTINE multiply_with_coordinate

! **************************************************************************************************
!> \brief Hermite coefficients of ∂a/∂x b: i E^(i-1)j - 2ζ_a E^(i+1)j. The largest i is left out.
!> \param zeta ζ_a
!> \param e coefficients of a b, indexed (t, i, j, direction)
!> \param e_da coefficients of ∂a/∂x b
! **************************************************************************************************
   PURE SUBROUTINE differentiate_first_function(zeta, e, e_da)
      REAL(KIND=dp), INTENT(IN)                          :: zeta, e(0:, 0:, 0:, :)
      REAL(KIND=dp), INTENT(OUT)                         :: e_da(0:, 0:, 0:, :)

      INTEGER                                            :: i

      e_da(:, :, :, :) = 0.0_dp
      DO i = 0, UBOUND(e, 2) - 1
         e_da(:, i, :, :) = -2.0_dp*zeta*e(:, i + 1, :, :)
         IF (i > 0) e_da(:, i, :, :) = e_da(:, i, :, :) + REAL(i, KIND=dp)*e(:, i - 1, :, :)
      END DO

   END SUBROUTINE differentiate_first_function

! **************************************************************************************************
!> \brief Hermite coefficients of a ∂b/∂x: j E^i(j-1) - 2ζ_b E^i(j+1). The largest j is left out.
!> \param zetb ζ_b
!> \param e coefficients of a b, indexed (t, i, j, direction)
!> \param e_db coefficients of a ∂b/∂x
! **************************************************************************************************
   PURE SUBROUTINE differentiate_second_function(zetb, e, e_db)
      REAL(KIND=dp), INTENT(IN)                          :: zetb, e(0:, 0:, 0:, :)
      REAL(KIND=dp), INTENT(OUT)                         :: e_db(0:, 0:, 0:, :)

      INTEGER                                            :: j

      e_db(:, :, :, :) = 0.0_dp
      DO j = 0, UBOUND(e, 3) - 1
         e_db(:, :, j, :) = -2.0_dp*zetb*e(:, :, j + 1, :)
         IF (j > 0) e_db(:, :, j, :) = e_db(:, :, j, :) + REAL(j, KIND=dp)*e(:, :, j - 1, :)
      END DO

   END SUBROUTINE differentiate_second_function

! **************************************************************************************************
!> \brief Σ_tuv x_t y_u z_v H_tuv
!> \param x x_t
!> \param y y_u
!> \param z z_v
!> \param n largest t, u and v
!> \param h H_tuv, indexed by coset(t, u, v)
!> \return ...
! **************************************************************************************************
   PURE FUNCTION sum_of_hermite_integrals(x, y, z, n, h) RESULT(total)
      REAL(KIND=dp), INTENT(IN)                          :: x(0:), y(0:), z(0:)
      INTEGER, INTENT(IN)                                :: n(3)
      REAL(KIND=dp), INTENT(IN)                          :: h(:)
      REAL(KIND=dp)                                      :: total

      INTEGER                                            :: t, u, v
      REAL(KIND=dp)                                      :: sum_t

      total = 0.0_dp
      DO v = 0, n(3)
         DO u = 0, n(2)
            sum_t = 0.0_dp
            DO t = 0, n(1)
               sum_t = sum_t + x(t)*h(coset(t, u, v))
            END DO
            total = total + sum_t*y(u)*z(v)
         END DO
      END DO

   END FUNCTION sum_of_hermite_integrals

! **************************************************************************************************
!> \brief D_tuv = D_tuv + w x_t y_u z_v
!> \param w w
!> \param x x_t
!> \param y y_u
!> \param z z_v
!> \param n largest t, u and v
!> \param d D_tuv, indexed by coset(t, u, v)
! **************************************************************************************************
   PURE SUBROUTINE add_hermite_product(w, x, y, z, n, d)
      REAL(KIND=dp), INTENT(IN)                          :: w, x(0:), y(0:), z(0:)
      INTEGER, INTENT(IN)                                :: n(3)
      REAL(KIND=dp), INTENT(INOUT)                       :: d(:)

      INTEGER                                            :: t, u, v

      DO v = 0, n(3)
         DO u = 0, n(2)
            DO t = 0, n(1)
               d(coset(t, u, v)) = d(coset(t, u, v)) + w*x(t)*y(u)*z(v)
            END DO
         END DO
      END DO

   END SUBROUTINE add_hermite_product

END MODULE nuclear_potential_hermite
