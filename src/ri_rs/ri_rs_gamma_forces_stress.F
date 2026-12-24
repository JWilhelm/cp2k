!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Forces and stress of an energy E that depends on the geometry through the RI-RS quantities
!>        of a molecule or of the Γ-point: the atomic orbitals ϕ_μ(r_l) on the RI-RS grid, the fit
!>        coefficients Z_lP and the interaction Ṽ_PQ = Σ_RS M⁺_PR V_RS M⁺_SQ between the RI basis
!>        functions φ_P. The routines need the derivatives
!>
!>          Ξ_lμ = ∂E/∂ϕ_μ(r_l),   ζ_lP = ∂E/∂Z_lP,   Γ_PQ = ∂E/∂Ṽ_PQ
!>
!>        and return dE/dR_A for every atom A and the virial -dE/dε_ij. The grid points move with
!>        their atoms, r_l = R_{A_l} + s_l with fixed s_l; the contraction coefficients U_Pp of
!>        AUTO_RI are fixed.
!>
!>        Indices: μ, ν atomic orbitals; P, Q, R, S RI basis functions; l, l' grid points; σ spin;
!>        A, B atoms; T lattice vectors. Every rank holds complete rows l of the matrices with a
!>        grid index.
!> \par History
!>      12.2026 created
! **************************************************************************************************
MODULE ri_rs_gamma_forces_stress
   USE auto_ri_types,                   ONLY: auto_ri_contraction_of_atom,&
                                              auto_ri_type
   USE basis_set_types,                 ONLY: gto_basis_set_type
   USE cell_types,                      ONLY: cell_type,&
                                              pbc
   USE coulomb_integral_interface,      ONLY: coulomb_integral_cleanup,&
                                              coulomb_integral_context_type,&
                                              coulomb_integral_init
   USE cp_array_utils,                  ONLY: cp_2d_r_p_type
   USE cp_blacs_env,                    ONLY: cp_blacs_env_create,&
                                              cp_blacs_env_release,&
                                              cp_blacs_env_type
   USE cp_fm_cholesky,                  ONLY: cp_fm_cholesky_solve
   USE cp_fm_types,                     ONLY: cp_fm_get_submatrix,&
                                              cp_fm_release,&
                                              cp_fm_set_submatrix,&
                                              cp_fm_type
   USE input_constants,                 ONLY: do_potential_coulomb
   USE integral_library_types,          ONLY: coulomb_operator_type,&
                                              cutoff_screen_factor,&
                                              library_libint
   USE kinds,                           ONLY: dp
   USE message_passing,                 ONLY: mp_para_env_type
   USE r12_fundamentals,                ONLY: r12_fundamentals_init
   USE ri_rs_ao_on_grid,                ONLY: evaluate_ao_basis_on_grid,&
                                              lattice_images_in_range
   USE ri_rs_grid_optimization,         ONLY: create_ri_rs_fit_rhs,&
                                              factorize_ri_rs_fit_matrix,&
                                              jacobi_scale_of_ri_rs_fit,&
                                              scale_rows_by_diag,&
                                              solve_Z_lP_of_cluster
   USE ri_rs_kp_forces_stress,          ONLY: two_centre_derivative_of_atom_pair
   USE ri_rs_setup,                     ONLY: assign_global_fit_atoms,&
                                              build_phi_on_sphere,&
                                              ri_sizes_of_atoms
   USE ri_rs_three_centre_integrals,    ONLY: three_centre_context_create,&
                                              three_centre_context_release,&
                                              three_centre_integral_derivatives_of_atom_triple,&
                                              three_centre_workspace_create,&
                                              three_centre_workspace_release
   USE ri_rs_types,                     ONLY: ri_rs_ao_radius,&
                                              ri_rs_env,&
                                              three_centre_context_type,&
                                              three_centre_workspace_type
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'ri_rs_gamma_forces_stress'

   PUBLIC :: exchange_energy_derivatives_on_grid, forces_stress_from_ao_values_gamma, &
             forces_stress_from_fit_coefficients_gamma, forces_stress_from_two_centre_integrals

CONTAINS

! **************************************************************************************************
!> \brief Derivatives of the exchange energy with respect to ϕ_μ(r_l), Z_lP and Ṽ_PQ,
!>
!>          E = -(α s/2) Σ_σ Σ_ll' [D^σ_ll' D^σ_ll' + 2 D^σ_ll' D'^σ_ll'] W_ll'
!>
!>          D^σ_ll' = Σ_μν ϕ_μ(r_l) P^σ_μν ϕ_ν(r_l'),   W_ll' = Σ_PQ Z_lP Ṽ_PQ Z_l'Q
!>
!>        with the density matrix P^σ_μν; D'^σ_ll' contains the response density matrix P'^σ_μν
!>        instead. With F_ll' = ∂E/∂W_ll',
!>
!>          ∂E/∂ϕ_μ(r_l) = -2 α s Σ_σ Σ_l'ν W_ll' {[D^σ_ll' + D'^σ_ll'] P^σ_μν + D^σ_ll' P'^σ_μν} ϕ_ν(r_l')
!>          ∂E/∂Z_lP = 2 Σ_l' F_ll' Σ_Q Z_l'Q Ṽ_QP
!> \param para_env ranks that share the grid points
!> \param phi ϕ_μ(r_l) of the grid points of this rank, as (l, μ)
!> \param Z_lP Z_lP
!> \param ZV Σ_Q Z_lQ Ṽ_QP
!> \param P P^σ_μν, as (μ, ν, σ)
!> \param alpha_s α s with the fraction α of the exchange and s = 1/2 (one spin) or 1 (two spins)
!> \param response_only without the first term of E
!> \param dE_dphi ∂E/∂ϕ_μ(r_l) is added
!> \param dE_dZ ∂E/∂Z_lP is added
!> \param FZ Σ_l' F_ll' Z_l'P for ∂E/∂Ṽ_PQ = Σ_l Z_lP Σ_l' F_ll' Z_l'Q
!> \param P_response P'^σ_μν
! **************************************************************************************************
   SUBROUTINE exchange_energy_derivatives_on_grid(para_env, phi, Z_lP, ZV, P, alpha_s, &
                                                  response_only, dE_dphi, dE_dZ, FZ, P_response)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: phi, Z_lP, ZV
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: P
      REAL(KIND=dp), INTENT(IN)                          :: alpha_s
      LOGICAL, INTENT(IN)                                :: response_only
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: dE_dphi, dE_dZ
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT)                                     :: FZ
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN), OPTIONAL                            :: P_response

      CHARACTER(LEN=*), PARAMETER :: routineN = 'exchange_energy_derivatives_on_grid'

      INTEGER                                            :: handle, ispin, n, n_ao, n_l, n_RI, &
                                                            nspins, rank
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: n_rows
      REAL(KIND=dp)                                      :: energy_term
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: D, D_response, factor, phi_rank, W, &
                                                            Z_rank, ZV_rank
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: phi_P, phi_P_rank, phi_P_response, &
                                                            phi_P_response_rank

      CALL timeset(routineN, handle)

      n_l = SIZE(phi, 1)
      n_ao = SIZE(phi, 2)
      n_RI = SIZE(Z_lP, 2)
      nspins = SIZE(P, 3)
      energy_term = MERGE(0.0_dp, 1.0_dp, response_only)
      ALLOCATE (n_rows(0:para_env%num_pe - 1))
      CALL para_env%allgather(n_l, n_rows)

      ! Σ_μ ϕ_μ(r_l) P^σ_μν and Σ_μ ϕ_μ(r_l) P'^σ_μν
      ALLOCATE (phi_P(n_l, n_ao, nspins), phi_P_response(n_l, n_ao, nspins))
      phi_P_response(:, :, :) = 0.0_dp
      DO ispin = 1, nspins
         CALL dgemm("N", "N", n_l, n_ao, n_ao, 1.0_dp, phi, MAX(1, n_l), P(:, :, ispin), n_ao, &
                    0.0_dp, phi_P(:, :, ispin), MAX(1, n_l))
         IF (.NOT. PRESENT(P_response)) CYCLE
         CALL dgemm("N", "N", n_l, n_ao, n_ao, 1.0_dp, phi, MAX(1, n_l), P_response(:, :, ispin), &
                    n_ao, 0.0_dp, phi_P_response(:, :, ispin), MAX(1, n_l))
      END DO

      FZ(:, :) = 0.0_dp
      DO rank = 0, para_env%num_pe - 1
         ! the rows l' of the rank
         n = n_rows(rank)
         IF (n == 0) CYCLE
         ALLOCATE (phi_rank(n, n_ao), Z_rank(n, n_RI), ZV_rank(n, n_RI), &
                   phi_P_rank(n, n_ao, nspins), phi_P_response_rank(n, n_ao, nspins))
         IF (rank == para_env%mepos) THEN
            phi_rank(:, :) = phi
            Z_rank(:, :) = Z_lP
            ZV_rank(:, :) = ZV
            phi_P_rank(:, :, :) = phi_P
            phi_P_response_rank(:, :, :) = phi_P_response
         END IF
         CALL para_env%bcast(phi_rank, rank)
         CALL para_env%bcast(Z_rank, rank)
         CALL para_env%bcast(ZV_rank, rank)
         CALL para_env%bcast(phi_P_rank, rank)
         CALL para_env%bcast(phi_P_response_rank, rank)
         IF (n_l > 0) THEN
            ALLOCATE (W(n_l, n), D(n_l, n), D_response(n_l, n), factor(n_l, n))
            CALL dgemm("N", "T", n_l, n, n_RI, 1.0_dp, Z_lP, n_l, ZV_rank, n, 0.0_dp, W, n_l)
            factor(:, :) = 0.0_dp
            DO ispin = 1, nspins
               CALL dgemm("N", "T", n_l, n, n_ao, 1.0_dp, phi_P(:, :, ispin), n_l, phi_rank, n, &
                          0.0_dp, D, n_l)
               D_response(:, :) = 0.0_dp
               IF (PRESENT(P_response)) THEN
                  CALL dgemm("N", "T", n_l, n, n_ao, 1.0_dp, phi_P_response(:, :, ispin), n_l, &
                             phi_rank, n, 0.0_dp, D_response, n_l)
               END IF
               factor(:, :) = factor - 0.5_dp*alpha_s*D*(energy_term*D + 2.0_dp*D_response)
               D_response(:, :) = (energy_term*D + D_response)*W
               CALL dgemm("N", "N", n_l, n_ao, n, -2.0_dp*alpha_s, D_response, n_l, &
                          phi_P_rank(:, :, ispin), n, 1.0_dp, dE_dphi, n_l)
               IF (PRESENT(P_response)) THEN
                  D(:, :) = D*W
                  CALL dgemm("N", "N", n_l, n_ao, n, -2.0_dp*alpha_s, D, n_l, &
                             phi_P_response_rank(:, :, ispin), n, 1.0_dp, dE_dphi, n_l)
               END IF
            END DO
            CALL dgemm("N", "N", n_l, n_RI, n, 2.0_dp, factor, n_l, ZV_rank, n, 1.0_dp, dE_dZ, n_l)
            CALL dgemm("N", "N", n_l, n_RI, n, 1.0_dp, factor, n_l, Z_rank, n, 1.0_dp, FZ, n_l)
            DEALLOCATE (W, D, D_response, factor)
         END IF
         DEALLOCATE (phi_rank, Z_rank, ZV_rank, phi_P_rank, phi_P_response_rank)
      END DO

      CALL timestop(handle)

   END SUBROUTINE exchange_energy_derivatives_on_grid

! **************************************************************************************************
!> \brief Forces and stress from two-centre integrals of the RI basis functions,
!>
!>          dE/dR_A += c Σ_PQ G_PQ dI_PQ/dR_A,   I_PQ = Σ_T (P|v|Q T)
!>
!>        with AUTO_RI: G_PQ = Σ_pq U_Pp G_pq U_Qq
!> \param ri_rs cell, atoms, RI basis (reference functions of AUTO_RI) and ranks
!> \param auto_ri AUTO_RI contraction
!> \param v_operator interaction v
!> \param prefactor c
!> \param G G_PQ, complete on every rank
!> \param dE_dR dE/dR_A, the part of this rank is added
!> \param virial -dE/dε_ij, the part of this rank is added
! **************************************************************************************************
   SUBROUTINE forces_stress_from_two_centre_integrals(ri_rs, auto_ri, v_operator, prefactor, G, &
                                                      dE_dR, virial)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      TYPE(auto_ri_type), INTENT(IN)                     :: auto_ri
      TYPE(coulomb_operator_type), INTENT(IN)            :: v_operator
      REAL(KIND=dp), INTENT(IN)                          :: prefactor
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: G
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_two_centre_integrals'

      INTEGER                                            :: a, b, handle, i, i_pair, ix, iy, iz, &
                                                            l_max, n_atom
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: first_RI, sizes_RI
      INTEGER, DIMENSION(3)                              :: n_hi, n_lo
      REAL(KIND=dp)                                      :: dr_ab, ra(3), radius, rb(3), rb_image(3), &
                                                            term(3)
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: G_ab, U_a, U_b
      TYPE(coulomb_integral_context_type)                :: context
      TYPE(gto_basis_set_type), POINTER                  :: basis_a, basis_b

      CALL timeset(routineN, handle)

      n_atom = ri_rs%n_atom
      CALL ri_sizes_of_atoms(ri_rs, auto_ri, sizes_RI)
      ALLOCATE (first_RI(n_atom))
      first_RI(:) = [(SUM(sizes_RI(1:a - 1)) + 1, a=1, n_atom)]
      l_max = 0
      DO a = 1, n_atom
         basis_a => ri_rs%basis_set_RI(ri_rs%particle_set(a)%atomic_kind%kind_number)%gto_basis_set
         l_max = MAX(l_max, MAXVAL(basis_a%lmax))
      END DO
      CALL r12_fundamentals_init(2*l_max + 1, v_operator, ri_rs%para_env)
      ! range of the interaction, as in the screening of the integrals
      dr_ab = HUGE(1.0_dp)
      IF (v_operator%potential_type /= do_potential_coulomb) THEN
         dr_ab = v_operator%cutoff_radius*cutoff_screen_factor
      END IF

!$OMP PARALLEL DEFAULT(NONE) REDUCTION(+:dE_dR, virial) &
!$OMP    SHARED(n_atom, ri_rs, auto_ri, first_RI, sizes_RI, G, dr_ab, v_operator, prefactor, l_max) &
!$OMP    PRIVATE(a, b, i, i_pair, basis_a, basis_b, G_ab, U_a, U_b, ra, rb, radius, n_lo, n_hi, &
!$OMP            ix, iy, iz, rb_image, term, context)
      context = coulomb_integral_context_type()
      CALL coulomb_integral_init(context, max_am_2c=l_max, derivative_order=1, library=library_libint)
!$OMP DO SCHEDULE(DYNAMIC)
      DO i_pair = ri_rs%para_env%mepos + 1, n_atom**2, ri_rs%para_env%num_pe
         a = (i_pair - 1)/n_atom + 1
         b = MOD(i_pair - 1, n_atom) + 1
         IF (sizes_RI(a) == 0 .OR. sizes_RI(b) == 0) CYCLE
         basis_a => ri_rs%basis_set_RI(ri_rs%particle_set(a)%atomic_kind%kind_number)%gto_basis_set
         basis_b => ri_rs%basis_set_RI(ri_rs%particle_set(b)%atomic_kind%kind_number)%gto_basis_set
         G_ab = G(first_RI(a):first_RI(a) + sizes_RI(a) - 1, first_RI(b):first_RI(b) + sizes_RI(b) - 1)
         IF (auto_ri%enabled) THEN
            CALL auto_ri_contraction_of_atom(auto_ri, a, U_a)
            CALL auto_ri_contraction_of_atom(auto_ri, b, U_b)
            G_ab = MATMUL(U_a, MATMUL(G_ab, TRANSPOSE(U_b)))
         END IF
         ra(:) = pbc(ri_rs%particle_set(a)%r, ri_rs%cell)
         rb(:) = pbc(ri_rs%particle_set(b)%r, ri_rs%cell)
         n_lo(:) = 0
         n_hi(:) = 0
         radius = dr_ab
         IF (ANY(ri_rs%cell%perd /= 0)) THEN
            radius = basis_a%kind_radius + basis_b%kind_radius + dr_ab
            CALL lattice_images_in_range(ri_rs%cell, rb - ra, radius, n_lo, n_hi)
         END IF
         DO ix = n_lo(1), n_hi(1)
            DO iy = n_lo(2), n_hi(2)
               DO iz = n_lo(3), n_hi(3)
                  IF (a == b .AND. ix == 0 .AND. iy == 0 .AND. iz == 0) CYCLE
                  rb_image(:) = rb + MATMUL(ri_rs%cell%hmat, REAL([ix, iy, iz], dp))
                  IF (NORM2(rb_image - ra) > radius) CYCLE
                  CALL two_centre_derivative_of_atom_pair(basis_a, basis_b, ra, rb_image, dr_ab, &
                                                          v_operator, context, G_ab, term)
                  term(:) = prefactor*term
                  dE_dR(:, a) = dE_dR(:, a) + term
                  dE_dR(:, b) = dE_dR(:, b) - term
                  DO i = 1, 3
                     virial(:, i) = virial(:, i) - term(:)*(ra(i) - rb_image(i))
                  END DO
               END DO
            END DO
         END DO
      END DO
!$OMP END DO
      CALL coulomb_integral_cleanup(context)
!$OMP END PARALLEL

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_two_centre_integrals

! **************************************************************************************************
!> \brief Forces and stress from the fit coefficients. For the RI basis functions P of an atom,
!>
!>          Σ_l' [D_ll' + λ δ_ll' D_ll] Z_l'P = d_lP,   D_ll' = [Σ_μ ϕ_μ(r_l) ϕ_μ(r_l')]²,
!>          d_lP = Σ_μν ϕ_μ(r_l) ϕ_ν(r_l) (μν|m|P)
!>
!>        with the grid points l of the sphere of the atom or all grid points. B_lP solves
!>
!>          Σ_l' [D_ll' + λ δ_ll' D_ll] B_l'P = ζ_lP
!>
!>        and gives with Y_ll' = Σ_P (B_lP Z_l'P + Z_lP B_l'P)/2 the change of the energy
!>
!>          Σ_lP ζ_lP dZ_lP = Σ_lP B_lP dd_lP - Σ_ll' Y_ll' (1 + λ δ_ll') dD_ll'
!>
!>        The changes of ϕ_μ(r_l) in d_lP and D_ll' are added to Ξ_lμ, the changes of the integrals
!>        (μν|m|P) to the forces and the virial.
!> \param ri_rs grid, atoms, basis sets, RI metric m, λ and ranks
!> \param auto_ri AUTO_RI contraction
!> \param grid_rows grid points l of this rank
!> \param phi ϕ_μ(r_l) of the grid points of this rank
!> \param Z_lP Z_lP
!> \param dE_dZ ζ_lP
!> \param dE_dphi Ξ_lμ, the change with ϕ_μ(r_l) is added
!> \param dE_dR dE/dR_A, the part of this rank is added
!> \param virial -dE/dε_ij, the part of this rank is added
! **************************************************************************************************
   SUBROUTINE forces_stress_from_fit_coefficients_gamma(ri_rs, auto_ri, grid_rows, phi, Z_lP, &
                                                        dE_dZ, dE_dphi, dE_dR, virial)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      TYPE(auto_ri_type), INTENT(IN)                     :: auto_ri
      INTEGER, DIMENSION(:), INTENT(IN)                  :: grid_rows
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: phi, Z_lP, dE_dZ
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: dE_dphi
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_fit_coefficients_gamma'

      INTEGER                                            :: atom, handle, i_my, k, mu, n_atom, n_rows, &
                                                            rank_in_group, ranks_in_group
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: ao_atoms, ao_col_start, first_AO, &
                                                            first_RI, grid_idx, my_atoms, n_points, &
                                                            sizes_RI
      LOGICAL                                            :: all_points, periodic
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: B, B_ref, dE_dphi_all, dE_dphi_atom, &
                                                            phi_atom, U_Pp, Z_atom
      TYPE(cp_2d_r_p_type), ALLOCATABLE, DIMENSION(:)    :: B_of_atom, Z_of_atom
      TYPE(three_centre_context_type)                    :: context

      CALL timeset(routineN, handle)

      n_atom = ri_rs%n_atom
      all_points = ri_rs%fit_on_all_grid_points
      periodic = ANY(ri_rs%cell%perd /= 0)
      CALL ri_sizes_of_atoms(ri_rs, auto_ri, sizes_RI)
      ALLOCATE (first_RI(n_atom), first_AO(n_atom), n_points(n_atom))
      first_RI(:) = [(SUM(sizes_RI(1:atom - 1)) + 1, atom=1, n_atom)]
      first_AO(:) = [(SUM(ri_rs%sizes_AO(1:atom - 1)) + 1, atom=1, n_atom)]
      n_points(:) = ri_rs%n_grid_points
      CALL assign_global_fit_atoms(ri_rs%para_env, sizes_RI, n_points, my_atoms, rank_in_group, &
                                   ranks_in_group)

      ! 1. B_lP on all grid points and the change of D_ll', if the fit used all grid points
      IF (all_points) THEN
         CALL fit_adjoint_on_all_grid_points(ri_rs, grid_rows, phi, Z_lP, dE_dZ, sizes_RI, &
                                             first_RI, my_atoms, dE_dphi, B_of_atom)
      ELSE
         CALL columns_of_atoms(ri_rs, grid_rows, dE_dZ, sizes_RI, first_RI, my_atoms, B_of_atom)
         CALL columns_of_atoms(ri_rs, grid_rows, Z_lP, sizes_RI, first_RI, my_atoms, Z_of_atom)
      END IF

      CALL three_centre_context_create(context, ri_rs%ri_metric, ri_rs%basis_set_AO, &
                                       ri_rs%basis_set_AO, ri_rs%basis_set_RI, &
                                       ri_rs%atomic_kind_set, ri_rs%cell, n_atom, ri_rs%para_env, &
                                       ri_rs%particle_set, derivative_order=1)
      ALLOCATE (dE_dphi_all(ri_rs%n_grid_points, SUM(ri_rs%sizes_AO)))
      dE_dphi_all(:, :) = 0.0_dp
      DO i_my = 1, SIZE(my_atoms)
         atom = my_atoms(i_my)
         IF (sizes_RI(atom) == 0) CYCLE
         ! the grid points and the atomic orbitals of the fit of this atom
         CALL build_phi_on_sphere(ri_rs, ri_rs%eps_filter, ri_rs%grid_points, atom, &
                                  ri_rs%ri_metric%cutoff_radius + ri_rs%radius_ri_per_atom(atom), &
                                  grid_idx, n_rows, phi_atom, ao_atoms, ao_col_start, &
                                  periodic_images=periodic, all_points=all_points)
         B = B_of_atom(i_my)%array(grid_idx(1:n_rows), :)
         DEALLOCATE (B_of_atom(i_my)%array)
         ALLOCATE (dE_dphi_atom(n_rows, SIZE(phi_atom, 2)))
         dE_dphi_atom(:, :) = 0.0_dp

         IF (.NOT. all_points) THEN
            ! 2. B_lP on the sphere of the atom and the change of D_ll'
            CALL solve_Z_lP_of_cluster(phi_atom, B, ri_rs%tikhonov)
            Z_atom = Z_of_atom(i_my)%array(grid_idx(1:n_rows), :)
            DEALLOCATE (Z_of_atom(i_my)%array)
            IF (rank_in_group == 0) THEN
               CALL add_change_of_fit_matrix(phi_atom, B, Z_atom, phi_atom, B, Z_atom, &
                                             ri_rs%tikhonov, .TRUE., dE_dphi_atom)
            END IF
         END IF

         ! 3. B_lP of the reference functions of AUTO_RI, B_lP = Σ_p B_lp U_Pp
         IF (auto_ri%enabled) THEN
            CALL auto_ri_contraction_of_atom(auto_ri, atom, U_Pp)
            B_ref = MATMUL(B, TRANSPOSE(U_Pp))
         ELSE
            B_ref = B
         END IF

         ! 4. Change of d_lP
         CALL forces_stress_from_three_centre_integrals(ri_rs, context, atom, phi_atom, ao_atoms, &
                                                        ao_col_start, B_ref, rank_in_group, &
                                                        ranks_in_group, dE_dphi_atom, dE_dR, virial)
         DO k = 1, SIZE(ao_atoms)
            DO mu = 0, ao_col_start(k + 1) - ao_col_start(k) - 1
               dE_dphi_all(grid_idx(1:n_rows), first_AO(ao_atoms(k)) + mu) = &
                  dE_dphi_all(grid_idx(1:n_rows), first_AO(ao_atoms(k)) + mu) + &
                  dE_dphi_atom(:, ao_col_start(k) + mu)
            END DO
         END DO
         DEALLOCATE (dE_dphi_atom)
      END DO
      CALL three_centre_context_release(context)

      CALL ri_rs%para_env%sum(dE_dphi_all)
      dE_dphi(:, :) = dE_dphi + dE_dphi_all(grid_rows, :)

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_fit_coefficients_gamma

! **************************************************************************************************
!> \brief Columns P of the atoms of this rank of a matrix with rows l distributed over the ranks
!> \param ri_rs grid and ranks
!> \param grid_rows grid points l of this rank
!> \param matrix the rows of this rank
!> \param sizes_RI number of columns P of every atom
!> \param first_RI first column of every atom
!> \param my_atoms atoms of this rank
!> \param columns all rows of the columns of my_atoms
! **************************************************************************************************
   SUBROUTINE columns_of_atoms(ri_rs, grid_rows, matrix, sizes_RI, first_RI, my_atoms, columns)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      INTEGER, DIMENSION(:), INTENT(IN)                  :: grid_rows
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: matrix
      INTEGER, DIMENSION(:), INTENT(IN)                  :: sizes_RI, first_RI, my_atoms
      TYPE(cp_2d_r_p_type), ALLOCATABLE, DIMENSION(:), &
         INTENT(OUT)                                     :: columns

      INTEGER                                            :: atom, i_my
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: buffer

      ALLOCATE (columns(SIZE(my_atoms)))
      DO atom = 1, ri_rs%n_atom
         ALLOCATE (buffer(ri_rs%n_grid_points, sizes_RI(atom)))
         buffer(:, :) = 0.0_dp
         buffer(grid_rows, :) = matrix(:, first_RI(atom):first_RI(atom) + sizes_RI(atom) - 1)
         CALL ri_rs%para_env%sum(buffer)
         DO i_my = 1, SIZE(my_atoms)
            IF (my_atoms(i_my) == atom) ALLOCATE (columns(i_my)%array, SOURCE=buffer)
         END DO
         DEALLOCATE (buffer)
      END DO

   END SUBROUTINE columns_of_atoms

! **************************************************************************************************
!> \brief B_lP of forces_stress_from_fit_coefficients_gamma on all grid points, with one ScaLAPACK
!>        factorization, and the change of D_ll'
!> \param ri_rs grid, atoms, λ and ranks
!> \param grid_rows grid points l of this rank
!> \param phi ϕ_μ(r_l) of the grid points of this rank
!> \param Z_lP Z_lP
!> \param dE_dZ ζ_lP
!> \param sizes_RI number of RI basis functions of every atom
!> \param first_RI first RI basis function of every atom
!> \param my_atoms atoms of this rank
!> \param dE_dphi Ξ_lμ, the change of D_ll' with ϕ_μ(r_l) is added
!> \param B_of_atom B_lP of the atoms of this rank on all grid points
! **************************************************************************************************
   SUBROUTINE fit_adjoint_on_all_grid_points(ri_rs, grid_rows, phi, Z_lP, dE_dZ, sizes_RI, &
                                             first_RI, my_atoms, dE_dphi, B_of_atom)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      INTEGER, DIMENSION(:), INTENT(IN)                  :: grid_rows
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: phi, Z_lP, dE_dZ
      INTEGER, DIMENSION(:), INTENT(IN)                  :: sizes_RI, first_RI, my_atoms
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: dE_dphi
      TYPE(cp_2d_r_p_type), ALLOCATABLE, DIMENSION(:), &
         INTENT(OUT)                                     :: B_of_atom

      CHARACTER(LEN=*), PARAMETER :: routineN = 'fit_adjoint_on_all_grid_points'

      INTEGER                                            :: atom, handle, i_my, info, n, n_ao, n_l, &
                                                            n_RI, n_rows, rank
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: ao_atoms, ao_col_start, grid_idx, &
                                                            n_rows_of_rank
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: scaling
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: B, B_atom, B_rank, buffer, phi_all, &
                                                            phi_rank, Z_rank
      TYPE(cp_blacs_env_type), POINTER                   :: blacs_env
      TYPE(cp_fm_type)                                   :: fm_B, fm_D
      TYPE(mp_para_env_type), POINTER                    :: para_env

      CALL timeset(routineN, handle)

      para_env => ri_rs%para_env
      n_l = SIZE(grid_rows)
      n_ao = SIZE(phi, 2)
      n_RI = SIZE(Z_lP, 2)

      ! 1. D'_ll' = d_l D_ll' d_l' + λ δ_ll' as in the fit of Z_lP
      CALL build_phi_on_sphere(ri_rs, ri_rs%eps_filter, ri_rs%grid_points, 1, 0.0_dp, grid_idx, &
                               n_rows, phi_all, ao_atoms, ao_col_start, &
                               periodic_images=ANY(ri_rs%cell%perd /= 0), all_points=.TRUE.)
      ALLOCATE (scaling(n_rows))
      CALL jacobi_scale_of_ri_rs_fit(phi_all, scaling)
      NULLIFY (blacs_env)
      CALL cp_blacs_env_create(blacs_env=blacs_env, para_env=para_env)
      CALL factorize_ri_rs_fit_matrix(phi_all, scaling, ri_rs%tikhonov, para_env, blacs_env, fm_D)
      DEALLOCATE (phi_all)

      ! 2. Σ_l' D'_ll' B'_l'P = d_l ζ_lP
      CALL create_ri_rs_fit_rhs(fm_D, n_RI, fm_B)
      DO atom = 1, ri_rs%n_atom
         IF (sizes_RI(atom) == 0) CYCLE
         ALLOCATE (buffer(ri_rs%n_grid_points, sizes_RI(atom)))
         buffer(:, :) = 0.0_dp
         buffer(grid_rows, :) = dE_dZ(:, first_RI(atom):first_RI(atom) + sizes_RI(atom) - 1)
         CALL para_env%sum(buffer)
         B_atom = buffer(grid_idx(1:n_rows), :)
         CALL scale_rows_by_diag(B_atom, scaling)
         CALL cp_fm_set_submatrix(fm_B, B_atom, start_row=1, start_col=first_RI(atom), &
                                  n_rows=n_rows, n_cols=sizes_RI(atom))
         DEALLOCATE (buffer, B_atom)
      END DO
      CALL cp_fm_cholesky_solve(fm_D, fm_B, n=n_rows, info_out=info)
      CPASSERT(info == 0)
      CALL cp_fm_release(fm_D)

      ! 3. B_lP = d_l B'_lP, all rows for the atoms of this rank and all P for the rows of this rank
      ALLOCATE (B_of_atom(SIZE(my_atoms)), B(n_l, n_RI))
      DO atom = 1, ri_rs%n_atom
         IF (sizes_RI(atom) == 0) CYCLE
         ALLOCATE (buffer(ri_rs%n_grid_points, sizes_RI(atom)), B_atom(n_rows, sizes_RI(atom)))
         CALL cp_fm_get_submatrix(fm_B, B_atom, start_row=1, start_col=first_RI(atom), &
                                  n_rows=n_rows, n_cols=sizes_RI(atom))
         CALL scale_rows_by_diag(B_atom, scaling)
         buffer(:, :) = 0.0_dp
         buffer(grid_idx(1:n_rows), :) = B_atom
         B(:, first_RI(atom):first_RI(atom) + sizes_RI(atom) - 1) = buffer(grid_rows, :)
         DO i_my = 1, SIZE(my_atoms)
            IF (my_atoms(i_my) == atom) ALLOCATE (B_of_atom(i_my)%array, SOURCE=buffer)
         END DO
         DEALLOCATE (buffer, B_atom)
      END DO
      CALL cp_fm_release(fm_B)
      CALL cp_blacs_env_release(blacs_env)

      ! 4. Change of D_ll' for the rows l of this rank and the rows l' of every rank
      ALLOCATE (n_rows_of_rank(0:para_env%num_pe - 1))
      CALL para_env%allgather(n_l, n_rows_of_rank)
      DO rank = 0, para_env%num_pe - 1
         n = n_rows_of_rank(rank)
         IF (n == 0) CYCLE
         ALLOCATE (phi_rank(n, n_ao), B_rank(n, n_RI), Z_rank(n, n_RI))
         IF (rank == para_env%mepos) THEN
            phi_rank(:, :) = phi
            B_rank(:, :) = B
            Z_rank(:, :) = Z_lP
         END IF
         CALL para_env%bcast(phi_rank, rank)
         CALL para_env%bcast(B_rank, rank)
         CALL para_env%bcast(Z_rank, rank)
         IF (n_l > 0) THEN
            CALL add_change_of_fit_matrix(phi, B, Z_lP, phi_rank, B_rank, Z_rank, ri_rs%tikhonov, &
                                          rank == para_env%mepos, dE_dphi)
         END IF
         DEALLOCATE (phi_rank, B_rank, Z_rank)
      END DO

      CALL timestop(handle)

   END SUBROUTINE fit_adjoint_on_all_grid_points

! **************************************************************************************************
!> \brief Change of the fit matrix D_ll' with ϕ_μ(r_l),
!>
!>          Ξ_lμ -= 4 Σ_l' Y_ll' (1 + λ δ_ll') [Σ_ν ϕ_ν(r_l) ϕ_ν(r_l')] ϕ_μ(r_l'),
!>          Y_ll' = Σ_P (B_lP Z_l'P + Z_lP B_l'P)/2
!> \param phi ϕ_μ(r_l)
!> \param B B_lP
!> \param Z_lP Z_lP
!> \param phi_2 ϕ_μ(r_l')
!> \param B_2 B_l'P
!> \param Z_2 Z_l'P
!> \param tikhonov λ
!> \param diagonal the grid points l and l' are identical
!> \param dE_dphi Ξ_lμ
! **************************************************************************************************
   SUBROUTINE add_change_of_fit_matrix(phi, B, Z_lP, phi_2, B_2, Z_2, tikhonov, diagonal, dE_dphi)
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: phi, B, Z_lP, phi_2, B_2, Z_2
      REAL(KIND=dp), INTENT(IN)                          :: tikhonov
      LOGICAL, INTENT(IN)                                :: diagonal
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: dE_dphi

      INTEGER                                            :: l, n, n_2, n_ao, n_RI
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: phi_phi, Y

      n = SIZE(phi, 1)
      n_2 = SIZE(phi_2, 1)
      n_ao = SIZE(phi, 2)
      n_RI = SIZE(B, 2)
      ALLOCATE (Y(n, n_2), phi_phi(n, n_2))
      CALL dgemm("N", "T", n, n_2, n_RI, 0.5_dp, B, n, Z_2, n_2, 0.0_dp, Y, n)
      CALL dgemm("N", "T", n, n_2, n_RI, 0.5_dp, Z_lP, n, B_2, n_2, 1.0_dp, Y, n)
      IF (diagonal) THEN
         DO l = 1, n
            Y(l, l) = Y(l, l)*(1.0_dp + tikhonov)
         END DO
      END IF
      CALL dgemm("N", "T", n, n_2, n_ao, 1.0_dp, phi, n, phi_2, n_2, 0.0_dp, phi_phi, n)
      Y(:, :) = Y*phi_phi
      CALL dgemm("N", "N", n, n_ao, n_2, -4.0_dp, Y, n, phi_2, n_2, 1.0_dp, dE_dphi, n)

   END SUBROUTINE add_change_of_fit_matrix

! **************************************************************************************************
!> \brief Change of d_lP of one atom,
!>
!>          Σ_lP B_lP dd_lP = Σ_μν Σ_P [Σ_l B_lP ϕ_μ(r_l) ϕ_ν(r_l)] d(μν|m|P)
!>                            + 2 Σ_lμ dϕ_μ(r_l) Σ_ν ϕ_ν(r_l) Σ_P (μν|m|P) B_lP
!>
!>        with (μν|m|P) = Σ_TT' (μ T, ν T'|m|P)
!> \param ri_rs atoms, cell and basis sets
!> \param context set-up of the three-centre integrals
!> \param atom_P the atom of the P
!> \param phi ϕ_μ(r_l) of the grid points and of the atomic orbitals of the fit of atom_P
!> \param ao_atoms atoms of the atomic orbitals
!> \param ao_col_start first column of every atom of ao_atoms in phi
!> \param B B_lP of the RI basis functions (reference functions of AUTO_RI)
!> \param rank_in_group this rank computes the pairs of the atoms with MOD(A - 1, ranks_in_group) =
!>        rank_in_group
!> \param ranks_in_group number of ranks that share atom_P
!> \param dE_dphi Ξ_lμ of the grid points and atomic orbitals of the fit, the second term is added
!> \param dE_dR dE/dR_A
!> \param virial -dE/dε_ij
! **************************************************************************************************
   SUBROUTINE forces_stress_from_three_centre_integrals(ri_rs, context, atom_P, phi, ao_atoms, &
                                                        ao_col_start, B, rank_in_group, &
                                                        ranks_in_group, dE_dphi, dE_dR, virial)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      TYPE(three_centre_context_type), INTENT(IN)        :: context
      INTEGER, INTENT(IN)                                :: atom_P
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: phi
      INTEGER, DIMENSION(:), INTENT(IN)                  :: ao_atoms, ao_col_start
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: B
      INTEGER, INTENT(IN)                                :: rank_in_group, ranks_in_group
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: dE_dphi
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_three_centre_integrals'

      INTEGER                                            :: atom_j, atom_k, first_j, first_k, handle, &
                                                            i, i_pair, j, k, kk, n_j, n_k, n_l, &
                                                            n_pairs, n_RI, nu
      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: pairs
      REAL(KIND=dp)                                      :: pair_factor
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: BI, dE_dphi_thread, phi_phi
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: density, integrals
      TYPE(three_centre_workspace_type)                  :: derivative_ws, value_ws

      CALL timeset(routineN, handle)

      n_l = SIZE(phi, 1)
      n_RI = SIZE(B, 2)
      ! (μν|P) = (νμ|P): the pairs of atoms j <= k, twice for j < k
      ALLOCATE (pairs(2, SIZE(ao_atoms)*(SIZE(ao_atoms) + 1)/2))
      n_pairs = 0
      DO j = 1, SIZE(ao_atoms)
         IF (MOD(ao_atoms(j) - 1, ranks_in_group) /= rank_in_group) CYCLE
         DO k = j, SIZE(ao_atoms)
            n_pairs = n_pairs + 1
            pairs(:, n_pairs) = [j, k]
         END DO
      END DO

!$OMP PARALLEL DEFAULT(NONE) REDUCTION(+:dE_dR, virial) &
!$OMP    SHARED(ri_rs, context, atom_P, phi, ao_atoms, ao_col_start, B, n_l, n_RI, n_pairs, pairs, &
!$OMP           dE_dphi) &
!$OMP    PRIVATE(i, i_pair, j, k, kk, nu, atom_j, atom_k, first_j, first_k, n_j, n_k, pair_factor, BI, &
!$OMP            dE_dphi_thread, phi_phi, density, integrals, derivative_ws, value_ws)
      CALL three_centre_workspace_create(value_ws, context)
      CALL three_centre_workspace_create(derivative_ws, context, derivative_order=1)
      ALLOCATE (dE_dphi_thread(n_l, SIZE(phi, 2)))
      dE_dphi_thread(:, :) = 0.0_dp
!$OMP DO SCHEDULE(DYNAMIC)
      DO i_pair = 1, n_pairs
         j = pairs(1, i_pair)
         k = pairs(2, i_pair)
         atom_j = ao_atoms(j)
         atom_k = ao_atoms(k)
         first_j = ao_col_start(j) - 1
         first_k = ao_col_start(k) - 1
         n_j = ao_col_start(j + 1) - ao_col_start(j)
         n_k = ao_col_start(k + 1) - ao_col_start(k)
         pair_factor = MERGE(1.0_dp, 2.0_dp, j == k)

         ! Σ_l B_lP ϕ_μ(r_l) ϕ_ν(r_l)
         ALLOCATE (phi_phi(n_l, n_j*n_k), density(n_j, n_k, n_RI), integrals(n_j, n_k, n_RI))
         DO nu = 1, n_k
            DO i = 1, n_j
               phi_phi(:, (nu - 1)*n_j + i) = phi(:, first_j + i)*phi(:, first_k + nu)
            END DO
         END DO
         CALL dgemm("T", "N", n_j*n_k, n_RI, n_l, pair_factor, phi_phi, n_l, B, n_l, 0.0_dp, &
                    density, n_j*n_k)

         CALL contract_three_centre_derivatives(ri_rs, context, atom_j, atom_k, atom_P, density, &
                                                value_ws, derivative_ws, integrals, dE_dR, virial)

         ! Σ_P (μν|m|P) B_lP
         ALLOCATE (BI(n_l, n_j*n_k))
         CALL dgemm("N", "T", n_l, n_j*n_k, n_RI, pair_factor, B, n_l, integrals, n_j*n_k, 0.0_dp, &
                    BI, n_l)
         DO nu = 1, n_k
            DO i = 1, n_j
               kk = (nu - 1)*n_j + i
               dE_dphi_thread(:, first_j + i) = dE_dphi_thread(:, first_j + i) + &
                                                BI(:, kk)*phi(:, first_k + nu)
               dE_dphi_thread(:, first_k + nu) = dE_dphi_thread(:, first_k + nu) + &
                                                 BI(:, kk)*phi(:, first_j + i)
            END DO
         END DO
         DEALLOCATE (phi_phi, density, integrals, BI)
      END DO
!$OMP END DO
!$OMP CRITICAL (add_dE_dphi_of_thread)
      dE_dphi(:, :) = dE_dphi + dE_dphi_thread
!$OMP END CRITICAL (add_dE_dphi_of_thread)
      CALL three_centre_workspace_release(value_ws)
      CALL three_centre_workspace_release(derivative_ws)
!$OMP END PARALLEL

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_three_centre_integrals

! **************************************************************************************************
!> \brief Forces and stress Σ_μν Σ_P N_μνP d(μν|m|P) of the atomic orbitals μ of atom_j and ν of
!>        atom_k and the RI basis functions P of atom_P, and the integrals, summed over the images
!>        of atom_j and atom_k
!> \param ri_rs atoms and cell
!> \param context set-up of the three-centre integrals
!> \param atom_j atom of μ
!> \param atom_k atom of ν
!> \param atom_P atom of P
!> \param density N_μνP
!> \param value_ws scratch arrays of the integrals
!> \param derivative_ws scratch arrays of the derivatives
!> \param integrals (μν|m|P)
!> \param dE_dR dE/dR_A
!> \param virial -dE/dε_ij
! **************************************************************************************************
   SUBROUTINE contract_three_centre_derivatives(ri_rs, context, atom_j, atom_k, atom_P, density, &
                                                value_ws, derivative_ws, integrals, dE_dR, virial)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      TYPE(three_centre_context_type), INTENT(IN)        :: context
      INTEGER, INTENT(IN)                                :: atom_j, atom_k, atom_P
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN), TARGET                              :: density
      TYPE(three_centre_workspace_type), INTENT(INOUT)   :: value_ws, derivative_ws
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(OUT)     :: integrals
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      INTEGER                                            :: i, ix, iy, iz, jx, jy, jz, n_derivatives
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: element
      INTEGER, DIMENSION(3)                              :: j_hi, j_lo, k_hi, k_lo
      LOGICAL                                            :: screened
      REAL(KIND=dp)                                      :: largest, r_j(3), r_k(3), r_P(3), &
                                                            radius_j, radius_k, term(6)
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: derivatives, squares
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: integrals_of_images
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: density_1d

      integrals(:, :, :) = 0.0_dp
      density_1d(1:SIZE(density)) => density
      ALLOCATE (integrals_of_images, MOLD=integrals)
      ALLOCATE (element(SIZE(density)), derivatives(6, SIZE(density)))
      j_lo(:) = 0
      j_hi(:) = 0
      k_lo(:) = 0
      k_hi(:) = 0
      r_P(:) = pbc(ri_rs%particle_set(atom_P)%r, ri_rs%cell)
      IF (ANY(ri_rs%cell%perd /= 0)) THEN
         radius_j = context%basis_j(context%kind_of(atom_j))%gto_basis_set%kind_radius + &
                    context%basis_i(context%kind_of(atom_P))%gto_basis_set%kind_radius + context%dr_ij
         radius_k = context%basis_k(context%kind_of(atom_k))%gto_basis_set%kind_radius + &
                    context%basis_i(context%kind_of(atom_P))%gto_basis_set%kind_radius + context%dr_ik
         CALL lattice_images_in_range(ri_rs%cell, pbc(ri_rs%particle_set(atom_j)%r, ri_rs%cell) - r_P, &
                                      radius_j, j_lo, j_hi)
         CALL lattice_images_in_range(ri_rs%cell, pbc(ri_rs%particle_set(atom_k)%r, ri_rs%cell) - r_P, &
                                      radius_k, k_lo, k_hi)
      END IF
      DO jx = j_lo(1), j_hi(1)
      DO jy = j_lo(2), j_hi(2)
      DO jz = j_lo(3), j_hi(3)
         r_j(:) = pbc(ri_rs%particle_set(atom_j)%r, ri_rs%cell) + &
                  MATMUL(ri_rs%cell%hmat, REAL([jx, jy, jz], dp)) - r_P
         DO ix = k_lo(1), k_hi(1)
         DO iy = k_lo(2), k_hi(2)
         DO iz = k_lo(3), k_hi(3)
            CALL three_centre_integral_derivatives_of_atom_triple( &
               derivatives, element, n_derivatives, context, derivative_ws, atom_j, atom_k, atom_P, &
               [jx, jy, jz], [ix, iy, iz], [0, 0, 0], int_3c=integrals_of_images, &
               value_ws=value_ws, screened=screened, block_max=largest, squares=squares)
            IF (screened .OR. n_derivatives == 0) CYCLE
            integrals(:, :, :) = integrals + integrals_of_images
            ! derivatives with respect to the positions of μ and ν; P moves against both
            term(:) = 0.0_dp
            DO i = 1, n_derivatives
               term(:) = term + density_1d(element(i))*derivatives(:, i)
            END DO
            dE_dR(:, atom_j) = dE_dR(:, atom_j) + term(1:3)
            dE_dR(:, atom_k) = dE_dR(:, atom_k) + term(4:6)
            dE_dR(:, atom_P) = dE_dR(:, atom_P) - term(1:3) - term(4:6)
            r_k(:) = pbc(ri_rs%particle_set(atom_k)%r, ri_rs%cell) + &
                     MATMUL(ri_rs%cell%hmat, REAL([ix, iy, iz], dp)) - r_P
            DO i = 1, 3
               virial(:, i) = virial(:, i) - term(1:3)*r_j(i) - term(4:6)*r_k(i)
            END DO
         END DO
         END DO
         END DO
      END DO
      END DO
      END DO

   END SUBROUTINE contract_three_centre_derivatives

! **************************************************************************************************
!> \brief Forces and stress from the atomic orbitals on the grid,
!>
!>          dE/dR_A += Σ_lμ Σ_T Ξ_lμ ∇ϕ_μ(r_l - R_μ - T) (δ_{A,A_l} - δ_{A,A_μ})
!>
!>        with the atom A_l of the grid point l and the atom A_μ of the atomic orbital μ
!> \param ri_rs grid, atoms, cell and basis sets
!> \param grid_rows grid points l of this rank
!> \param dE_dphi Ξ_lμ
!> \param dE_dR dE/dR_A, the part of this rank is added
!> \param virial -dE/dε_ij, the part of this rank is added
! **************************************************************************************************
   SUBROUTINE forces_stress_from_ao_values_gamma(ri_rs, grid_rows, dE_dphi, dE_dR, virial)
      TYPE(ri_rs_env), INTENT(IN)                        :: ri_rs
      INTEGER, DIMENSION(:), INTENT(IN)                  :: grid_rows
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: dE_dphi
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_ao_values_gamma'

      INTEGER                                            :: atom, atom_l, first, handle, i, ix, iy, iz, &
                                                            k, l, mu, n_ao, n_l, n_near
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: near
      INTEGER, DIMENSION(3)                              :: hi, lo, n_hi, n_lo
      REAL(KIND=dp)                                      :: r_atom(3), radius, separation(3), term(3)
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: phi, points
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: dphi

      CALL timeset(routineN, handle)

      n_l = SIZE(grid_rows)
      ALLOCATE (near(n_l))
      first = 0
      DO atom = 1, ri_rs%n_atom
         n_ao = ri_rs%sizes_AO(atom)
         IF (n_ao == 0) CYCLE
         radius = ri_rs_ao_radius(ri_rs, atom)
         ! lattice vectors T of this atom that reach a grid point
         n_lo(:) = 0
         n_hi(:) = 0
         DO k = 1, n_l
            CALL lattice_images_in_range(ri_rs%cell, ri_rs%particle_set(atom)%r - &
                                         ri_rs%grid_points(:, grid_rows(k)), radius, lo, hi)
            n_lo(:) = MIN(n_lo, lo)
            n_hi(:) = MAX(n_hi, hi)
         END DO
         DO ix = n_lo(1), n_hi(1)
         DO iy = n_lo(2), n_hi(2)
         DO iz = n_lo(3), n_hi(3)
            r_atom(:) = ri_rs%particle_set(atom)%r + MATMUL(ri_rs%cell%hmat, REAL([ix, iy, iz], dp))
            n_near = 0
            DO k = 1, n_l
               IF (NORM2(ri_rs%grid_points(:, grid_rows(k)) - r_atom) > radius) CYCLE
               n_near = n_near + 1
               near(n_near) = k
            END DO
            IF (n_near == 0) CYCLE
            ALLOCATE (phi(n_near, n_ao), dphi(3, n_near, n_ao))
            phi(:, :) = 0.0_dp
            dphi(:, :, :) = 0.0_dp
            points = ri_rs%grid_points(:, grid_rows(near(1:n_near)))
            CALL evaluate_ao_basis_on_grid(phi, points, ri_rs%basis_set_AO( &
                                           ri_rs%particle_set(atom)%atomic_kind%kind_number)%gto_basis_set, &
                                           r_atom, ri_rs%cell, dphi=dphi, minimum_image=.FALSE.)
            DO l = 1, n_near
               term(:) = 0.0_dp
               DO mu = 1, n_ao
                  term(:) = term + dE_dphi(near(l), first + mu)*dphi(:, l, mu)
               END DO
               k = grid_rows(near(l))
               atom_l = ri_rs%grid_point_atom(k)
               dE_dR(:, atom_l) = dE_dR(:, atom_l) + term
               dE_dR(:, atom) = dE_dR(:, atom) - term
               separation(:) = points(:, l) - ri_rs%grid_point_offset(:, k) - r_atom
               DO i = 1, 3
                  virial(:, i) = virial(:, i) - term(:)*separation(i)
               END DO
            END DO
            DEALLOCATE (phi, dphi)
         END DO
         END DO
         END DO
         first = first + n_ao
      END DO

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_ao_values_gamma

END MODULE ri_rs_gamma_forces_stress
