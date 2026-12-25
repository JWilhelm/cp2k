!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Derivatives specific to E_c^RPA with RI-RS and k-points: Θ and Ξ of the orbitals, the
!>        right-hand side of the adjoint RI-RS equations from χ and W, and the adjoints of the RI
!>        metric and the Coulomb matrix.
!> \author Jan Wilhelm
! **************************************************************************************************
MODULE rpa_ri_rs_kp_forces_stress_utils
   USE ai_contraction,                  ONLY: decontraction,&
                                              force_trace
   USE ai_overlap,                      ONLY: overlap_ab
   USE basis_set_types,                 ONLY: gto_basis_set_p_type,&
                                              gto_basis_set_type
   USE distribution_2d_types,           ONLY: distribution_2d_type
   USE gw_ri_rs_kp_types,               ONLY: gwkp_type
   USE gw_ri_rs_kp_utils,               ONLY: band_weights_follow_eigenvalues,&
                                              band_weights_of_greens_function,&
                                              compute_G_ll_k_tau,&
                                              cosine_transform_ri_q,&
                                              count_time_loop_k_points,&
                                              f_one_minus_f_and_derivative,&
                                              start_time_loop_progress
   USE input_constants,                 ONLY: do_potential_id
   USE integral_library_types,          ONLY: coulomb_operator_type
   USE kinds,                           ONLY: dp,&
                                              int_1_size,&
                                              int_8
   USE kpoint_methods,                  ONLY: kpoint_init_cell_index
   USE kpoint_types,                    ONLY: kpoint_create,&
                                              kpoint_release,&
                                              kpoint_type
   USE mathconstants,                   ONLY: gaussi,&
                                              twopi,&
                                              z_one,&
                                              z_zero
   USE mathlib,                         ONLY: diag_complex,&
                                              inv_3x3
   USE message_passing,                 ONLY: mp_mem_avail_per_rank_GB,&
                                              mp_para_env_type
   USE orbital_pointers,                ONLY: ncoset
   USE particle_methods,                ONLY: get_particle_set
   USE particle_types,                  ONLY: particle_type
   USE post_scf_bandstructure_types,    ONLY: post_scf_bandstructure_type
   USE post_scf_bandstructure_utils,    ONLY: orbital_occupation
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type
   USE qs_kind_types,                   ONLY: qs_kind_type
   USE qs_neighbor_list_types,          ONLY: neighbor_list_set_p_type,&
                                              release_neighbor_list_sets
   USE qs_tensors,                      ONLY: build_2c_neighbor_lists
   USE ri_rs_api,                       ONLY: &
        G_ll_minus_k_from_conjugate_G_ll_k, X_ll_fft_batch_bytes, X_ll_fft_create, &
        X_ll_fft_execute, X_ll_fft_release, X_ll_fft_type, X_ll_k_to_cells, &
        accumulate_exchange_phi_z, add_exchange_singular_weight, add_hermitian_columns_to_real, &
        add_ll_matrices_times_vectors, ao_bloch_sums_on_grid, budget_after_reserve, &
        columns_per_mpi_batch, complex_bytes, coulomb_interaction_of_ll, coulomb_matrix_from_K_q, &
        eps_pseudo_inverse, exchange_energy_and_derivative_from_Phi_PQ, &
        exchange_operator_times_orbitals, exchange_singular_mesh_sum, finish_exchange_derivatives, &
        hermitian_columns_from_real, indices_of_minus_q, library_bytes, ll_batch_cols, &
        mesh_points_in_exchange_order, metric_and_coulomb_adjoints, mo_coefficients_of_rank, &
        project_ri_matrix_to_X_ll, real_bytes, regularized_inverse_eigenvalues, &
        regularized_metric_inverse_adjoint, ri_matrix_of_q_type, similarity_transform
   USE virial_methods,                  ONLY: virial_pair_force
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'rpa_ri_rs_kp_forces_stress_utils'

   PUBLIC :: add_minus_xc_operator_at_scf_occupations, &
             chi_adjoint_to_time, &
             compute_chi_z_adjoint, &
             compute_rpa_theta, &
             exchange_singular_weight_and_charge_derivative, &
             forces_stress_from_valence_projection, &
             metric_coulomb_adjoint

CONTAINS

! **************************************************************************************************
!> \brief Fewest batches of grid columns of the packed (r_l, r_l') triangle for Θ or χ Z A of the
!>        RPA
!>        derivatives whose (r_l, r_l') arrays and exchange buffers fit into the free memory per
!>        rank, as self_energy_ll_batches. If (n_grid+1)/2 batches do not fit either, a warning is
!>        printed.
!> \param bs_env number of grid points, k points, owned q points, RI functions, ranks; output unit
!> \param fixed_bytes bytes per rank of the arrays that do not depend on the (r_l, r_l')
!> \param quantity Θ(iτ) or χ Z A, for the output
!> \return number of batches
! **************************************************************************************************
   FUNCTION rpa_derivative_ll_batches(bs_env, fixed_bytes, quantity) RESULT(n_batches)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      REAL(KIND=dp), INTENT(IN)                          :: fixed_bytes
      CHARACTER(LEN=*), INTENT(IN)                       :: quantity
      INTEGER                                            :: n_batches

      INTEGER                                            :: k_batch, max_batches, n_batch_cols, &
                                                            n_cells, n_grid, n_k, n_rank, &
                                                            previous_batches
      INTEGER(KIND=int_8)                                :: n_ll_in_batch, n_ll_total
      REAL(KIND=dp)                                      :: available_GB, budget, ll_bytes, peak, &
                                                            previous_peak

      n_grid = bs_env%ri_rs%n_grid_points
      n_k = bs_env%nkp_scf_desymm
      n_rank = bs_env%para_env%num_pe
      n_cells = PRODUCT(bs_env%kpoints_scf_desymm%nkp_grid)
      n_ll_total = INT(n_grid, int_8)*(n_grid + 1)/2
      ! Per (l,l') of this rank: values on the k or q mesh, the FFT input, W(R) of Θ or the FFT
      ! output of χ, stencil weights and lattice images
      ll_bytes = complex_bytes*REAL(2*n_k, dp) + real_bytes*REAL(n_k + n_cells + 3, dp) + &
                 REAL(int_1_size*(n_cells + 3) + 3*STORAGE_SIZE(0)/8 + 1, dp)
      CALL mp_mem_avail_per_rank_GB(bs_env%para_env, available_GB)
      budget = budget_after_reserve(available_GB)
      max_batches = MAX(1, (n_grid + 1)/2)
      n_batches = 1
      previous_peak = HUGE(0.0_dp)
      DO
         ! A batch ends with a full column, so it holds at most n_(r_l, r_l') more than its share.
         n_ll_in_batch = MIN(n_ll_total, n_ll_total/n_batches + n_grid)
         k_batch = columns_per_mpi_batch(n_ll_in_batch, n_k, n_rank)
         n_batch_cols = MIN(n_grid, CEILING(SQRT(2.0_dp*REAL(n_ll_in_batch, dp))) + 1)
         ! (r_l, r_l') arrays, the exchange of G and of Z W Zᴴ, Z W on the batch rows, the receive
         ! buffer and the block of grid columns of the products with the grid vectors
         peak = fixed_bytes + ll_bytes*REAL((n_ll_in_batch + n_rank - 1)/n_rank, dp) + &
                complex_bytes*REAL(n_ll_in_batch, dp)*REAL(k_batch + 1, dp) + &
                complex_bytes*REAL(n_batch_cols, dp)*REAL(bs_env%n_RI, &
                                                          dp)*REAL(MIN(SIZE(bs_env%ri_rs_kp%Z_lP_q, 3), &
                                                                       k_batch), dp) + &
                complex_bytes*REAL(n_grid, dp)*REAL(MIN(n_grid, ll_batch_cols), dp) + &
                REAL(X_ll_fft_batch_bytes, dp) + library_bytes
         CALL bs_env%para_env%max(peak)
         IF (peak <= budget .OR. n_batches == max_batches) EXIT
         ! More batches only repeat the per-batch work once the memory left is not held by the grid
         ! (r_l, r_l').
         IF (previous_peak - peak < 0.01_dp*budget) THEN
            n_batches = previous_batches
            peak = previous_peak
            EXIT
         END IF
         previous_peak = peak
         previous_batches = n_batches
         n_batches = MIN(max_batches, 2*n_batches)
      END DO
      IF (peak > budget) THEN
         CALL cp_warn(__LOCATION__, &
                      "RPA "//quantity//": estimated memory exceeds the available memory")
      END IF
      IF (bs_env%unit_nr > 0 .AND. n_batches > 1) THEN
         WRITE (bs_env%unit_nr, '(T2,A,T71,I10)') &
            'RPA '//quantity//": batches of grid columns of the (r_l, r_l')", n_batches
      END IF

   END FUNCTION rpa_derivative_ll_batches

! **************************************************************************************************
!> \brief Θ_pq(k) and Θ̃_pq(k): the first-order change of E_c^RPA with the Kohn-Sham orbitals and
!>        eigenvalues of the SCF mesh. With
!>
!>          χ_ll'(R,iτ) = s G^occ_ll'(R,iτ) G^emp_ll'(R,iτ),
!>          G_ll'(k,iτ) = Σ_n ψ_nk(r_l) ψ_nk(r_l')* g_n(τ),
!>
!>        where g^occ_n(τ) = exp(-τ|ε_nk - ε_F|) for occupied and 0 for empty n (g^emp the other
!>        way round), and the adjoint A_ll'(R,iτ) = dE_c/dχ_ll'(R,iτ) on the (r_l, r_l') (W_PQ_tau
!>        of compute_W0 on the cells R of compute_chi),
!>
!>          Θ_pq(k) = (s/N_k) Σ_τ [J^emp_pq(k,iτ) g^occ_pq + J^occ_pq(k,iτ) g^emp_pq],
!>          J_pq(k,iτ) = ⟨ψ_pk|A G|ψ_qk⟩,
!>
!>        J^emp built from G^emp, J^occ from G^occ, and the divided differences
!>        g_pq = (g_p - g_q)/(ε_p - ε_q), g_pp = dg/dε; Θ̃ uses ε g instead of g,
!>        Θ_nn(k) = dE_c/dε_nk.
!>        At fixed C and ε, E_c depends on the AO values ϕ_μ(k,r_l) through
!>        ψ_nk(r_l) = Σ_μ ϕ_μ(k,r_l) C_μnk:
!>
!>          dE_c = 2 Re Σ_kμl Ξ_lμ(k) dϕ_μ(k,r_l),
!>          Ξ_lμ(k) = (s/N_k) Σ_τ Σ_n [A G ψ_nk]_l* g_n(τ) C_μnk,
!>
!>        with G^emp for occupied n and G^occ for empty n.
!>        Θ, Θ̃ and Ξ include E^EXX and Θ, Θ̃ the energy Σ_k Σ_i ⟨ψ_ik|O|ψ_ik⟩ s/N_k of a one-body
!>        operator O (Σˣ of the core functions), i.e. they belong to E_c + E^EXX + that energy.
!>
!> \param bs_env SCF mesh, imaginary-time grid, RI-RS grid, spin degeneracy s and para_env that
!>        owns the k points
!> \param gwkp_env W_PQ_tau = dE_c/dχ_PQ(q,iτ) of the solved q, ψ_nk(r_l) of the SCF mesh
!> \param one_body_mo ⟨ψ_pk|O|ψ_qk⟩, indexed (p, q, local k, spin) as theta, allocated only with
!>        core functions
!> \param theta Θ_pq(k), indexed (p, q, local k, spin), for the k points owned in bs_env%para_env,
!>        MOD(k-1,P), and only for the first one of each pair k, -k (indices_of_minus_q); the AO
!>        matrices C Θ Cᴴ at -k are the complex conjugates of those at k
!> \param theta_energy Θ̃_pq(k), same layout
!>        With core functions, χ is built from the orbitals projected onto the valence basis,
!>        ψ̃_n = Σ_μ v_μ C̃_μn (project_mo_coeff_onto_valence_basis), and E^EXX from the rows of C
!>        that belong to the diffuse parts v_μ; Ξ has the functions v_μ. A change of the overlap
!>        matrices changes C̃ at fixed C (forces_stress_from_valence_projection).
!> \param xi Ξ_lμ(k), indexed (l, μ, local k, spin); added to if already allocated
!> \param projection_gradient with core functions D_μn(k)*, D(k) = ∂E_c/∂C̃(k)*, indexed
!>        (diffuse part μ, n, local k, spin); for the pair k, -k their sum at the first one, as
!>        only the real part of Tr[D† dC̃] enters
! **************************************************************************************************
   SUBROUTINE compute_rpa_theta(bs_env, gwkp_env, one_body_mo, theta, theta_energy, xi, &
                                projection_gradient)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT), TARGET             :: gwkp_env
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(INOUT)       :: one_body_mo(:, :, :, :)
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(OUT)         :: theta(:, :, :, :), &
                                                            theta_energy(:, :, :, :)
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(INOUT)       :: xi(:, :, :, :)
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(OUT) :: projection_gradient(:, :, :, :)

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'compute_rpa_theta'

      COMPLEX(KIND=dp), ALLOCATABLE                      :: diffuse_functions(:, :, :), &
                                                            J_psi(:, :, :), values_k(:, :, :)
      COMPLEX(KIND=dp), ALLOCATABLE, TARGET :: mo_coeff(:, :, :, :), &
         mo_coeff_exchange_separate(:, :, :, :)
      COMPLEX(KIND=dp), DIMENSION(:, :, :, :), POINTER   :: mo_coeff_exchange, psi_exchange
      INTEGER :: first, handle, i_batch, i_component, i_t, ikp_local, ispin, last, n_ao, &
         n_ao_grid, n_cells, n_grid, n_k_needed, n_ll_batches, n_rank, nkp, nkp_local
      INTEGER, ALLOCATABLE                               :: k_counts(:), k_order(:), local_k(:), &
                                                            minus_k(:)
      LOGICAL                                            :: with_core_functions
      LOGICAL, ALLOCATABLE                               :: cell_active(:), needed_k(:)
      REAL(KIND=dp)                                      :: fixed_bytes
      REAL(KIND=dp), ALLOCATABLE                         :: band_weight_derivatives(:, :), &
                                                            band_weights(:, :), &
                                                            greens_function_norms(:, :), &
                                                            W_R(:, :, :)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(ri_matrix_of_q_type), ALLOCATABLE             :: coulomb_q(:)
      TYPE(X_ll_fft_type)                                :: fft_of_q_mesh, fft_work

      CALL timeset(routineN, handle)

      para_env => bs_env%para_env
      nkp = bs_env%nkp_scf_desymm
      n_ao = bs_env%n_ao
      n_ao_grid = bs_env%ri_rs_kp%n_ao
      n_grid = bs_env%ri_rs%n_grid_points
      n_rank = para_env%num_pe
      n_cells = SIZE(bs_env%ri_rs_kp%cells_R_of_k_mesh, 2)
      nkp_local = (nkp - 1 - para_env%mepos + n_rank)/n_rank
      ! Time reversal: Θ, Θ̃ in the AO basis and Ξ at -k are the complex conjugates of those at k,
      ! so A G ψ is needed for one k point of each pair k, -k. local_k: their local indices
      ALLOCATE (needed_k(nkp))
      ALLOCATE (minus_k(nkp))
      CALL indices_of_minus_q(bs_env%kpoints_DOS%xkp(:, 1:nkp), minus_k)
      needed_k(:) = [(ikp_local <= minus_k(ikp_local), ikp_local=1, nkp)]
      CALL mesh_points_in_exchange_order(needed_k, n_rank, 1, k_order, k_counts)
      n_k_needed = SUM(k_counts)
      ALLOCATE (local_k(k_counts(para_env%mepos)))
      local_k(:) = PACK([(ikp_local, ikp_local=1, nkp_local)], &
                        needed_k(para_env%mepos + 1:nkp:n_rank))
      ! A G ψ, Ξ, and the MO coefficients, Θ, Θ̃; with core functions also the diffuse parts, a
      ! second set of MO coefficients and D*. W_PQ_tau and ψ_nk(r_l) are already counted in the
      ! available memory.
      with_core_functions = ALLOCATED(bs_env%valence_aos)
      fixed_bytes = complex_bytes*REAL(n_grid, dp)*REAL(n_ao, dp)* &
                    REAL(nkp_local*(MERGE(2, 1, with_core_functions) + bs_env%n_spin), dp) + &
                    complex_bytes*REAL(n_ao, dp)**2* &
                    REAL(nkp_local*MERGE(5, 3, with_core_functions)*bs_env%n_spin, dp)
      n_ll_batches = rpa_derivative_ll_batches(bs_env, fixed_bytes, 'Θ(iτ)')
      ALLOCATE (J_psi(n_grid, n_ao, nkp_local))
      ALLOCATE (theta(n_ao, n_ao, nkp_local, bs_env%n_spin), SOURCE=z_zero)
      ALLOCATE (theta_energy, MOLD=theta)
      theta_energy(:, :, :, :) = z_zero
      IF (.NOT. ALLOCATED(xi)) ALLOCATE (xi(n_grid, n_ao_grid, nkp_local, bs_env%n_spin), SOURCE=z_zero)
      ALLOCATE (band_weights(n_ao, nkp_local), band_weight_derivatives(n_ao, nkp_local))
      ALLOCATE (greens_function_norms(n_cells, 2), cell_active(n_cells))
      ! rows of the AO functions on the grid: C̃ for χ, C for E^EXX
      IF (with_core_functions) THEN
         CALL mo_coefficients_of_rank(para_env, bs_env%cfm_mo_coeff_kp_valence(1:nkp, :), mo_coeff, &
                                      bs_env%valence_aos)
         CALL mo_coefficients_of_rank(para_env, bs_env%cfm_mo_coeff_kp(1:nkp, :), &
                                      mo_coeff_exchange_separate, bs_env%valence_aos)
         mo_coeff_exchange => mo_coeff_exchange_separate
         ! diffuse parts v_μ(k,r_l)
         CALL ao_bloch_sums_on_grid(bs_env%ri_rs_kp, diffuse_functions)
         ALLOCATE (projection_gradient(n_ao_grid, n_ao, nkp_local, bs_env%n_spin), SOURCE=z_zero)
         psi_exchange => gwkp_env%psi_valence_rows_lm_k
      ELSE
         CALL mo_coefficients_of_rank(para_env, bs_env%cfm_mo_coeff_kp(1:nkp, :), mo_coeff)
         mo_coeff_exchange => mo_coeff
         psi_exchange => gwkp_env%psi_lm_k
      END IF
      ! E^EXX = Σ_R Σ_ll' V_ll'(R) Φ_l'l(R) with Φ = -(s/2) D², D = G^occ(iτ = 0), and V the grid
      ! transform of Z K Zᴴ, K = M⁻¹ V M⁻¹: dE^EXX/dD = -s V D, the term of Θ and Ξ with A -> -K
      ! and G^occ at τ = 0 (exchange_operator_times_orbitals).
      CALL coulomb_matrix_from_K_q(bs_env%ri_rs_kp, coulomb_q)

      CALL start_time_loop_progress(bs_env, 'Θ(iτ)', 'k points of G and S', 1, n_rank, &
                                    INT(n_ll_batches*bs_env%n_spin, int_8)* &
                                    INT(bs_env%num_time_freq_points*(3*nkp + 2*n_k_needed) + &
                                        nkp + n_k_needed, int_8))
      ! Θ, Θ̃ and Ξ are sums over the (r_l, r_l'): each batch of grid columns adds its (r_l, r_l').
      DO i_batch = 1, n_ll_batches
         CALL X_ll_fft_create(bs_env%ri_rs_kp, i_batch, n_ll_batches, para_env, fft_work, &
                              .FALSE., k_order)
         ! W_ll'(q) and V_ll'(q) are on the q mesh
         CALL X_ll_fft_create(bs_env%ri_rs_kp, i_batch, n_ll_batches, para_env, fft_of_q_mesh, &
                              .FALSE., index_of_minus_q=bs_env%ri_rs_kp%index_of_minus_q, &
                              inverse_on_q_mesh=.TRUE., reuse=fft_work)
         CALL G_ll_minus_k_from_conjugate_G_ll_k(fft_work, gwkp_env%eigenvalues_G(:, :, 1), &
                                                 band_weights_follow_eigenvalues(bs_env))
         ALLOCATE (values_k(fft_work%n_ll, 1, nkp), W_R(fft_work%n_ll, 1, n_cells))
         DO i_t = 1, bs_env%num_time_freq_points
            CALL project_ri_matrix_to_X_ll(n_grid, bs_env%n_RI, bs_env%ri_rs_kp%Z_lP_q, &
                                           gwkp_env%W_PQ_tau, i_t, &
                                           para_env, fft_of_q_mesh, values_k)
            CALL X_ll_k_to_cells(values_k, fft_of_q_mesh, values_R=W_R)
            DO ispin = 1, bs_env%n_spin
               ! The cells of χ in compute_chi need the norms of both G before the first product is
               ! transformed. X_ll_k_to_cells writes G A into the FFT input of fft_work, so each
               ! product is transformed at once. G^occ of the few occupied bands is formed twice.
               ! i_component = 1: J^emp from G^emp, multiplied by g^occ_pq; 2: J^occ, multiplied by
               ! g^emp_pq
               CALL compute_G_ll_k_tau(bs_env, gwkp_env%psi_lm_k(:, :, :, ispin), para_env, i_t, &
                                       ispin, .TRUE., &
                                       fft_work, values_k)
               CALL X_ll_k_to_cells(values_k, fft_work, norm_squared=greens_function_norms(:, 1))
               DO i_component = 1, 2
                  CALL compute_G_ll_k_tau(bs_env, gwkp_env%psi_lm_k(:, :, :, ispin), para_env, &
                                          i_t, ispin, &
                                          i_component == 2, fft_work, values_k)
                  IF (i_component == 1) THEN
                     CALL X_ll_k_to_cells(values_k, fft_work, multiply_R=W_R, &
                                          product_scale=1.0_dp, &
                                          norm_squared=greens_function_norms(:, 2))
                     CALL para_env%sum(greens_function_norms)
                     greens_function_norms(:, :) = greens_function_norms/fft_work%fraction_of_all_ll
                     cell_active(:) = .NOT. (SQRT(greens_function_norms(:, 1))/REAL(bs_env%n_atom, dp)**2 < &
                                             bs_env%eps_filter) .AND. &
                                      .NOT. (SQRT(greens_function_norms(:, 2))/REAL(bs_env%n_atom, dp)**2 < &
                                             bs_env%eps_filter)
                  ELSE
                     CALL X_ll_k_to_cells(values_k, fft_work, multiply_R=W_R, product_scale=1.0_dp)
                  END IF
                  CALL X_ll_fft_execute(fft_work, values_k(:, :, 1:n_k_needed), cell_active, &
                                        'RPA Θ: product A G of a time point')
                  CALL band_weights_of_greens_function(bs_env, para_env, ispin, i_t, &
                                                       i_component == 1, band_weights, &
                                                       band_weight_derivatives)
                  CALL band_range_with_weight(band_weights(:, local_k), first, last)
                  J_psi(:, first:last, :) = z_zero
                  CALL add_ll_matrices_times_vectors(values_k(:, :, 1:n_k_needed), para_env, &
                                                     fft_work, k_counts, &
                                                     gwkp_env%psi_lm_k(:, first:last, :, ispin), &
                                                     J_psi(:, first:last, :), local_indices=local_k)
                  CALL accumulate_theta_and_xi(bs_env, gwkp_env, ispin, first, last, band_weights, &
                                               band_weight_derivatives, J_psi, &
                                               gwkp_env%psi_lm_k(:, :, :, ispin), mo_coeff, &
                                               theta, theta_energy, xi, &
                                               diffuse_functions=diffuse_functions, &
                                               projection_gradient=projection_gradient)
                  CALL count_time_loop_k_points(bs_env, INT(n_k_needed, int_8))
               END DO
            END DO
         END DO
         ! V_ll'(R) in the array of W_ll'(R,iτ)
         CALL coulomb_interaction_of_ll(bs_env%ri_rs_kp, coulomb_q, fft_of_q_mesh, values_k, W_R)
         DO ispin = 1, bs_env%n_spin
            CALL compute_G_ll_k_tau(bs_env, psi_exchange(:, :, :, ispin), para_env, 0, &
                                    ispin, .TRUE., fft_work, values_k, &
                                    with_frozen_core_bands=.TRUE.)
            CALL band_weights_of_greens_function(bs_env, para_env, ispin, 0, .TRUE., &
                                                 band_weights, band_weight_derivatives, &
                                                 with_frozen_core_bands=.TRUE.)
            CALL band_range_with_weight(band_weights(:, local_k), first, last)
            J_psi(:, first:last, :) = z_zero
            CALL exchange_operator_times_orbitals(fft_work, W_R, values_k, para_env, k_counts, &
                                                  psi_exchange(:, first:last, :, ispin), &
                                                  J_psi(:, first:last, :), local_indices=local_k)
            ! Slab or wire: Λ ∂W/∂ψ_n*(k,r_l) = (s/N_k) f_nk Λ X_ln(k) of the weight W of the
            ! 1/|q| or ln|q| term of E^EXX, an exchange term with V_ll'(R) = -2Λ q_l q_l'*
            IF (ALLOCATED(gwkp_env%fitted_grid_charges) .AND. i_batch == 1) THEN
               CALL add_exchange_singular_weight( &
                  gwkp_env%psi_lm_k(:, first:last, 1:nkp_local, ispin), &
                  band_weights(first:last, 1:nkp_local), gwkp_env%fitted_grid_charges, &
                  gwkp_env%exchange_singular_prefactor, &
                  orbital_derivative=J_psi(:, first:last, 1:nkp_local))
            END IF
            ! the one-body operator belongs to no (r_l, r_l'), it is added once
            IF (i_batch == 1) THEN
               CALL accumulate_theta_and_xi(bs_env, gwkp_env, ispin, first, last, band_weights, &
                                            band_weight_derivatives, J_psi, &
                                            psi_exchange(:, :, :, ispin), mo_coeff_exchange, &
                                            theta, theta_energy, xi, one_body_mo)
            ELSE
               CALL accumulate_theta_and_xi(bs_env, gwkp_env, ispin, first, last, band_weights, &
                                            band_weight_derivatives, J_psi, &
                                            psi_exchange(:, :, :, ispin), mo_coeff_exchange, &
                                            theta, theta_energy, xi)
            END IF
            CALL count_time_loop_k_points(bs_env, INT(n_k_needed, int_8))
         END DO
         CALL X_ll_fft_release(fft_of_q_mesh)
         CALL X_ll_fft_release(fft_work)
         DEALLOCATE (values_k, W_R)
      END DO
      gwkp_env%k_points_total = 0
      IF (ALLOCATED(gwkp_env%dE_c_d_fitted_density)) THEN
         CALL add_density_f_one_minus_f_derivative(bs_env, gwkp_env, J_psi, band_weights, &
                                                   band_weight_derivatives, mo_coeff, theta, &
                                                   theta_energy, xi, diffuse_functions, &
                                                   projection_gradient)
      END IF
      IF (with_core_functions) DEALLOCATE (diffuse_functions, mo_coeff_exchange_separate)

      DEALLOCATE (band_weights, band_weight_derivatives)
      DEALLOCATE (needed_k, k_order, k_counts, local_k, minus_k, coulomb_q, J_psi, mo_coeff, &
                  greens_function_norms, cell_active)
      IF (ALLOCATED(one_body_mo)) DEALLOCATE (one_body_mo)

      CALL timestop(handle)

   END SUBROUTINE compute_rpa_theta

! **************************************************************************************************
!> \brief Adds the derivative of -E^xc[n] to Θ and Θ̃ of compute_rpa_theta. n is the density of the
!>        SCF with the occupations f_nk of the SCF, also when RPA is calculated at zero temperature
!>        (zero_temperature_for_large_scf_gap):
!>
!>          Θ_pq(k) += -(s/N_k) (f_p - f_q)/(ε_p - ε_q) ⟨ψ_pk|v^xc|ψ_qk⟩, Θ̃ with ε f instead of f.
!>
!> \param bs_env SCF mesh, eigenvalues, spin degeneracy s and para_env that owns the k points
!> \param kT k_B T of the SCF, 0 without smearing
!> \param mu chemical potential of the SCF, not used for kT = 0
!> \param minus_xc_mo -⟨ψ_pk|v^xc|ψ_qk⟩, indexed (p, q, local k, spin)
!> \param theta Θ_pq(k), same layout
!> \param theta_energy Θ̃_pq(k), same layout
! **************************************************************************************************
   SUBROUTINE add_minus_xc_operator_at_scf_occupations(bs_env, kT, mu, minus_xc_mo, theta, theta_energy)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      REAL(KIND=dp), INTENT(IN)                          :: kT, mu
      COMPLEX(KIND=dp), INTENT(IN)                       :: minus_xc_mo(:, :, :, :)
      COMPLEX(KIND=dp), INTENT(INOUT)                    :: theta(:, :, :, :), &
                                                            theta_energy(:, :, :, :)

      INTEGER                                            :: ikp, ikp_local, ispin, n_ao
      REAL(KIND=dp)                                      :: weight
      REAL(KIND=dp), ALLOCATABLE                         :: divided(:, :), divided_energy(:, :), &
                                                            occupation_derivatives(:), &
                                                            occupations(:)

      n_ao = bs_env%n_ao
      weight = bs_env%spin_degeneracy/REAL(bs_env%nkp_scf_desymm, dp)
      ALLOCATE (divided(n_ao, n_ao), divided_energy(n_ao, n_ao), occupations(n_ao))
      ALLOCATE (occupation_derivatives(n_ao), SOURCE=0.0_dp)
      DO ispin = 1, bs_env%n_spin
         DO ikp = bs_env%para_env%mepos + 1, bs_env%nkp_scf_desymm, bs_env%para_env%num_pe
            ikp_local = (ikp - 1)/bs_env%para_env%num_pe + 1
            ASSOCIATE (energies => bs_env%eigenval_scf(:, ikp, ispin))
               IF (kT > 0.0_dp) THEN
                  occupations(:) = orbital_occupation(energies - mu, kT)
                  occupation_derivatives(:) = -occupations*orbital_occupation(mu - energies, kT)/kT
               ELSE
                  occupations(:) = 0.0_dp
                  occupations(1:bs_env%n_occ(ispin)) = 1.0_dp
               END IF
               CALL divided_differences(energies, occupations, occupation_derivatives, divided, &
                                        divided_energy)
            END ASSOCIATE
            theta(:, :, ikp_local, ispin) = theta(:, :, ikp_local, ispin) + &
                                            weight*divided*minus_xc_mo(:, :, ikp_local, ispin)
            theta_energy(:, :, ikp_local, ispin) = theta_energy(:, :, ikp_local, ispin) + &
                                                   weight*divided_energy*minus_xc_mo(:, :, ikp_local, ispin)
         END DO
      END DO
      DEALLOCATE (divided, divided_energy, occupations, occupation_derivatives)

   END SUBROUTINE add_minus_xc_operator_at_scf_occupations

! **************************************************************************************************
!> \brief Adds the terms of one time point, spin and Green's function to Θ, Θ̃ and Ξ of
!>        compute_rpa_theta:
!>
!>          J_pq(k) = ⟨ψ_pk|J ψ_qk⟩ (+ ⟨ψ_pk|O|ψ_qk⟩),
!>          Θ_pq(k) += (s/N_k) g_pq J_pq(k),   Θ̃_pq(k) += (s/N_k) (εg)_pq J_pq(k),
!>          Ξ_lμ(k) += (s/N_k) Σ_n [J ψ_nk]_l* g_n C_μnk,
!>
!>        for one k of each pair k, -k; Ξ(k) counts twice for the pair, as Ξ(-k) = Ξ(k)*.
!>        J ψ_nk = A G ψ_nk on the grid. g_n is the weight of band n
!>        (band_weights_of_greens_function, or the weight f_n (1 - f_n) of
!>        f_one_minus_f_and_derivative), and g_pq, (εg)_pq are its
!>        divided differences (divided_differences). g_pq vanishes if both g_p and g_q do, so J ψ_qk
!>        is needed for the bands q with a weight only; J_pq with p, but not q in this range is
!>        J_qp* of the Hermitian J.
!>
!> \param bs_env SCF mesh, spin degeneracy s and para_env that owns the k points
!> \param gwkp_env ψ_nk(r_l) and ε_nk of the SCF mesh
!> \param ispin spin of the orbitals
!> \param first first band with a weight (band_range_with_weight)
!> \param last last band with a weight
!> \param band_weights g_n, indexed (n, local k)
!> \param band_weight_derivatives dg_n/dε_n, indexed (n, local k)
!> \param J_psi A G ψ_nk on the grid, n = first, ..., last, indexed (l, n, local k)
!> \param psi ψ_nk(r_l) of the same spin, indexed (l, n, local k)
!> \param mo_coeff C_μnk of the AO functions μ on the grid, indexed (μ, n, local k, spin)
!> \param theta Θ_pq(k), indexed (p, q, local k, spin)
!> \param theta_energy Θ̃_pq(k), same layout as theta
!> \param xi Ξ_lμ(k), indexed (l, μ, local k, spin)
!> \param one_body_mo ⟨ψ_pk|O|ψ_qk⟩, indexed (p, q, local k, spin)
!> \param diffuse_functions diffuse parts v_μ(k,r_l), indexed (l, μ, local k)
!> \param projection_gradient D_μn(k)* += (s/N_k) Σ_l v_μ(k,r_l) [J ψ_nk]_l* g_n, twice for the
!>        pair k, -k, indexed (μ, n, local k, spin)
! **************************************************************************************************
   SUBROUTINE accumulate_theta_and_xi(bs_env, gwkp_env, ispin, first, last, band_weights, &
                                      band_weight_derivatives, J_psi, psi, mo_coeff, theta, &
                                      theta_energy, xi, one_body_mo, diffuse_functions, &
                                      projection_gradient)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(IN)                        :: gwkp_env
      INTEGER, INTENT(IN)                                :: ispin, first, last
      REAL(KIND=dp), INTENT(IN)                          :: band_weights(:, :), &
                                                            band_weight_derivatives(:, :)
      COMPLEX(KIND=dp), INTENT(IN)                       :: J_psi(:, :, :), psi(:, :, :), &
                                                            mo_coeff(:, :, :, :)
      COMPLEX(KIND=dp), INTENT(INOUT)                    :: theta(:, :, :, :), &
                                                            theta_energy(:, :, :, :), &
                                                            xi(:, :, :, :)
      COMPLEX(KIND=dp), INTENT(IN), OPTIONAL             :: one_body_mo(:, :, :, :), &
                                                            diffuse_functions(:, :, :)
      COMPLEX(KIND=dp), INTENT(INOUT), OPTIONAL :: projection_gradient(:, :, :, :)

      COMPLEX(KIND=dp), ALLOCATABLE                      :: J_pq(:, :), scaled_J_psi(:, :)
      INTEGER                                            :: ikp, ikp_local, n, n_ao, n_ao_grid, &
                                                            n_bands, n_grid, n_rank, nkp
      INTEGER, ALLOCATABLE                               :: minus_k(:)
      REAL(KIND=dp)                                      :: k_multiplicity, weight
      REAL(KIND=dp), ALLOCATABLE                         :: divided(:, :), divided_energy(:, :)

      n_ao = bs_env%n_ao
      n_ao_grid = SIZE(mo_coeff, 1)
      n_grid = bs_env%ri_rs%n_grid_points
      nkp = bs_env%nkp_scf_desymm
      n_rank = bs_env%para_env%num_pe
      weight = bs_env%spin_degeneracy/REAL(nkp, dp)
      n_bands = last - first + 1
      IF (n_bands == 0) RETURN
      ALLOCATE (J_pq(n_ao, n_ao), scaled_J_psi(n_grid, first:last), divided(n_ao, n_ao), &
                divided_energy(n_ao, n_ao), minus_k(nkp))
      CALL indices_of_minus_q(bs_env%kpoints_DOS%xkp(:, 1:nkp), minus_k)
      DO ikp = bs_env%para_env%mepos + 1, nkp, n_rank
         IF (minus_k(ikp) < ikp) CYCLE
         ikp_local = (ikp - 1)/n_rank + 1
         k_multiplicity = MERGE(1.0_dp, 2.0_dp, minus_k(ikp) == ikp)
         J_pq(:, :) = z_zero
         CALL zgemm('C', 'N', n_ao, n_bands, n_grid, z_one, psi(:, :, ikp_local), n_grid, &
                    J_psi(:, first:last, ikp_local), n_grid, z_zero, J_pq(:, first:last), n_ao)
         DO n = 1, n_ao
            IF (n < first .OR. n > last) J_pq(first:last, n) = CONJG(J_pq(n, first:last))
         END DO
         IF (PRESENT(one_body_mo)) J_pq(:, :) = J_pq + one_body_mo(:, :, ikp_local, ispin)
         CALL divided_differences(gwkp_env%eigenvalues_G(:, ikp, ispin), band_weights(:, ikp_local), &
                                  band_weight_derivatives(:, ikp_local), divided, divided_energy)
         DO n = first, last
            scaled_J_psi(:, n) = CONJG(J_psi(:, n, ikp_local))*weight*k_multiplicity* &
                                 band_weights(n, ikp_local)
         END DO
         CALL zgemm('N', 'T', n_grid, n_ao_grid, n_bands, z_one, scaled_J_psi, n_grid, &
                    mo_coeff(:, first:last, ikp_local, ispin), n_ao_grid, z_one, &
                    xi(:, :, ikp_local, ispin), n_grid)
         IF (PRESENT(projection_gradient)) THEN
            CALL zgemm('T', 'N', n_ao_grid, n_bands, n_grid, z_one, &
                       diffuse_functions(:, :, ikp_local), n_grid, scaled_J_psi, n_grid, z_one, &
                       projection_gradient(:, first:last, ikp_local, ispin), n_ao_grid)
         END IF
         theta(:, :, ikp_local, ispin) = theta(:, :, ikp_local, ispin) + weight*divided*J_pq
         theta_energy(:, :, ikp_local, ispin) = theta_energy(:, :, ikp_local, ispin) + &
                                                weight*divided_energy*J_pq
      END DO
      DEALLOCATE (J_pq, scaled_J_psi, divided, divided_energy, minus_k)

   END SUBROUTINE accumulate_theta_and_xi

! **************************************************************************************************
!> \brief Bands first, ..., last with a weight in the Green's function at any k point of this rank;
!>        first = 1, last = 0 if there is none.
!> \param band_weights w_nk(τ) of band_weights_of_greens_function, indexed (n, local k)
!> \param first first band with w_nk(τ) > 0
!> \param last last band with w_nk(τ) > 0
! **************************************************************************************************
   PURE SUBROUTINE band_range_with_weight(band_weights, first, last)
      REAL(KIND=dp), INTENT(IN)                          :: band_weights(:, :)
      INTEGER, INTENT(OUT)                               :: first, last

      LOGICAL :: has_weight(SIZE(band_weights, 1))

      has_weight(:) = ANY(band_weights > 0.0_dp, DIM=2)
      first = MAX(1, FINDLOC(has_weight, .TRUE., DIM=1))
      last = FINDLOC(has_weight, .TRUE., DIM=1, BACK=.TRUE.)

   END SUBROUTINE band_range_with_weight

! **************************************************************************************************
!> \brief Finite temperature: adds to Θ, Θ̃ and Ξ the derivative of E_c through ρ and N of the
!>        terms n = m of χ(q=0) (compute_charge_leak_q0),
!>
!>          dE_c = 2 Re(aᴴ dŶ) + b dN,   Ŷ = Z(0)ᴴ ρ,
!>
!>          ρ_l = (s/N_k) Σ_kn f_nk (1 - f_nk) |ψ_nk(r_l)|²,   N = (s/N_k) Σ_kn f_nk (1 - f_nk),
!>
!>        with a, b of chi_adjoint_to_time. At fixed Z(0), dE_c = Σ_l h_l dρ_l + b dN with
!>        h = 2 Re(Z(0) a). ρ is built like the diagonal of a Green's function with the weight
!>        w_n = f_n (1 - f_n) instead of g_n(τ), so h ψ_nk enters accumulate_theta_and_xi like
!>        A G ψ_nk. N depends only on the orbital energies:
!>
!>          Θ_nn(k) += (s/N_k) b dw_n/dε_n,   Θ̃_nn(k) += ε_nk (s/N_k) b dw_n/dε_n.
!>
!>        The part through Z(0) is added in compute_chi_z_adjoint.
!> \param bs_env SCF mesh, Fermi level, k_B T, spin degeneracy s and para_env that owns the
!>        k points
!> \param gwkp_env Z(0), ψ_nk(r_l), ε_nk, dE_c_d_fitted_density a, dE_c_d_sum_f_one_minus_f b
!> \param J_psi work array, indexed (l, n, local k)
!> \param weight work array for w_n, indexed (n, local k)
!> \param weight_derivative work array for dw_n/dε_n, indexed (n, local k)
!> \param mo_coeff C_μnk, indexed (μ, n, local k, spin)
!> \param theta Θ_pq(k), indexed (p, q, local k, spin)
!> \param theta_energy Θ̃_pq(k), same layout as theta
!> \param xi Ξ_lμ(k), indexed (l, μ, local k, spin)
!> \param diffuse_functions diffuse parts v_μ(k,r_l), indexed (l, μ, local k)
!> \param projection_gradient D_μn(k)* of accumulate_theta_and_xi
! **************************************************************************************************
   SUBROUTINE add_density_f_one_minus_f_derivative(bs_env, gwkp_env, J_psi, weight, &
                                                   weight_derivative, mo_coeff, theta, &
                                                   theta_energy, xi, diffuse_functions, &
                                                   projection_gradient)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(IN)                        :: gwkp_env
      COMPLEX(KIND=dp), INTENT(INOUT)                    :: J_psi(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: weight(:, :), weight_derivative(:, :)
      COMPLEX(KIND=dp), INTENT(IN)                       :: mo_coeff(:, :, :, :)
      COMPLEX(KIND=dp), INTENT(INOUT)                    :: theta(:, :, :, :), &
                                                            theta_energy(:, :, :, :), &
                                                            xi(:, :, :, :)
      COMPLEX(KIND=dp), INTENT(IN), OPTIONAL             :: diffuse_functions(:, :, :)
      COMPLEX(KIND=dp), INTENT(INOUT), OPTIONAL :: projection_gradient(:, :, :, :)

      INTEGER                                            :: ikp, ikp_local, ispin, n, n_rank
      REAL(KIND=dp)                                      :: count_prefactor
      REAL(KIND=dp), ALLOCATABLE                         :: h(:)

      n_rank = bs_env%para_env%num_pe
      ! (s/N_k) b
      count_prefactor = bs_env%spin_degeneracy/REAL(bs_env%nkp_scf_desymm, dp)* &
                        gwkp_env%dE_c_d_sum_f_one_minus_f
      ALLOCATE (h(bs_env%ri_rs%n_grid_points))
      h(:) = 2.0_dp*REAL(MATMUL(bs_env%ri_rs_kp%Z_lP_zero(:, 2:, 1), gwkp_env%dE_c_d_fitted_density), dp)
      DO ispin = 1, bs_env%n_spin
         DO ikp = bs_env%para_env%mepos + 1, bs_env%nkp_scf_desymm, n_rank
            ikp_local = (ikp - 1)/n_rank + 1
            CALL f_one_minus_f_and_derivative(gwkp_env%eigenvalues_G(:, ikp, ispin) - &
                                              bs_env%e_fermi(ispin), bs_env%temperature, &
                                              weight(:, ikp_local), &
                                              weight_derivative(:, ikp_local))
            DO n = 1, bs_env%n_ao
               J_psi(:, n, ikp_local) = h*gwkp_env%psi_lm_k(:, n, ikp_local, ispin)
               theta(n, n, ikp_local, ispin) = theta(n, n, ikp_local, ispin) + &
                                               count_prefactor*weight_derivative(n, ikp_local)
               theta_energy(n, n, ikp_local, ispin) = &
                  theta_energy(n, n, ikp_local, ispin) + gwkp_env%eigenvalues_G(n, ikp, ispin)* &
                  count_prefactor*weight_derivative(n, ikp_local)
            END DO
         END DO
         CALL accumulate_theta_and_xi(bs_env, gwkp_env, ispin, 1, bs_env%n_ao, weight, &
                                      weight_derivative, J_psi, &
                                      gwkp_env%psi_lm_k(:, :, :, ispin), mo_coeff, theta, &
                                      theta_energy, xi, diffuse_functions=diffuse_functions, &
                                      projection_gradient=projection_gradient)
      END DO
      DEALLOCATE (h)

   END SUBROUTINE add_density_f_one_minus_f_derivative

! **************************************************************************************************
!> \brief Right-hand side of the adjoint RI-RS equations in imaginary time:
!>        R_lP(q) = Σ_t Σ_l'Q χ_ll'(q,iτ_t) Z_l'Q(q) A_QP(q,iτ_t)
!>        with A = dE_c/dχ_PQ(q,iτ) from compute_W0. At fixed orbitals, χ_PQ = Zᴴ χ Z gives
!>        dE_c = (1/N_k) Σ_q 2 Re Σ_lP R_lP(q)* dZ_lP(q). χ_ll'(q,iτ) is recomputed on the cells of
!>        compute_chi, for the q points solved there (-q gives R(q)*). E^EXX adds R += Φ Z K and
!>        Φ_PQ to gamma_K (dE^EXX/dK), so that R, B and the metric adjoints belong to E_c + E^EXX.
!> \param bs_env SCF mesh, imaginary-time grid, RI-RS grid, spin degeneracy s and para_env
!> \param gwkp_env W_PQ_tau = A of the solved q, Z_lP_q and ψ_nk(r_l) of the SCF mesh
!> \param chi_z_adjoint R_lP(q), indexed
!>        (l, P, solved q owned by this rank, MOD(q,P), in the order of bs_env%ri_rs_kp%local_index_of_q);
!>        added to if already allocated
! **************************************************************************************************
   SUBROUTINE compute_chi_z_adjoint(bs_env, gwkp_env, chi_z_adjoint)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT), TARGET             :: gwkp_env
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(INOUT)       :: chi_z_adjoint(:, :, :)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'compute_chi_z_adjoint'

      COMPLEX(KIND=dp), ALLOCATABLE                      :: chi_grid_q(:, :, :), G_grid_k(:, :, :), &
                                                            interaction(:, :), &
                                                            z_interaction(:, :, :)
      COMPLEX(KIND=dp), DIMENSION(:, :, :, :), POINTER   :: psi_exchange
      INTEGER                                            :: handle, i_batch, i_t, iq_local, iq_zero, &
                                                            ispin, n_cells, n_grid, n_ll_batches, &
                                                            n_q_local, n_q_needed, n_RI, nkp
      INTEGER, ALLOCATABLE                               :: needed_q(:), q_counts(:)
      LOGICAL, ALLOCATABLE                               :: cell_active(:), needed(:)
      REAL(KIND=dp)                                      :: fixed_bytes
      REAL(KIND=dp), ALLOCATABLE                         :: greens_function_norms(:, :)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(ri_matrix_of_q_type), ALLOCATABLE             :: coulomb_interaction_q(:), &
                                                            exchange_chi_q(:)
      TYPE(X_ll_fft_type)                                :: fft_work

      CALL timeset(routineN, handle)

      para_env => bs_env%para_env
      nkp = bs_env%nkp_scf_desymm
      n_grid = bs_env%ri_rs%n_grid_points
      n_RI = bs_env%n_RI
      n_q_local = SIZE(bs_env%ri_rs_kp%Z_lP_q, 3)
      ! core functions: E^EXX of the valence functions from the valence rows of the SCF orbitals
      psi_exchange => gwkp_env%psi_lm_k
      IF (ALLOCATED(gwkp_env%psi_valence_rows_lm_k)) psi_exchange => gwkp_env%psi_valence_rows_lm_k
      n_cells = SIZE(bs_env%ri_rs_kp%cells_R_of_k_mesh, 2)
      ALLOCATE (needed(nkp))
      needed(:) = bs_env%ri_rs_kp%local_index_of_q > 0
      CALL mesh_points_in_exchange_order(needed, para_env%num_pe, 0, needed_q, q_counts)
      n_q_needed = SIZE(needed_q)
      CPASSERT(q_counts(para_env%mepos) == n_q_local)
      ! R(q), Z A of one τ, K(q) and Φ_PQ(q); W_PQ_tau and Z_lP_q are already counted in the
      ! available memory.
      fixed_bytes = complex_bytes*REAL(n_grid, dp)*REAL(n_RI, dp)*REAL(2*n_q_local, dp) + &
                    2.0_dp*real_bytes*REAL(n_RI, dp)**2*REAL(n_q_local, dp)
      n_ll_batches = rpa_derivative_ll_batches(bs_env, fixed_bytes, 'dE_c/dZ_lP(q)')
      IF (.NOT. ALLOCATED(chi_z_adjoint)) ALLOCATE (chi_z_adjoint(n_grid, n_RI, n_q_local), SOURCE=z_zero)
      ALLOCATE (z_interaction(n_grid, n_RI, n_q_local), interaction(n_RI, n_RI))
      ALLOCATE (greens_function_norms(n_cells, 2), cell_active(n_cells))
      ! E^EXX = (1/N_k) Σ_q Tr[K(q) Φ_PQ(q)], Φ_PQ = Zᴴ Φ Z with Φ_ll'(R) = -(s/2) D_ll'(R)²,
      ! D = G^occ(iτ = 0): R += Φ Z K, and dE^EXX/dK = Φ_PQ/N_k is added to gamma_K
      CALL coulomb_matrix_from_K_q(bs_env%ri_rs_kp, coulomb_interaction_q)

      CALL start_time_loop_progress(bs_env, 'dE_c/dZ_lP(q)', 'k points of G and q points of χ', 1, &
                                    para_env%num_pe, &
                                    INT(n_ll_batches*bs_env%n_spin, int_8)* &
                                    INT(bs_env%num_time_freq_points*(2*nkp + n_q_needed) + nkp + &
                                        n_q_needed, int_8))
      DO i_t = 1, bs_env%num_time_freq_points
         DO iq_local = 1, n_q_local
            CALL hermitian_columns_from_real(gwkp_env%W_PQ_tau(iq_local)%values(:, :, i_t), 1, &
                                             n_RI, interaction)
            CALL zgemm('N', 'N', n_grid, n_RI, n_RI, z_one, &
                       bs_env%ri_rs_kp%Z_lP_q(:, :, iq_local), n_grid, interaction, n_RI, &
                       z_zero, z_interaction(:, :, iq_local), n_grid)
         END DO
         ! R is a sum over the (r_l, r_l'): each batch of grid columns adds its (r_l, r_l').
         DO i_batch = 1, n_ll_batches
            CALL X_ll_fft_create(bs_env%ri_rs_kp, i_batch, n_ll_batches, para_env, fft_work, &
                                 .FALSE., needed_q, forward_on_q_mesh=.TRUE.)
            CALL G_ll_minus_k_from_conjugate_G_ll_k(fft_work, gwkp_env%eigenvalues_G(:, :, 1), &
                                                    band_weights_follow_eigenvalues(bs_env))
            ALLOCATE (G_grid_k(fft_work%n_ll, 1, nkp), chi_grid_q(fft_work%n_ll, 1, n_q_needed))
            DO ispin = 1, bs_env%n_spin
               ! χ_ll'(q,iτ) on the cells of compute_chi
               CALL compute_G_ll_k_tau(bs_env, gwkp_env%psi_lm_k(:, :, :, ispin), para_env, i_t, &
                                       ispin, &
                                       .TRUE., fft_work, G_grid_k)
               CALL X_ll_k_to_cells(G_grid_k, fft_work, norm_squared=greens_function_norms(:, 1))
               CALL compute_G_ll_k_tau(bs_env, gwkp_env%psi_lm_k(:, :, :, ispin), para_env, i_t, &
                                       ispin, &
                                       .FALSE., fft_work, G_grid_k)
               CALL X_ll_k_to_cells(G_grid_k, fft_work, norm_squared=greens_function_norms(:, 2), &
                                    product_scale=bs_env%spin_degeneracy)
               CALL para_env%sum(greens_function_norms)
               greens_function_norms(:, :) = greens_function_norms/fft_work%fraction_of_all_ll
               cell_active(:) = .NOT. (SQRT(greens_function_norms(:, 1))/REAL(bs_env%n_atom, dp)**2 < &
                                       bs_env%eps_filter) .AND. &
                                .NOT. (SQRT(greens_function_norms(:, 2))/REAL(bs_env%n_atom, dp)**2 < &
                                       bs_env%eps_filter)
               CALL X_ll_fft_execute(fft_work, chi_grid_q, cell_active, &
                                     'RPA χ Z A: product G^occ G^emp of a time point')
               CALL add_ll_matrices_times_vectors(chi_grid_q, para_env, fft_work, &
                                                  q_counts, z_interaction, &
                                                  chi_z_adjoint)
               CALL count_time_loop_k_points(bs_env, INT(n_q_needed, int_8))
            END DO
            CALL X_ll_fft_release(fft_work)
            DEALLOCATE (G_grid_k, chi_grid_q)
         END DO
      END DO
      ! After the time loop, reuse Z A for the sum of Φ Z over the spins and batches.
      z_interaction(:, :, :) = z_zero
      DO i_batch = 1, n_ll_batches
         CALL X_ll_fft_create(bs_env%ri_rs_kp, i_batch, n_ll_batches, para_env, fft_work, &
                              .FALSE., needed_q, forward_on_q_mesh=.TRUE.)
         CALL G_ll_minus_k_from_conjugate_G_ll_k(fft_work, gwkp_env%eigenvalues_G(:, :, 1), &
                                                 band_weights_follow_eigenvalues(bs_env))
         ALLOCATE (G_grid_k(fft_work%n_ll, 1, nkp), chi_grid_q(fft_work%n_ll, 1, n_q_needed))
         DO ispin = 1, bs_env%n_spin
            CALL compute_G_ll_k_tau(bs_env, psi_exchange(:, :, :, ispin), para_env, 0, &
                                    ispin, .TRUE., fft_work, G_grid_k, &
                                    with_frozen_core_bands=.TRUE.)
            CALL X_ll_k_to_cells(G_grid_k, fft_work, square_scale=-0.5_dp*bs_env%spin_degeneracy)
            CALL accumulate_exchange_phi_z(bs_env%ri_rs_kp, fft_work, q_counts, chi_grid_q, z_interaction)
            CALL count_time_loop_k_points(bs_env, INT(n_q_needed, int_8))
         END DO
         CALL X_ll_fft_release(fft_work)
         DEALLOCATE (G_grid_k, chi_grid_q)
      END DO
      CALL finish_exchange_derivatives(bs_env%ri_rs_kp, coulomb_interaction_q, 1.0_dp, &
                                       z_interaction, exchange_chi_q, chi_z_adjoint)
      gwkp_env%k_points_total = 0
      ! E^EXX = (1/N_k) Σ_q Tr[K(q) Φ_PQ(q)] without the correction of the 1/q² singularity
      CALL exchange_energy_and_derivative_from_Phi_PQ(bs_env%ri_rs_kp, coulomb_interaction_q, &
                                                      exchange_chi_q, &
                                                      gwkp_env%e_exx_from_exchange_adjoint, &
                                                      gwkp_env%gamma_K)

      DEALLOCATE (needed, needed_q, q_counts, greens_function_norms, cell_active, &
                  coulomb_interaction_q, exchange_chi_q, z_interaction, interaction)
      ! dE_c/dχ_PQ(q,iτ) and ψ_nk(r_l) are last used here
      DEALLOCATE (gwkp_env%W_PQ_tau, gwkp_env%psi_lm_k)
      IF (ALLOCATED(gwkp_env%psi_valence_rows_lm_k)) DEALLOCATE (gwkp_env%psi_valence_rows_lm_k)
      ! Finite temperature: 2 Re(aᴴ dŶ), Ŷ = Z(0)ᴴ ρ, of add_density_f_one_minus_f_derivative at
      ! fixed ρ is (1/N_k) 2 Re Σ_lP R_lP(0)* dZ_lP(0) with R(0) = N_k ρ aᴴ
      IF (ALLOCATED(gwkp_env%dE_c_d_fitted_density)) THEN
         iq_zero = bs_env%ri_rs_kp%iq_zero
         IF (MODULO(iq_zero, para_env%num_pe) == para_env%mepos) THEN
            CALL zgerc(n_grid, n_RI, CMPLX(REAL(nkp, dp), 0.0_dp, dp), &
                       CMPLX(gwkp_env%density_f_one_minus_f, 0.0_dp, dp), 1, &
                       gwkp_env%dE_c_d_fitted_density, 1, &
                       chi_z_adjoint(:, :, bs_env%ri_rs_kp%local_index_of_q(iq_zero)), n_grid)
         END IF
         DEALLOCATE (gwkp_env%density_f_one_minus_f, gwkp_env%dE_c_d_fitted_density)
      END IF
      ! Slab or wire: R(0) = N_k |c| a* v0ᴴ of Λ W (chi_adjoint_to_time), on the ranks that hold it
      IF (ALLOCATED(gwkp_env%exchange_singular_ri_adjoint)) THEN
         iq_zero = bs_env%ri_rs_kp%iq_zero
         CALL zgerc(n_grid, n_RI, z_one, CONJG(gwkp_env%exchange_singular_charge_adjoint), 1, &
                    gwkp_env%exchange_singular_ri_adjoint, 1, &
                    chi_z_adjoint(:, :, bs_env%ri_rs_kp%local_index_of_q(iq_zero)), n_grid)
         DEALLOCATE (gwkp_env%exchange_singular_ri_adjoint)
      END IF
      IF (ALLOCATED(gwkp_env%exchange_singular_charge_adjoint)) THEN
         DEALLOCATE (gwkp_env%exchange_singular_charge_adjoint)
      END IF

      CALL timestop(handle)

   END SUBROUTINE compute_chi_z_adjoint

! **************************************************************************************************
!> \brief Divided differences g_pq = (g_p - g_q)/(ε_p - ε_q) and (εg)_pq of a function g(ε) of the
!>        orbital energies; for ε_p = ε_q the derivatives dg/dε and g + ε dg/dε.
!> \param eps ε_n, indexed (n)
!> \param values g_n, indexed (n)
!> \param derivatives dg/dε at ε_n, indexed (n)
!> \param divided g_pq, indexed (p, q)
!> \param divided_energy (εg)_pq, indexed (p, q)
! **************************************************************************************************
   PURE SUBROUTINE divided_differences(eps, values, derivatives, divided, divided_energy)
      REAL(KIND=dp), INTENT(IN)                          :: eps(:), values(:), derivatives(:)
      REAL(KIND=dp), INTENT(OUT)                         :: divided(:, :), divided_energy(:, :)

      INTEGER                                            :: p, q

      DO q = 1, SIZE(eps)
         DO p = 1, SIZE(eps)
            IF (ABS(eps(p) - eps(q)) < 1.0E-10_dp) THEN
               divided(p, q) = 0.5_dp*(derivatives(p) + derivatives(q))
               divided_energy(p, q) = 0.5_dp*(values(p) + eps(p)*derivatives(p) + values(q) + &
                                              eps(q)*derivatives(q))
            ELSE
               divided(p, q) = (values(p) - values(q))/(eps(p) - eps(q))
               divided_energy(p, q) = (eps(p)*values(p) - eps(q)*values(q))/(eps(p) - eps(q))
            END IF
         END DO
      END DO

   END SUBROUTINE divided_differences

! **************************************************************************************************
!> \brief Adjoints of the RI metric M(q) and the Coulomb matrix V(q) of the owned q:
!>        dE_c = (1/N_k) Σ_q Tr[Γ^M(q) dM(q) + Γ^V(q) dV_rec(q)]
!>        at fixed Z_lP(q) and χ_ll'(q,iτ), where V = M + V_rec (Ewald). With Γ_K = dE_c/dK
!>        (gamma_K) for K = M^+ V M^+,
!>
!>          Γ^V = M^+ Γ_K M^+,
!>          Γ^M = F[V M^+ Γ_K + Γ_K M^+ V] + Γ^V + Γ^e,
!>
!>        where F is the derivative of the regularized inverse M^+ (Daleckii-Krein formula of
!>        regularized_metric_inverse_adjoint) and Γ^e (gamma_metric) the direct dependence of the
!>        charge-neutralisation vectors e(q), X(q) on M(q). All products are formed in the
!>        eigenbasis of M(q), where M^+ scales rows and columns with f(λ), and Γ^M, Γ^V are rotated
!>        to the RI basis at
!>        the end. Releases the stored eigenvectors and eigenvalues of M(q), the Coulomb and
!>        neutralisation data.
!> \param bs_env cell, q mesh, regularization of M and para_env that owns the q points
!> \param gwkp_env gamma_K, gamma_metric, eigenvectors and eigenvalues of M(q), Uᴴ V(q) U; released
!>        here
!> \param gamma_M Γ^M_PQ(q), indexed
!>        (P, Q, solved q owned by this rank, MOD(q,P), in the order of bs_env%ri_rs_kp%local_index_of_q)
!> \param gamma_V Γ^V(q), same layout
!> \param dE_dR dE/dR_A, indexed (Cartesian direction, atom); receives the derivative of the
!>        Bloch phases exp(i q.τ_A) of the charge-neutralisation vectors, (1/N_k)
!>        leak_bloch_phase_gradient of accumulate_metric_coulomb_adjoint in Cartesian coordinates.
!>        These phases do not change under a strain of the cell.
! **************************************************************************************************
   SUBROUTINE metric_coulomb_adjoint(bs_env, gwkp_env, gamma_M, gamma_V, dE_dR)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT)                     :: gwkp_env
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(OUT)         :: gamma_M(:, :, :), gamma_V(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'metric_coulomb_adjoint'

      INTEGER                                            :: handle, iq_local
      REAL(KIND=dp)                                      :: scale

      CALL timeset(routineN, handle)

      CALL metric_and_coulomb_adjoints(bs_env%ri_rs_kp, gwkp_env%gamma_K, gamma_M, gamma_V)
      gamma_M(:, :, :) = gamma_M + gwkp_env%gamma_metric
      ! (dE_c/dμ) dμ of add_coulomb_zero_shift_to_metric_adjoint, V = M + V_rec
      IF (ALLOCATED(bs_env%ri_rs_kp%coulomb_zero_inverse_charge)) THEN
         iq_local = bs_env%ri_rs_kp%local_index_of_q(bs_env%ri_rs_kp%iq_zero)
         scale = -0.5_dp*bs_env%ri_rs_kp%coulomb_zero_weight**2*gwkp_env%dE_c_d_coulomb_zero_shift
         ASSOCIATE (y => bs_env%ri_rs_kp%coulomb_zero_inverse_charge, n_RI => bs_env%n_RI)
            CALL zgerc(n_RI, n_RI, CMPLX(scale, 0.0_dp, dp), y, 1, y, 1, gamma_V(:, :, iq_local), n_RI)
            CALL zgerc(n_RI, n_RI, CMPLX(scale, 0.0_dp, dp), y, 1, y, 1, gamma_M(:, :, iq_local), n_RI)
         END ASSOCIATE
         DEALLOCATE (bs_env%ri_rs_kp%coulomb_zero_inverse_charge)
      END IF
      CALL bs_env%para_env%sum(gwkp_env%leak_bloch_phase_gradient)
      dE_dR(:, :) = dE_dR + MATMUL(TRANSPOSE(inv_3x3(bs_env%hmat)), &
                                   gwkp_env%leak_bloch_phase_gradient)/ &
                    REAL(bs_env%nkp_scf_desymm, dp)
      DEALLOCATE (bs_env%ri_rs_kp%metric_vectors, &
                  bs_env%ri_rs_kp%metric_eigenvalues, bs_env%ri_rs_kp%coulomb_in_metric_eigenbasis_q, gwkp_env%gamma_K, &
                  gwkp_env%gamma_metric, gwkp_env%leak_charge_direction, gwkp_env%leak_x_zero, &
                  gwkp_env%leak_bloch_phases, gwkp_env%leak_bloch_phase_gradient, &
                  gwkp_env%ri_function_atom)

      CALL timestop(handle)

   END SUBROUTINE metric_coulomb_adjoint

! **************************************************************************************************
!> \brief Slab or wire: E^EXX contains Λ W with the weight W of its 1/|q| or ln|q| term
!>        (add_exchange_singular_weight) and
!>
!>          Λ = c [⟨F⟩_BZ - S/N_q]
!>
!>        with c, ⟨F⟩_BZ, S of exchange_singular_mesh_sum. Stores W, Λ and Λ ∂W/∂q_l.
!> \param bs_env k mesh, cell, spin degeneracy, occupations
!> \param gwkp_env ψ_nk(r_l) and the fitted charges q_l
! **************************************************************************************************
   SUBROUTINE exchange_singular_weight_and_charge_derivative(bs_env, gwkp_env)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT)                     :: gwkp_env

      INTEGER                                            :: ispin, nkp, nkp_local
      INTEGER, ALLOCATABLE                               :: k_counts(:), k_order(:)
      LOGICAL                                            :: gamma_on_mesh
      LOGICAL, ALLOCATABLE                               :: all_k(:)
      REAL(KIND=dp)                                      :: alpha, bz_average, coupling, mesh_sum
      REAL(KIND=dp), ALLOCATABLE                         :: occupations(:, :)

      nkp = bs_env%nkp_scf_desymm
      ALLOCATE (all_k(nkp), SOURCE=.TRUE.)
      CALL mesh_points_in_exchange_order(all_k, bs_env%para_env%num_pe, 1, k_order, k_counts)
      nkp_local = k_counts(bs_env%para_env%mepos)
      ALLOCATE (occupations(bs_env%n_ao, nkp_local))
      ALLOCATE (gwkp_env%exchange_singular_charge_adjoint(bs_env%ri_rs%n_grid_points), SOURCE=z_zero)
      gwkp_env%exchange_singular_weight = 0.0_dp
      DO ispin = 1, bs_env%n_spin
         CALL band_weights_of_greens_function(bs_env, bs_env%para_env, ispin, 0, .TRUE., &
                                              occupations)
         CALL add_exchange_singular_weight(gwkp_env%psi_lm_k(:, :, 1:nkp_local, ispin), occupations, &
                                           gwkp_env%fitted_grid_charges, &
                                           bs_env%spin_degeneracy/REAL(nkp, dp), &
                                           gwkp_env%exchange_singular_weight, &
                                           gwkp_env%exchange_singular_charge_adjoint)
      END DO
      CALL bs_env%para_env%sum(gwkp_env%exchange_singular_weight)
      CALL bs_env%para_env%sum(gwkp_env%exchange_singular_charge_adjoint)
      CALL exchange_singular_mesh_sum(bs_env%hmat, bs_env%periodic, &
                                      bs_env%kpoints_chi_eps_W%xkp(1:3, 1:nkp), coupling, &
                                      bz_average, alpha, mesh_sum, gamma_on_mesh)
      gwkp_env%exchange_singular_prefactor = coupling*(bz_average - mesh_sum/REAL(nkp, dp))
      gwkp_env%exchange_singular_charge_adjoint(:) = gwkp_env%exchange_singular_prefactor* &
                                                     gwkp_env%exchange_singular_charge_adjoint
      DEALLOCATE (all_k, k_order, k_counts, occupations)

   END SUBROUTINE exchange_singular_weight_and_charge_derivative

! **************************************************************************************************
!> \brief Turn A(q,iω_j) = dE_c/dχ'(q,iω_j) of the solved q into dE_c/dχ(q,iτ_t).
!> χ' is the neutralised χ of compute_W0, χ'(q) = χ(q) - L0 e(q)e(q)ᴴ with L0 = v0ᴴ χ(0) v0, so that
!> χ(0) receives in addition β v0 v0ᴴ, β = -Σ_q e(q)ᴴ A(q) e(q), where the q sum runs over the whole
!> mesh and -q contributes the same as q. Then
!> dE_c/dχ(q,iτ_t) = Σ_j c_jt dE_c/dχ(q,iω_j) with the cosine weights c_jt of χ(iτ) -> χ(iω).
!> The adjoint of χ(0) is added to A(0).
!> At finite temperature, the terms n = m of compute_charge_leak_q0 change L0_j through Ŷ = Z(0)ᴴ ρ
!> and N. With dE_c = (1/N_k) Σ_j β_j dL0_j (A without 1/N_k) this gives
!>
!>   dE_c = 2 Re(aᴴ dŶ) + b dN,   a = -(t/N_k) Σ_j S_j β_j v0,   b = (t²/N_k) Σ_j S_j β_j,
!>
!> S_j = Σ_t c_jt, stored as dE_c_d_fitted_density (a) and dE_c_d_sum_f_one_minus_f (b).
!> \param bs_env q mesh, cosine weights c_jt of the time-frequency grid, regularization of M
!> \param gwkp_env W_PQ_tau: A(q,iω_j) of the solved owned q on input, dE_c/dχ(q,iτ_t) on output;
!>        e(q) (leak_e) is released
! **************************************************************************************************
   SUBROUTINE chi_adjoint_to_time(bs_env, gwkp_env)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT)                     :: gwkp_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'chi_adjoint_to_time'

      COMPLEX(KIND=dp), ALLOCATABLE                      :: A(:, :), adjoint_inverse(:, :), &
                                                            adjoint_metric(:, :), c(:), w(:), x0(:)
      INTEGER                                            :: handle, ikp, ikp_local, iq_zero, j_w, &
                                                            n_RI, n_w, nkp, num_pe
      REAL(KIND=dp)                                      :: beta_times_cosine_weights, multiplicity, &
                                                            scale
      REAL(KIND=dp), ALLOCATABLE                         :: beta(:)

      CALL timeset(routineN, handle)

      n_RI = bs_env%n_RI
      n_w = bs_env%num_time_freq_points
      nkp = bs_env%nkp_scf_desymm
      num_pe = bs_env%para_env%num_pe
      iq_zero = bs_env%ri_rs_kp%iq_zero

      CALL add_coulomb_zero_shift_to_metric_adjoint(bs_env, gwkp_env)

      ! with core functions, χ is not neutralised (compute_W0)
      IF (ALLOCATED(bs_env%valence_aos)) THEN
         CALL cosine_transform_of_owned_q(bs_env, gwkp_env)
         DEALLOCATE (gwkp_env%leak_charge_coefficients, gwkp_env%leak_e, &
                     bs_env%ri_rs_kp%metric_zero_vectors, bs_env%ri_rs_kp%metric_zero_eigenvalues)
         CALL timestop(handle)
         RETURN
      END IF

      ALLOCATE (A(n_RI, n_RI))
      ALLOCATE (beta(n_w), SOURCE=0.0_dp)
      DO ikp = 1, nkp
         IF (MODULO(ikp, num_pe) /= bs_env%para_env%mepos .OR. bs_env%ri_rs_kp%local_index_of_q(ikp) == 0) CYCLE
         ikp_local = bs_env%ri_rs_kp%local_index_of_q(ikp)
         multiplicity = MERGE(1.0_dp, 2.0_dp, bs_env%ri_rs_kp%index_of_minus_q(ikp) == ikp)
         DO j_w = 1, n_w
            CALL hermitian_columns_from_real(gwkp_env%W_PQ_tau(ikp_local)%values(:, :, j_w), 1, &
                                             n_RI, A)
            ASSOCIATE (e => gwkp_env%leak_e(:, ikp_local))
               beta(j_w) = beta(j_w) - multiplicity*REAL(DOT_PRODUCT(e, MATMUL(A, e)), dp)
            END ASSOCIATE
         END DO
      END DO
      CALL bs_env%para_env%sum(beta)

      ! The adjoints of χ(0) and of M(0) on the owner of q = 0
      IF (MODULO(iq_zero, num_pe) == bs_env%para_env%mepos) THEN
         ! M(0) enters through v0 = M(0)⁻¹ c in L0: Tr[G d(M(0)⁻¹)] with
         ! G = Σ_j β (c X0ᴴ + X0 cᴴ), X0 = χ(0) v0. G is formed from the vectors in the eigenbasis
         ! of M(0) = U λ Uᴴ.
         ALLOCATE (adjoint_inverse(n_RI, n_RI), adjoint_metric(n_RI, n_RI), SOURCE=z_zero)
         ALLOCATE (c(n_RI), x0(n_RI))
         ASSOCIATE (U => bs_env%ri_rs_kp%metric_zero_vectors, lambda => bs_env%ri_rs_kp%metric_zero_eigenvalues)
            c(:) = MATMUL(CONJG(TRANSPOSE(U)), gwkp_env%leak_charge_direction)
            ! Σ_j β_j X0(iω_j)
            x0(:) = MATMUL(CONJG(TRANSPOSE(U)), MATMUL(gwkp_env%leak_x_zero, beta))
            CALL zgerc(n_RI, n_RI, z_one, c, 1, x0, 1, adjoint_inverse, n_RI)
            CALL zgerc(n_RI, n_RI, z_one, x0, 1, c, 1, adjoint_inverse, n_RI)
            IF (ALLOCATED(gwkp_env%exchange_singular_charge_adjoint)) THEN
               ! Slab or wire: E^EXX ∋ Λ W(q) with q = Z(0) M(0)⁻¹ c, dE = 2 Re Σ_l a_l dq_l,
               ! a = Λ ∂W/∂q: G += N_k |c| (ĉ wᴴ + w ĉᴴ) with w = Z(0)ᴴ a*, and the derivative
               ! through Z(0), R(0) = N_k |c| a* v0ᴴ, in compute_chi_z_adjoint
               ALLOCATE (w(n_RI))
               w(:) = MATMUL(CONJG(TRANSPOSE(bs_env%ri_rs_kp%Z_lP_zero(:, 2:, 1))), &
                             CONJG(gwkp_env%exchange_singular_charge_adjoint))
               w(:) = MATMUL(CONJG(TRANSPOSE(U)), w)
               scale = REAL(nkp, dp)*gwkp_env%fitted_charge_norm
               CALL zgerc(n_RI, n_RI, CMPLX(scale, 0.0_dp, dp), c, 1, w, 1, adjoint_inverse, n_RI)
               CALL zgerc(n_RI, n_RI, CMPLX(scale, 0.0_dp, dp), w, 1, c, 1, adjoint_inverse, n_RI)
               DEALLOCATE (w)
               ALLOCATE (gwkp_env%exchange_singular_ri_adjoint, SOURCE=scale*gwkp_env%leak_charge_coefficients)
            END IF
            CALL regularized_metric_inverse_adjoint(lambda, bs_env%regularization_RI, &
                                                    adjoint_inverse, adjoint_metric)
            adjoint_inverse(:, :) = adjoint_metric
            CALL similarity_transform(U, .FALSE., adjoint_inverse, adjoint_metric)
         END ASSOCIATE
         ikp_local = bs_env%ri_rs_kp%local_index_of_q(iq_zero)
         gwkp_env%gamma_metric(:, :, ikp_local) = gwkp_env%gamma_metric(:, :, ikp_local) + &
                                                  adjoint_metric
         DO j_w = 1, n_w
            A(:, :) = z_zero
            ASSOCIATE (v0 => gwkp_env%leak_charge_coefficients)
               CALL zgerc(n_RI, n_RI, CMPLX(beta(j_w), 0.0_dp, dp), v0, 1, v0, 1, A, n_RI)
            END ASSOCIATE
            CALL add_hermitian_columns_to_real(A, 1, n_RI, &
                                               gwkp_env%W_PQ_tau(ikp_local)%values(:, :, j_w))
         END DO
         DEALLOCATE (adjoint_metric)
         DEALLOCATE (adjoint_inverse, c, x0)
      END IF

      CALL cosine_transform_of_owned_q(bs_env, gwkp_env)

      IF (ALLOCATED(gwkp_env%density_f_one_minus_f)) THEN
         ! Σ_j S_j β_j/N_k with S_j = Σ_t c_jt of compute_charge_leak_q0
         beta_times_cosine_weights = SUM(MATMUL(beta, bs_env%time_frequency_grid% &
                                                cosine_time_to_frequency))/REAL(nkp, dp)
         ALLOCATE (gwkp_env%dE_c_d_fitted_density(n_RI))
         gwkp_env%dE_c_d_fitted_density(:) = -gwkp_env%exact_ll_charge*beta_times_cosine_weights* &
                                             gwkp_env%leak_charge_coefficients
         gwkp_env%dE_c_d_sum_f_one_minus_f = gwkp_env%exact_ll_charge**2*beta_times_cosine_weights
      END IF

      DEALLOCATE (A, beta, gwkp_env%leak_charge_coefficients, &
                  gwkp_env%leak_e, bs_env%ri_rs_kp%metric_zero_vectors, &
                  bs_env%ri_rs_kp%metric_zero_eigenvalues)

      CALL timestop(handle)

   END SUBROUTINE chi_adjoint_to_time

! **************************************************************************************************
!> \brief Slab or wire with q = 0 on the mesh: E_c contains V(0) + μ ĉ ĉᴴ instead of V(0), ĉ = c/|c|,
!>        μ = -2/(ĉᴴ V(0)⁻¹ ĉ) (split_indefinite_coulomb_zero). With Γ_K = dE_c/dK at q = 0 and
!>        v0 = M(0)⁺ ĉ, the term μ v0 v0ᴴ of K(0) gives
!>
!>          dE_c = 2 μ Re[(Γ_K v0)ᴴ dM(0)⁺ ĉ] + (v0ᴴ Γ_K v0) dμ,   dμ = -(μ²/2) yᴴ dV(0) y,
!>
!>        y = V(0)⁻¹ ĉ. V(0)⁻¹ leaves out the smallest eigenvalues of V(0); the change of their
!>        eigenvectors is not in dμ (less than 1.0E-6 Ha/bohr in the forces of polyacetylene).
!>        Adds the first term to gamma_metric and stores v0ᴴ Γ_K v0 for metric_coulomb_adjoint.
!> \param bs_env eigenvectors and eigenvalues of M(0), weight -μ
!> \param gwkp_env gamma_K of E_c; gamma_metric and dE_c_d_coulomb_zero_shift are updated
! **************************************************************************************************
   SUBROUTINE add_coulomb_zero_shift_to_metric_adjoint(bs_env, gwkp_env)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT)                     :: gwkp_env

      COMPLEX(KIND=dp), ALLOCATABLE                      :: adjoint_inverse(:, :), &
                                                            adjoint_metric(:, :), c(:), &
                                                            gamma_v0(:), v0(:)
      INTEGER                                            :: iq_local, n_RI
      REAL(KIND=dp)                                      :: mu

      IF (.NOT. ALLOCATED(bs_env%ri_rs_kp%coulomb_zero_inverse_charge)) RETURN
      iq_local = bs_env%ri_rs_kp%local_index_of_q(bs_env%ri_rs_kp%iq_zero)
      n_RI = bs_env%n_RI
      mu = -bs_env%ri_rs_kp%coulomb_zero_weight
      ALLOCATE (adjoint_inverse(n_RI, n_RI), adjoint_metric(n_RI, n_RI), SOURCE=z_zero)
      ALLOCATE (c(n_RI), gamma_v0(n_RI), v0(n_RI))
      ! all vectors and matrices in the eigenbasis of M(0)
      ASSOCIATE (U => bs_env%ri_rs_kp%metric_vectors(:, :, iq_local), &
                 lambda => bs_env%ri_rs_kp%metric_eigenvalues(:, iq_local))
         c(:) = MATMUL(CONJG(TRANSPOSE(U)), gwkp_env%leak_charge_direction)
         v0(:) = regularized_inverse_eigenvalues(lambda, bs_env%regularization_RI)*c
         gamma_v0(:) = MATMUL(gwkp_env%gamma_K(:, :, iq_local), v0)
         gwkp_env%dE_c_d_coulomb_zero_shift = REAL(DOT_PRODUCT(v0, gamma_v0), dp)
         CALL zgerc(n_RI, n_RI, CMPLX(mu, 0.0_dp, dp), c, 1, gamma_v0, 1, adjoint_inverse, n_RI)
         CALL zgerc(n_RI, n_RI, CMPLX(mu, 0.0_dp, dp), gamma_v0, 1, c, 1, adjoint_inverse, n_RI)
         CALL regularized_metric_inverse_adjoint(lambda, bs_env%regularization_RI, &
                                                 adjoint_inverse, adjoint_metric)
         CALL similarity_transform(U, .FALSE., adjoint_metric, adjoint_inverse)
      END ASSOCIATE
      gwkp_env%gamma_metric(:, :, iq_local) = gwkp_env%gamma_metric(:, :, iq_local) + adjoint_inverse

   END SUBROUTINE add_coulomb_zero_shift_to_metric_adjoint

! **************************************************************************************************
!> \brief dE_c/dχ_PQ(q,iτ_t) = Σ_j c_jt dE_c/dχ_PQ(q,iω_j) for the q points of this rank
!> \param bs_env time-frequency grid, q points of this rank
!> \param gwkp_env W_PQ_tau: dE_c/dχ(q,iω) on entry, dE_c/dχ(q,iτ) on return
! **************************************************************************************************
   SUBROUTINE cosine_transform_of_owned_q(bs_env, gwkp_env)
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      TYPE(gwkp_type), INTENT(INOUT)                     :: gwkp_env

      INTEGER                                            :: ikp, num_pe

      num_pe = bs_env%para_env%num_pe
      DO ikp = 1, bs_env%nkp_scf_desymm
         IF (MODULO(ikp, num_pe) /= bs_env%para_env%mepos .OR. bs_env%ri_rs_kp%local_index_of_q(ikp) == 0) CYCLE
         CALL cosine_transform_ri_q(gwkp_env%W_PQ_tau(bs_env%ri_rs_kp%local_index_of_q(ikp)), &
                                    TRANSPOSE(bs_env%time_frequency_grid%cosine_time_to_frequency))
      END DO

   END SUBROUTINE cosine_transform_of_owned_q

! **************************************************************************************************
!> \brief Forces and stress of E_c^RPA from the fit of the orbitals by the diffuse parts v_μ of the
!>        AO functions (project_mo_coeff_onto_valence_basis),
!>
!>          C̃(k) = f(Sᵛᵛ(k)) b(k),   b(k) = Sᵛᵠ(k) C(k),
!>
!>        with f(s) = 1/s for the eigenvalues s >= eps_pseudo_inverse of Sᵛᵛ(k) and f(s) = 0 for
!>        the others. At fixed C(k), with Sᵛᵛ(k) = U diag(s) U† and D(k) = ∂E_c/∂C̃(k)*,
!>
!>          dE_c = 2 Re Σ_k Tr[D† f(Sᵛᵛ) dSᵛᵠ C] + 2 Re Σ_k Tr[dSᵛᵛ U (L ∘ U† b D† U) U†],
!>
!>          L_ij = [f(s_i) - f(s_j)]/(s_i - s_j):   -f(s_i) f(s_j) for two kept eigenvalues,
!>                 f(s_i)/(s_i - s_j) for a kept s_i and a discarded s_j, 0 for two discarded ones
!>
!>        (Daleckii-Krein). The response of C(k) enters through Θ and Θ̃, because C̃ is linear in C.
!> \param qs_env Quickstep environment: atoms, cell and distribution of the atom pairs
!> \param bs_env C(k), b(k), Sᵛᵛ(k), basis sets of the ϕ_μ and v_μ, para_env that owns the k points
!> \param projection_gradient D_μn(k)* of compute_rpa_theta, released here
!> \param dE_dR dE/dR_A, added
!> \param virial -dE/dε, added
! **************************************************************************************************
   SUBROUTINE forces_stress_from_valence_projection(qs_env, bs_env, projection_gradient, dE_dR, &
                                                    virial)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(post_scf_bandstructure_type), POINTER         :: bs_env
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(INOUT) :: projection_gradient(:, :, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_valence_projection'

      COMPLEX(KIND=dp), ALLOCATABLE :: adjoint_vphi(:, :, :), adjoint_vv(:, :, :), &
         coeff(:, :, :, :), eigenvectors(:, :), gradient_eig(:, :), gradient_times_coeff(:, :), &
         mo_overlap(:, :, :, :), mo_overlap_eig(:, :), overlap_times_gradient(:, :), &
         overlap_vv(:, :, :, :), work(:, :)
      INTEGER                                            :: handle, i, ikp, ikp_local, ispin, j, &
                                                            n_ao, n_val, nkp, nkp_local
      REAL(KIND=dp)                                      :: divided_difference
      REAL(KIND=dp), ALLOCATABLE                         :: eigenvalues(:), inverse(:)

      CALL timeset(routineN, handle)

      n_ao = bs_env%n_ao
      n_val = SIZE(bs_env%valence_aos)
      nkp = bs_env%nkp_scf_desymm
      CALL mo_coefficients_of_rank(bs_env%para_env, bs_env%cfm_mo_coeff_kp(1:nkp, :), coeff)
      CALL mo_coefficients_of_rank(bs_env%para_env, bs_env%cfm_mo_overlap_valence_kp, mo_overlap)
      CALL mo_coefficients_of_rank(bs_env%para_env, RESHAPE(bs_env%cfm_s_valence_kp, [nkp, 1]), &
                                   overlap_vv)
      nkp_local = SIZE(coeff, 3)
      ALLOCATE (adjoint_vphi(n_val, n_ao, nkp_local), adjoint_vv(n_val, n_val, nkp_local))
      ALLOCATE (eigenvalues(n_val), inverse(n_val), eigenvectors(n_val, n_val), &
                gradient_eig(n_val, n_ao), mo_overlap_eig(n_val, n_ao), &
                gradient_times_coeff(n_val, n_ao), overlap_times_gradient(n_val, n_val), &
                work(n_val, n_val))
      DO ikp_local = 1, nkp_local
         CALL diag_complex(overlap_vv(:, :, ikp_local, 1), eigenvectors, eigenvalues)
         inverse(:) = 0.0_dp
         WHERE (eigenvalues >= eps_pseudo_inverse) inverse = 1.0_dp/eigenvalues
         gradient_times_coeff(:, :) = z_zero
         overlap_times_gradient(:, :) = z_zero
         DO ispin = 1, bs_env%n_spin
            ! (U† D)* and U† b
            CALL zgemm('T', 'N', n_val, n_ao, n_val, z_one, eigenvectors, n_val, &
                       projection_gradient(:, :, ikp_local, ispin), n_val, z_zero, &
                       gradient_eig, n_val)
            CALL zgemm('C', 'N', n_val, n_ao, n_val, z_one, eigenvectors, n_val, &
                       mo_overlap(:, :, ikp_local, ispin), n_val, z_zero, mo_overlap_eig, n_val)
            CALL zgemm('N', 'T', n_val, n_ao, n_ao, z_one, gradient_eig, n_val, &
                       coeff(:, :, ikp_local, ispin), n_ao, z_one, gradient_times_coeff, n_val)
            CALL zgemm('N', 'T', n_val, n_val, n_ao, z_one, mo_overlap_eig, n_val, &
                       gradient_eig, n_val, z_one, overlap_times_gradient, n_val)
         END DO
         ! Σ_n Y_μn* C_λn with Y = f(Sᵛᵛ) D
         DO i = 1, n_val
            gradient_times_coeff(i, :) = inverse(i)*gradient_times_coeff(i, :)
         END DO
         CALL zgemm('N', 'N', n_val, n_ao, n_val, z_one, CONJG(eigenvectors), n_val, &
                    gradient_times_coeff, n_val, z_zero, adjoint_vphi(:, :, ikp_local), n_val)
         ! transpose of U (L ∘ U† b D† U) U†
         DO j = 1, n_val
            DO i = 1, n_val
               divided_difference = -inverse(i)*inverse(j)
               IF (inverse(i) > 0.0_dp .NEQV. inverse(j) > 0.0_dp) THEN
                  divided_difference = (inverse(i) - inverse(j))/(eigenvalues(i) - eigenvalues(j))
               END IF
               overlap_times_gradient(i, j) = divided_difference*overlap_times_gradient(i, j)
            END DO
         END DO
         CALL zgemm('N', 'T', n_val, n_val, n_val, z_one, CONJG(eigenvectors), n_val, &
                    overlap_times_gradient, n_val, z_zero, work, n_val)
         CALL zgemm('N', 'T', n_val, n_val, n_val, z_one, work, n_val, eigenvectors, n_val, &
                    z_zero, adjoint_vv(:, :, ikp_local), n_val)
      END DO
      DEALLOCATE (coeff, mo_overlap, overlap_vv, projection_gradient)

      ASSOCIATE (xkp => bs_env%kpoints_DOS%xkp(:, [(ikp, ikp=bs_env%para_env%mepos + 1, nkp, &
                                                    bs_env%para_env%num_pe)]))
         CALL forces_stress_from_overlap(qs_env, bs_env%para_env, bs_env%basis_set_AO_valence, &
                                         bs_env%basis_set_AO, xkp, adjoint_vphi, dE_dR, virial)
         CALL forces_stress_from_overlap(qs_env, bs_env%para_env, bs_env%basis_set_AO_valence, &
                                         bs_env%basis_set_AO_valence, xkp, adjoint_vv, dE_dR, &
                                         virial)
      END ASSOCIATE
      DEALLOCATE (adjoint_vphi, adjoint_vv)

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_valence_projection

! **************************************************************************************************
!> \brief Forces and stress from the overlap matrix of two basis sets,
!>
!>          dE = 2 Re Σ_k Σ_μν P_μν(k) dS_μν(k),   S_μν(k) = Σ_R exp(2πik·R) ⟨a_μ,0|b_ν,R⟩.
!>
!>        For each cell R, P_μν(R) = 2 Re Σ_k exp(2πik·R) P_μν(k) is summed over the ranks, and each
!>        rank adds Σ_μν P_μν(R) d⟨a_μ,0|b_ν,R⟩ of its atom pairs. Designed for general use
!>        (currently used by RI_RS_RPA with core functions).
!> \param qs_env Quickstep environment: atoms, cell and distribution of the atom pairs
!> \param para_env ranks that own the k points
!> \param basis_a basis set of the a_μ, indexed by element
!> \param basis_b basis set of the b_ν, indexed by element
!> \param xkp k points of this rank in units of the reciprocal lattice vectors
!> \param overlap_adjoint P_μν(k), indexed (μ, ν, k of this rank)
!> \param dE_dR dE/dR_A, summed over the ranks and added
!> \param virial -dE/dε, summed over the ranks and added
! **************************************************************************************************
   SUBROUTINE forces_stress_from_overlap(qs_env, para_env, basis_a, basis_b, xkp, overlap_adjoint, &
                                         dE_dR, virial)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(gto_basis_set_p_type), INTENT(IN)             :: basis_a(:), basis_b(:)
      REAL(KIND=dp), INTENT(IN)                          :: xkp(:, :)
      COMPLEX(KIND=dp), INTENT(IN)                       :: overlap_adjoint(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_overlap'

      COMPLEX(KIND=dp)                                   :: phase
      INTEGER                                            :: handle, i_atom, i_image, i_task, ikp, &
                                                            iset, j_atom, jset, mu, n_a, n_atom, &
                                                            n_b, n_images, nu
      INTEGER, ALLOCATABLE                               :: first_a(:), first_b(:)
      REAL(KIND=dp)                                      :: dE_dR_a(3), r_ab(3), virial_rank(3, 3)
      REAL(KIND=dp), ALLOCATABLE                         :: adjoint_pgf(:, :), adjoint_R(:, :), &
                                                            overlap_gradient(:, :, :)
      REAL(KIND=dp)                                      :: dE_dR_rank(3, SIZE(dE_dR, 2))
      TYPE(coulomb_operator_type)                        :: identity
      TYPE(distribution_2d_type), POINTER                :: dist_2d
      TYPE(gto_basis_set_type), POINTER                  :: a, b
      TYPE(kpoint_type), POINTER                         :: image_map
      TYPE(neighbor_list_set_p_type), DIMENSION(:), &
         POINTER                                         :: pairs
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set

      CALL timeset(routineN, handle)

      CALL get_qs_env(qs_env, distribution_2d=dist_2d, particle_set=particle_set, &
                      qs_kind_set=qs_kind_set, natom=n_atom)
      ALLOCATE (first_a(n_atom), first_b(n_atom))
      CALL get_particle_set(particle_set, qs_kind_set, first_sgf=first_a, basis=basis_a)
      CALL get_particle_set(particle_set, qs_kind_set, first_sgf=first_b, basis=basis_b)

      ! all pairs (a,0), (b,R) with overlap, and the cells R
      identity%potential_type = do_potential_id
      NULLIFY (pairs, image_map)
      CALL build_2c_neighbor_lists(pairs, basis_a, basis_b, identity, "overlap", qs_env, &
                                   sym_ij=.FALSE., dist_2d=dist_2d)
      CALL kpoint_create(image_map)
      CALL kpoint_init_cell_index(image_map, pairs, para_env, n_images)

      ALLOCATE (adjoint_R(SIZE(overlap_adjoint, 1), SIZE(overlap_adjoint, 2)))
      dE_dR_rank(:, :) = 0.0_dp
      virial_rank(:, :) = 0.0_dp
      DO i_image = 1, n_images
         adjoint_R(:, :) = 0.0_dp
         DO ikp = 1, SIZE(xkp, 2)
            phase = 2.0_dp*EXP(gaussi*twopi* &
                               DOT_PRODUCT(xkp(:, ikp), &
                                           REAL(image_map%index_to_cell(:, i_image), dp)))
            adjoint_R(:, :) = adjoint_R + REAL(phase*overlap_adjoint(:, :, ikp), dp)
         END DO
         CALL para_env%sum(adjoint_R)

         !$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(DYNAMIC) REDUCTION(+: dE_dR_rank, virial_rank) &
         !$OMP SHARED(pairs, image_map, i_image, basis_a, basis_b, first_a, first_b) &
         !$OMP SHARED(adjoint_R, ncoset) &
         !$OMP PRIVATE(i_task, i_atom, j_atom, r_ab, A, b, iset, jset, n_a, n_b, mu, nu) &
         !$OMP PRIVATE(adjoint_pgf, overlap_gradient, dE_dR_a)
         DO i_task = 1, pairs(1)%nl_size
            IF (ANY(pairs(1)%nlist_task(i_task)%cell /= image_map%index_to_cell(:, i_image))) CYCLE
            i_atom = pairs(1)%nlist_task(i_task)%iatom
            j_atom = pairs(1)%nlist_task(i_task)%jatom
            r_ab(:) = pairs(1)%nlist_task(i_task)%r
            a => basis_a(pairs(1)%nlist_task(i_task)%ikind)%gto_basis_set
            b => basis_b(pairs(1)%nlist_task(i_task)%jkind)%gto_basis_set
            DO iset = 1, a%nset
               DO jset = 1, b%nset
                  IF (a%set_radius(iset) + b%set_radius(jset) < NORM2(r_ab)) CYCLE
                  ! Cartesian primitives of the two sets
                  n_a = a%npgf(iset)*(ncoset(a%lmax(iset)) - ncoset(a%lmin(iset) - 1))
                  n_b = b%npgf(jset)*(ncoset(b%lmax(jset)) - ncoset(b%lmin(jset) - 1))
                  mu = first_a(i_atom) + a%first_sgf(1, iset) - 1
                  nu = first_b(j_atom) + b%first_sgf(1, jset) - 1
                  ALLOCATE (adjoint_pgf(n_a, n_b), overlap_gradient(n_a, n_b, 3))
                  CALL decontraction(adjoint_R(mu:mu + a%nsgf_set(iset) - 1, &
                                               nu:nu + b%nsgf_set(jset) - 1), adjoint_pgf, &
                                     a%scon(:, a%first_sgf(1, iset):), n_a, a%nsgf_set(iset), &
                                     b%scon(:, b%first_sgf(1, jset):), n_b, b%nsgf_set(jset))
                  ! derivative with respect to the position of a
                  CALL overlap_ab(a%lmax(iset), a%lmin(iset), a%npgf(iset), a%pgf_radius(:, iset), &
                                  a%zet(:, iset), b%lmax(jset), b%lmin(jset), b%npgf(jset), &
                                  b%pgf_radius(:, jset), b%zet(:, jset), r_ab, &
                                  dab=overlap_gradient)
                  CALL force_trace(dE_dR_a, overlap_gradient, adjoint_pgf, n_a, n_b, 3)
                  dE_dR_rank(:, i_atom) = dE_dR_rank(:, i_atom) + dE_dR_a
                  dE_dR_rank(:, j_atom) = dE_dR_rank(:, j_atom) - dE_dR_a
                  CALL virial_pair_force(virial_rank, 1.0_dp, dE_dR_a, r_ab)
                  DEALLOCATE (adjoint_pgf, overlap_gradient)
               END DO
            END DO
         END DO
         !$OMP END PARALLEL DO
      END DO
      CALL para_env%sum(dE_dR_rank)
      CALL para_env%sum(virial_rank)
      dE_dR(:, :) = dE_dR + dE_dR_rank
      virial(:, :) = virial + virial_rank

      CALL release_neighbor_list_sets(image_map%sab_nl)
      CALL kpoint_release(image_map)

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_overlap

END MODULE rpa_ri_rs_kp_forces_stress_utils
