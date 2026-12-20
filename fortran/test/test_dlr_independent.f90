! Test the independent DLR constructor
program test_dlr_independent
   use sparse_ir_c
   use, intrinsic :: iso_c_binding
   implicit none

   print *, "======================================"
   print *, "Testing independent DLR"
   print *, "======================================"

   call test_dlr_independent()

   print *, "======================================"
   print *, "All independent DLR tests passed!"
   print *, "======================================"

contains

   subroutine test_dlr_independent()
      type(c_ptr) :: dlr
      integer(c_int), target :: status, npoles, ntaus, nmatsus

      dlr = c_spir_dlr_new_independent(SPIR_STATISTICS_FERMIONIC, 40.0_c_double, &
                                       1.0_c_double, 1.0e-12_c_double, c_loc(status))
      if (status /= 0 .or. .not. c_associated(dlr)) then
         print *, "Error: spir_dlr_new_independent failed", status
         stop 1
      end if
      status = c_spir_dlr_get_npoles(dlr, c_loc(npoles))
      status = c_spir_basis_get_n_default_taus(dlr, c_loc(ntaus))
      status = c_spir_basis_get_n_default_matsus(dlr, .false._c_bool, c_loc(nmatsus))
      if (npoles <= 0 .or. ntaus /= npoles .or. nmatsus /= npoles) then
         print *, "Error: DLR default points", npoles, ntaus, nmatsus
         stop 1
      end if
      call c_spir_basis_release(dlr)
      print *, "  Independent DLR default points: PASSED"
   end subroutine test_dlr_independent

end program test_dlr_independent
