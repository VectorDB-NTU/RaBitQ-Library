// Each case leaves one undefined OpenMP runtime reference in this platform's object format,
// so check_symbols.cmake must reject the archive in an OpenMP OFF build. Declarations
// only: no omp.h and no -fopenmp.
namespace rabitq_symbol_fixture {
int call_runtime();
}

#if defined(RABITQ_OPENMP_SYMBOL_GOMP)
extern "C" void GOMP_barrier();  // NOLINT(readability-identifier-naming)
int rabitq_symbol_fixture::call_runtime() {
    GOMP_barrier();
    return 0;
}
#elif defined(RABITQ_OPENMP_SYMBOL_OMP)
extern "C" int omp_get_num_threads();
int rabitq_symbol_fixture::call_runtime() { return omp_get_num_threads(); }
#elif defined(RABITQ_OPENMP_SYMBOL_KMPC)
extern "C" void __kmpc_barrier(void*, int);  // NOLINT(readability-identifier-naming)
int rabitq_symbol_fixture::call_runtime() {
    __kmpc_barrier(nullptr, 0);
    return 0;
}
#else
#error "define one RABITQ_OPENMP_SYMBOL_<case>"
#endif
