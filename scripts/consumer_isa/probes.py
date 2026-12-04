"""Probe targets for the consumer ISA check (scripts/consumer_isa/check.py).

Each probe is a consumer translation unit that uses one inline or template function
from the installed headers. The checker compiles it twice per compiler, once for the
x86-64 baseline and once with AVX-512 flags, and compares the weak functions both
objects define. ``add`` records:

  id     unique name; also the source file name.
  call   code that calls the function, so the compiler emits what a caller needs.
  force  optional second translation unit that takes the function's address or
         explicitly instantiates its class, so an out-of-line copy exists even when
         the call above is inlined.
  own    regular expression matched against demangled weak symbols to find the
         target's own copy; other divergent weak functions in the unit are callees.
  group  "core" (OpenMP off) or "omp" (indexes and clustering need OpenMP).
  fn     target name used in reports; probes with the same name count once.

There are 83 targets (the 2026-12-03 inline-function inventory). Functions that no
probe reaches are seen only through the automatic coverage described in
docs/development.md#consumer-isa-probe. Add a probe for a new public inline function
or template that the library itself does not instantiate.
"""

R = "rabitqlib::quant::rabitq_impl::"

# Headers included before each probe body, by group.
GROUP_HEADERS = {
    "core": [
        "core/encoder.hpp",
        "core/query.hpp",
        "core/estimator.hpp",
        "core/rotator.hpp",
        "core/pack_excode.hpp",
        "utils/space.hpp",
        "utils/input_checks.hpp",
        "utils/warmup_space.hpp",
        "fastscan/encoder.hpp",
        "fastscan/estimator.hpp",
        "fastscan/pack_codes.hpp",
        "fastscan/query.hpp",
        "fastscan/fastscan.hpp",
        "fastscan/detail/lut.hpp",
        "fastscan/detail/encoder.hpp",
    ],
    "omp": [
        "clustering/rabitqkmeans.hpp",
        "clustering/qgkmeans.hpp",
        "clustering/qgemeans.hpp",
        "index/ivf/initializer.hpp",
    ],
}
GROUP_FLAGS = {
    "core": ["-DRABITQ_USE_OPENMP=0"],
    "omp": ["-fopenmp", "-DRABITQ_USE_OPENMP=1"],
}

PROBES = []


def add(id, call, force="", own="", group="core", fn=""):
    PROBES.append(dict(id=id, call=call, force=force, own=own, group=group, fn=fn))


add(
    "split_code_with_factor_f",
    f"void probe(const float* d,const float* c,size_t n,char* b,char* e){{ {R}xy_bits::split_code_with_factor<float>(d,c,n,2,3,b,e); }}",
    f"void* probe_addr(){{ return (void*)&{R}xy_bits::split_code_with_factor<float>; }}",
    r"xy_bits::split_code_with_factor<float>",
    fn="xy_bits::split_code_with_factor<float>",
)
add(
    "split_code_with_factor_d",
    f"void probe(const double* d,const double* c,size_t n,char* b,char* e){{ {R}xy_bits::split_code_with_factor<double>(d,c,n,2,3,b,e); }}",
    f"void* probe_addr(){{ return (void*)&{R}xy_bits::split_code_with_factor<double>; }}",
    r"xy_bits::split_code_with_factor<double>",
    fn="xy_bits::split_code_with_factor<double>",
)
for ft, T, TP in [
    ("true", "float", "uint16_t"),
    ("false", "float", "uint8_t"),
    ("true", "double", "int"),
]:
    add(
        f"code_with_factor_from_residual_{ft}_{T}_{TP}",
        f"void probe(const {T}* r,{T} l2,const {T}* c,size_t n,{TP}* code,{T}& a,{T}& b,{T}& e){{ {R}ex_bits::code_with_factor_from_residual<{ft},{T},{TP}>(r,l2,c,n,3,code,a,b,e,rabitqlib::METRIC_L2,-1.0,nullptr); }}",
        f"void* probe_addr(){{ return (void*)&{R}ex_bits::code_with_factor_from_residual<{ft},{T},{TP}>; }}",
        r"code_with_factor_from_residual<",
        fn=f"ex_bits::code_with_factor_from_residual<{ft},{T},{TP}>",
    )
for T, TP in [("float", "uint8_t"), ("double", "int")]:
    add(
        f"ex_bits_code_with_norm_{T}_{TP}",
        f"{T} probe(const {T}* r,{T} nrm,size_t n,{TP}* code){{ return {R}ex_bits::ex_bits_code_with_norm<{T},{TP}>(r,nrm,n,3,code,-1.0,nullptr); }}",
        f"void* probe_addr(){{ return (void*)&{R}ex_bits::ex_bits_code_with_norm<{T},{TP}>; }}",
        r"ex_bits_code_with_norm<",
        fn=f"ex_bits::ex_bits_code_with_norm<{T},{TP}>",
    )
for T in ["float", "double"]:
    add(
        f"one_bit_code_with_factor_into_{T}",
        f"void probe(const {T}* d,const {T}* c,size_t n,int* bc,{T}& a,{T}& b,{T}& e,{T}* r,{T}* ce){{ {R}one_bit::one_bit_code_with_factor_into<{T}>(d,c,n,bc,a,b,e,rabitqlib::METRIC_L2,r,ce); }}",
        f"void* probe_addr(){{ return (void*)&{R}one_bit::one_bit_code_with_factor_into<{T}>; }}",
        r"one_bit_code_with_factor_into<",
        fn=f"one_bit::one_bit_code_with_factor_into<{T}>",
    )
for T, TP in [("float", "uint8_t"), ("float", "uint16_t"), ("float", "int")]:
    add(
        f"combined_code_{T}_{TP}",
        f"void probe(const {T}* r,size_t n,{TP}* code){{ {R}total_bits::combined_code<{T},{TP}>(r,n,4,code); }}",
        f"void* probe_addr(){{ return (void*)&{R}total_bits::combined_code<{T},{TP}>; }}",
        r"total_bits::combined_code<",
        fn=f"total_bits::combined_code<{T},{TP}>",
    )
add(
    "rabitq_scalar_impl_f_u8",
    f"void probe(const float* d,const float* c,size_t n,uint8_t* code,float& dl,float& vl){{ {R}total_bits::rabitq_scalar_impl<float,uint8_t>(d,c,n,4,code,dl,vl); }}",
    f"void* probe_addr(){{ return (void*)&{R}total_bits::rabitq_scalar_impl<float,uint8_t>; }}",
    r"rabitq_scalar_impl<",
    fn="total_bits::rabitq_scalar_impl<float,uint8_t> (static)",
)
for T, TP in [("float", "uint16_t"), ("double", "int")]:
    add(
        f"rabitq_full_impl_with_scratch_{T}_{TP}",
        f"void probe(const {T}* d,const {T}* c,size_t n,{TP}* code,{T}& a,{T}& b,{T}& e){{ {R}total_bits::rabitq_full_impl_with_scratch<{T},{TP}>(d,c,n,4,code,a,b,e,rabitqlib::METRIC_L2,-1.0,nullptr); }}",
        f"void* probe_addr(){{ return (void*)&{R}total_bits::rabitq_full_impl_with_scratch<{T},{TP}>; }}",
        r"rabitq_full_impl_with_scratch<",
        fn=f"total_bits::rabitq_full_impl_with_scratch<{T},{TP}> (static)",
    )
for T, TP in [("float", "uint8_t"), ("float", "uint16_t")]:
    add(
        f"ex_bits_code_with_factor_{T}_{TP}",
        f"void probe(const {T}* d,const {T}* c,size_t n,{TP}* code,{T}& a,{T}& b,{T}& e){{ {R}ex_bits::ex_bits_code_with_factor<{T},{TP}>(d,c,n,3,code,a,b,e); }}",
        f"void* probe_addr(){{ return (void*)&{R}ex_bits::ex_bits_code_with_factor<{T},{TP}>; }}",
        r"ex_bits::ex_bits_code_with_factor<",
        fn=f"ex_bits::ex_bits_code_with_factor<{T},{TP}>",
    )
for T in ["float", "double"]:
    add(
        f"code_factors_{T}",
        f"void probe(const {T}* r,const {T}* c,size_t n,const int* code,{T}& a,{T}& b,{T}& e){{ {R}xy_bits::code_factors<{T}>(r,c,n,code,-1.5f,a,b,e); }}",
        f"void* probe_addr(){{ return (void*)&{R}xy_bits::code_factors<{T}>; }}",
        r"xy_bits::code_factors<",
        fn=f"xy_bits::code_factors<{T}>",
    )
add(
    "const_scaling_factor",
    f"double probe(size_t n,size_t b){{ return {R}ex_bits::const_scaling_factor(n,b); }}",
    f"void* probe_addr(){{ return (void*)&{R}ex_bits::const_scaling_factor; }}",
    r"const_scaling_factor\(",
    fn="ex_bits::const_scaling_factor",
)
add(
    "unpack_sign_bits",
    f"void probe(const uint8_t* p,size_t n,uint16_t* s){{ {R}unpack_sign_bits(p,n,s); }}",
    f"void* probe_addr(){{ return (void*)&{R}unpack_sign_bits; }}",
    r"unpack_sign_bits\(",
    fn="unpack_sign_bits",
)
add(
    "packing_1bit_excode",
    f"void probe(const uint8_t* a,uint8_t* b,size_t n){{ {R}ex_bits::packing_1bit_excode(a,b,n); }}",
    f"void* probe_addr(){{ return (void*)&{R}ex_bits::packing_1bit_excode; }}",
    r"packing_1bit_excode\(",
    fn="ex_bits::packing_1bit_excode",
)
add(
    "reconstruct_vec_f_u8",
    "void probe(const uint8_t* q,float dl,float vl,size_t n,float* r){ rabitqlib::quant::reconstruct_vec<float,uint8_t>(q,dl,vl,n,r); }",
    "void* probe_addr(){ return (void*)&rabitqlib::quant::reconstruct_vec<float,uint8_t>; }",
    r"reconstruct_vec<",
    fn="quant::reconstruct_vec<float,uint8_t>",
)
for TP in ["uint16_t", "uint8_t"]:
    add(
        f"reconstruct_full_vec_f_{TP}",
        f"void probe(const {TP}* q,const float* c,size_t n,float fr,float* r){{ rabitqlib::quant::reconstruct_full_vec<float,{TP}>(q,c,n,4,fr,r); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::quant::reconstruct_full_vec<float,{TP}>; }}",
        r"reconstruct_full_vec<",
        fn=f"quant::reconstruct_full_vec<float,{TP}>",
    )
add(
    "SplitSingleQuery_ctor",
    "void probe(const float* q,size_t n,void* out){ new (out) rabitqlib::SplitSingleQuery<float>(q,n,3,rabitqlib::quant::RabitqConfig()); }",
    "template class rabitqlib::SplitSingleQuery<float>;",
    r"SplitSingleQuery<float>::SplitSingleQuery\(float const\*",
    fn="SplitSingleQuery<float>::SplitSingleQuery(...)",
)
for T in ["float", "double"]:
    add(
        f"MatrixRotator_ctor_{T}",
        f"rabitqlib::Rotator<{T}>* probe(size_t n,size_t p,uint32_t s){{ return new rabitqlib::rotator_impl::MatrixRotator<{T}>(n,p,s); }}",
        f"template class rabitqlib::rotator_impl::MatrixRotator<{T}>;",
        rf"MatrixRotator<{T}>::MatrixRotator\(unsigned long, unsigned long, unsigned int\)",
        fn=f"rotator_impl::MatrixRotator<{T}>::MatrixRotator(dim,padded_dim,seed)",
    )
    add(
        f"MatrixRotator_rotate_{T}",
        f"void probe(const rabitqlib::rotator_impl::MatrixRotator<{T}>& r,const {T}* a,{T}* b){{ r.rotate(a,b); }}",
        f"template class rabitqlib::rotator_impl::MatrixRotator<{T}>;",
        rf"MatrixRotator<{T}>::rotate\(",
        fn=f"rotator_impl::MatrixRotator<{T}>::rotate",
    )
add(
    "choose_rotator_f",
    "rabitqlib::Rotator<float>* probe(size_t n){ return rabitqlib::choose_rotator<float>(n, rabitqlib::RotatorType::MatrixRotator, 0, 1u); }",
    "void* probe_addr(){ return (void*)&rabitqlib::choose_rotator<float>; }",
    r"choose_rotator<float>",
    fn="choose_rotator<float> (zvec-used, extra)",
)
for T in ["float", "double"]:
    add(
        f"normalize_vec_{T}",
        f"{T} probe(const {T}* v,const {T}* c,{T}* r,{T} d,size_t n){{ return rabitqlib::normalize_vec<{T}>(v,c,r,d,n); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::normalize_vec<{T}>; }}",
        r"normalize_vec<",
        fn=f"normalize_vec<{T}>",
    )
    add(
        f"data_range_{T}",
        f"void probe(const {T}* v,size_t n,{T}& lo,{T}& hi){{ rabitqlib::data_range<{T}>(v,n,lo,hi); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::data_range<{T}>; }}",
        r"data_range<",
        fn=f"data_range<{T}>",
    )
    add(
        f"compute_centroid_{T}",
        f"std::vector<{T}> probe(const {T}* v,size_t np,size_t n){{ return rabitqlib::compute_centroid<{T}>(v,np,n,1); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::compute_centroid<{T}>; }}",
        r"compute_centroid<",
        fn=f"compute_centroid<{T}>",
    )
    add(
        f"vec_rescale_{T}",
        f"void probe({T}* v,size_t n,{T} s){{ rabitqlib::vec_rescale<{T}>(v,n,s); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::vec_rescale<{T}>; }}",
        r"vec_rescale<",
        fn=f"vec_rescale<{T}>",
    )
    add(
        f"euclidean_sqr_{T}",
        f"{T} probe(const {T}* a,const {T}* b,size_t n){{ return rabitqlib::euclidean_sqr<{T}>(a,b,n); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::euclidean_sqr<{T}>; }}",
        r"euclidean_sqr<",
        fn=f"euclidean_sqr<{T}> (zvec-used, extra)",
    )
    add(
        f"dot_product_{T}",
        f"{T} probe(const {T}* a,const {T}* b,size_t n){{ return rabitqlib::dot_product<{T}>(a,b,n); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::dot_product<{T}>; }}",
        r"dot_product<",
        fn=f"dot_product<{T}> (zvec-used, extra)",
    )
for T in ["uint8_t", "uint16_t", "uint32_t", "uint64_t"]:
    add(
        f"pack_binary_to_bytes_{T}",
        f"void probe(const int* b,uint8_t* c,size_t n){{ rabitqlib::pack_binary_to_bytes<{T}>(b,c,n); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::pack_binary_to_bytes<{T}>; }}",
        r"pack_binary_to_bytes<",
        fn=f"pack_binary_to_bytes<{T}>",
    )
for T in ["uint8_t", "uint16_t", "uint32_t"]:
    add(
        f"scalar_quantize_normal_{T}",
        f"void probe({T}* r,const float* d,size_t n,float lo,float dl){{ rabitqlib::scalar_impl::scalar_quantize_normal<{T}>(r,d,n,lo,dl); }}",
        f"void* probe_addr(){{ return (void*)&rabitqlib::scalar_impl::scalar_quantize_normal<{T}>; }}",
        r"scalar_quantize_normal<",
        fn=f"scalar_impl::scalar_quantize_normal<{T}>",
    )
add(
    "ip_bin_bin",
    "uint32_t probe(const uint64_t* q,const uint64_t* d,size_t n){ return rabitqlib::ip_bin_bin(q,d,n); }",
    "void* probe_addr(){ return (void*)&rabitqlib::ip_bin_bin; }",
    r"ip_bin_bin\(",
    fn="ip_bin_bin (static)",
)
add(
    "ip_byte_bin",
    "uint32_t probe(const uint64_t* q,const uint64_t* d,size_t n,size_t b){ return rabitqlib::ip_byte_bin(q,d,n,b); }",
    "void* probe_addr(){ return (void*)&rabitqlib::ip_byte_bin; }",
    r"ip_byte_bin\(",
    fn="ip_byte_bin (static)",
)
add(
    "popcount",
    "size_t probe(const uint64_t* d,size_t n){ return rabitqlib::popcount(d,n); }",
    "void* probe_addr(){ return (void*)static_cast<size_t(*)(const uint64_t*,size_t)>(&rabitqlib::popcount); }",
    r"popcount\(",
    fn="popcount (static)",
)
add(
    "ip_x0_q_impl",
    "float probe(const uint64_t* d,const uint64_t* q,float dl,float vl,size_t n,size_t b){ return rabitqlib::detail::ip_x0_q_impl(d,q,dl,vl,n,b); }",
    "void* probe_addr(){ return (void*)&rabitqlib::detail::ip_x0_q_impl; }",
    r"ip_x0_q_impl\(",
    fn="detail::ip_x0_q_impl (static)",
)
add(
    "warmup_ip_x0_q_4",
    "float probe(const uint64_t* d,const uint64_t* q,float dl,float vl,size_t n){ return rabitqlib::warmup_ip_x0_q<4>(d,q,dl,vl,n); }",
    "void* probe_addr(){ return (void*)&rabitqlib::warmup_ip_x0_q<4>; }",
    r"warmup_ip_x0_q<",
    fn="warmup_ip_x0_q<4>",
)
add(
    "all_finite",
    "bool probe(const float* v,size_t n){ return rabitqlib::all_finite(v,n); }",
    "void* probe_addr(){ return (void*)static_cast<bool(*)(const float*,size_t)>(&rabitqlib::all_finite); }",
    r"all_finite\(",
    fn="all_finite(const float*, size_t) (static)",
)
add(
    "check_coordinates",
    'void probe(const float* v,size_t c,size_t d){ rabitqlib::check_coordinates(v,c,d,"x"); }',
    "void* probe_addr(){ return (void*)&rabitqlib::check_coordinates; }",
    r"check_coordinates\(",
    fn="check_coordinates (static)",
)
for T in ["float", "double"]:
    add(
        f"Lut_reset_{T}",
        f"void probe(rabitqlib::Lut<{T}>& l,const {T}* q,size_t n,{T}* s,uint16_t* s16){{ l.reset(q,n,s,s16,true); }}",
        f"template class rabitqlib::Lut<{T}>;",
        rf"Lut<{T}>::(reset_with_shape|build_lut|reset|quantize_entries)",
        fn=f"Lut<{T}>::reset_with_shape / build_lut / quantize_entries",
    )
    add(
        f"Lut_ctor_{T}",
        f"void probe(const {T}* q,size_t n,void* out){{ new (out) rabitqlib::Lut<{T}>(q,n,false); }}",
        f"template class rabitqlib::Lut<{T}>;",
        rf"Lut<{T}>::(Lut|reset_with_shape|build_lut|quantize_entries)",
        fn=f"Lut<{T}>::Lut(query,dim,use_hacc=false) -> build_lut/quantize_entries",
    )
add(
    "pack_codes",
    "void probe(size_t n,const uint8_t* c,size_t np,uint8_t* b){ rabitqlib::fastscan::pack_codes(n,c,np,b); }",
    "void* probe_addr(){ return (void*)&rabitqlib::fastscan::pack_codes; }",
    r"fastscan::pack_codes\(",
    fn="fastscan::pack_codes",
)
add(
    "pack_lut_double",
    "void probe(size_t n,const double* q,double* l){ rabitqlib::fastscan::pack_lut<double>(n,q,l); }",
    "void* probe_addr(){ return (void*)&rabitqlib::fastscan::pack_lut<double>; }",
    r"pack_lut<double>",
    fn="fastscan::pack_lut<double> (primary template)",
)
add(
    "quantize_split_batch",
    "void probe(const float* d,const float* c,size_t bs,size_t n,char* b,char* e){ rabitqlib::quant::quantize_split_batch(d,c,bs,n,3,b,e); }",
    "void* probe_addr(){ return (void*)&rabitqlib::quant::quantize_split_batch; }",
    r"quantize_split_batch\(",
    fn="quant::quantize_split_batch",
)
add(
    "quantize_split_single",
    "void probe(const float* d,const float* c,size_t n,char* b,char* e){ rabitqlib::quant::quantize_split_single(d,c,n,3,b,e); }",
    "void* probe_addr(){ return (void*)&rabitqlib::quant::quantize_split_single; }",
    r"quantize_split_single\(",
    fn="quant::quantize_split_single (zvec-used, extra)",
)
for T in ["float", "double"]:
    add(
        f"one_bit_batch_code_{T}",
        f"void probe(const {T}* d,const {T}* c,size_t np,size_t n,char* bd){{ rabitqlib::BatchDataMap<{T}> m(bd,n); {R}one_bit::one_bit_batch_code<{T},false>(d,c,np,n,m.bin_code(),m.f_add(),m.f_rescale(),m.f_error()); }}",
        "",
        r"one_bit_batch_code<",
        fn=f"one_bit::one_bit_batch_code<{T},false,PackedArrayView...>",
    )
add(
    "qg_batch_estdist_double",
    "void probe(const char* b,const rabitqlib::BatchQuery<double>& q,size_t n,double* o){ rabitqlib::qg_batch_estdist<double>(b,q,n,o); }",
    "void* probe_addr(){ return (void*)&rabitqlib::qg_batch_estdist<double,int32_t>; }",
    r"qg_batch_estdist<double",
    fn="qg_batch_estdist<double,int32_t> (+qg_batch_estdist_impl<double,accumulate>, static)",
)
add(
    "qg_batch_estdist_float",
    "void probe(const char* b,const rabitqlib::BatchQuery<float>& q,size_t n,float* o){ rabitqlib::qg_batch_estdist<float>(b,q,n,o); }",
    "void* probe_addr(){ return (void*)&rabitqlib::qg_batch_estdist<float,int32_t>; }",
    r"qg_batch_estdist<float",
    fn="qg_batch_estdist<float,int32_t>",
)
add(
    "SplitBatchQuery_ctor",
    "void probe(const float* q,size_t n,void* out){ new (out) rabitqlib::SplitBatchQuery<float>(q,n,3); }",
    "template class rabitqlib::SplitBatchQuery<float>;",
    r"SplitBatchQuery<float>::",
    fn="SplitBatchQuery<float> ctor (zvec-used, extra)",
)
add(
    "split_batch_estdist",
    "void probe(const char* b,const rabitqlib::SplitBatchQuery<float>& q,size_t n,float* a,float* lb,float* ip){ rabitqlib::split_batch_estdist(b,q,n,a,lb,ip,true); }",
    "void* probe_addr(){ return (void*)&rabitqlib::split_batch_estdist; }",
    r"split_batch_estdist\(",
    fn="split_batch_estdist (zvec-used, extra)",
)
add(
    "split_single_fulldist",
    "void probe(const char* b,const char* e,const rabitqlib::SplitSingleQuery<float>& q,size_t n,float& a,float& lb,float& ip){ rabitqlib::split_single_fulldist(b,e,rabitqlib::select_excode_ipfunc(3),q,n,3,a,lb,ip,0.f,0.f); }",
    "void* probe_addr(){ return (void*)&rabitqlib::split_single_fulldist; }",
    r"split_single_fulldist\(",
    fn="split_single_fulldist (zvec-used, extra)",
)
add(
    "split_single_estdist",
    "void probe(const char* b,const rabitqlib::SplitSingleQuery<float>& q,size_t n,float& a,float& lb,float& ip){ rabitqlib::split_single_estdist(b,q,n,ip,a,lb); }",
    "void* probe_addr(){ return (void*)&rabitqlib::split_single_estdist; }",
    r"split_single_estdist\(",
    fn="split_single_estdist (zvec-used, extra)",
)
add(
    "quantize_scalar_f_u8",
    "void probe(const float* d,const float* c,size_t n,uint8_t* code,float& dl,float& vl){ rabitqlib::quant::quantize_scalar<float,uint8_t>(d,c,n,4,code,dl,vl); }",
    "",
    r"quantize_scalar<",
    fn="quant::quantize_scalar<float,uint8_t> (extra)",
)
add(
    "quantize_full_single_f_u8",
    "void probe(const float* d,const float* c,size_t n,uint8_t* code,float& a,float& b,float& e){ rabitqlib::quant::quantize_full_single<float,uint8_t>(d,c,n,4,code,a,b,e); }",
    "",
    r"quantize_full_single<",
    fn="quant::quantize_full_single<float,uint8_t> (extra)",
)

# OpenMP group
OMP = "omp"
add(
    "l2norm_sqr_f64",
    "double probe(const float* v,size_t n){ return rabitqlib::clustering::detail::l2norm_sqr_f64(v,n); }",
    "void* probe_addr(){ return (void*)&rabitqlib::clustering::detail::l2norm_sqr_f64; }",
    r"l2norm_sqr_f64\(",
    OMP,
    "clustering::detail::l2norm_sqr_f64",
)
add(
    "euclidean_sqr_f64",
    "double probe(const float* a,const float* b,size_t n){ return rabitqlib::clustering::detail::euclidean_sqr_f64(a,b,n); }",
    "void* probe_addr(){ return (void*)&rabitqlib::clustering::detail::euclidean_sqr_f64; }",
    r"euclidean_sqr_f64\(",
    OMP,
    "clustering::detail::euclidean_sqr_f64",
)
add(
    "exact_assign",
    "void probe(const float* x,const float* c,size_t n,size_t d,size_t k,rabitqlib::PID* a,float* dist){ rabitqlib::clustering::detail::exact_assign(x,c,n,d,k,false,1,a,dist); }",
    "void* probe_addr(){ return (void*)&rabitqlib::clustering::detail::exact_assign; }",
    r"exact_assign\(",
    OMP,
    "clustering::detail::exact_assign (+exact_distance lambda)",
)
add(
    "sample_training_points",
    "std::vector<size_t> probe(size_t n,size_t c){ return rabitqlib::clustering::detail::sample_training_points(n,c,1); }",
    "void* probe_addr(){ return (void*)&rabitqlib::clustering::detail::sample_training_points; }",
    r"sample_training_points\(",
    OMP,
    "clustering::detail::sample_training_points",
)
add(
    "RaBitQKMeans_train",
    "void probe(rabitqlib::rabitqkmeans::RaBitQKMeans& km,size_t n,const float* x){ km.train(n,x); }",
    "template class rabitqlib::clustering::detail::LloydKMeans<rabitqlib::rabitqkmeans::RaBitQKMeansParameters, rabitqlib::rabitqkmeans::detail::RaBitQAssignment>;",
    r"(LloydKMeans<rabitqlib::rabitqkmeans::RaBitQKMeansParameters|RaBitQAssignment::)",
    OMP,
    "LloydKMeans<RaBitQKMeansParameters,RaBitQAssignment>::fit and members; RaBitQAssignment ctor/assign",
)
add(
    "QGKMeans_train",
    "void probe(rabitqlib::qgkmeans::QGKMeans& km,size_t n,const float* x){ km.train(n,x); }",
    "template class rabitqlib::clustering::detail::LloydKMeans<rabitqlib::qgkmeans::QGKMeansParameters, rabitqlib::qgkmeans::detail::QGAssignment>;",
    r"LloydKMeans<rabitqlib::qgkmeans::QGKMeansParameters",
    OMP,
    "LloydKMeans<QGKMeansParameters,QGAssignment>::fit and members",
)
add(
    "QGEMeans_train",
    "void probe(rabitqlib::qgemeans::QGEMeans& km,size_t n,const float* x){ km.train(n,x); }",
    "template class rabitqlib::qgemeans::detail::EMeans<rabitqlib::qgemeans::QGEMeansParameters, rabitqlib::qgemeans::detail::QGEAssignment>;",
    r"(EMeans<rabitqlib::qgemeans|qgemeans::detail::(initialize|accumulate|apply_statistics|revive|close_means)\()",
    OMP,
    "EMeans<QGEMeansParameters,QGEAssignment>::fit + emeans detail free functions",
)
add(
    "HNSWInitializer",
    "rabitqlib::ivf::Initializer* probe(size_t d,size_t k){ return new rabitqlib::ivf::HNSWInitializer(d,k); }",
    "",
    r"HNSWInitializer::",
    OMP,
    "ivf::HNSWInitializer virtual members (add_vectors, centroids_distances)",
)
