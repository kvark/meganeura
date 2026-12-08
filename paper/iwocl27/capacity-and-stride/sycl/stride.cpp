#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace mx = sycl::ext::oneapi::experimental::matrix;
constexpr int D = 1024;
template<bool Literal> class Product;
template<bool Literal>
sycl::event launch(sycl::queue& q, sycl::half *a, sycl::half *b, float *c, int ldb) {
    using namespace sycl;
    using namespace mx;
    return q.parallel_for<Product<Literal>>(nd_range<2>({D/8, D}, {1, 16}),
        [=](nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const auto row = 8 * it.get_group(0);
            const auto col = 16 * it.get_group(1);
            auto ap = address_space_cast<access::address_space::global_space, access::decorated::yes>(a);
            auto bp = address_space_cast<access::address_space::global_space, access::decorated::yes>(b);
            auto cp = address_space_cast<access::address_space::global_space, access::decorated::yes>(c);
            joint_matrix<sub_group, half, use::a, 8, 16, layout::row_major> ax;
            joint_matrix<sub_group, half, use::b, 16, 16, layout::row_major> bx;
            joint_matrix<sub_group, float, use::accumulator, 8, 16> acc;
            joint_matrix_fill(sg, acc, 0.0f);
            for (int k = 0; k < D; k += 16) {
                joint_matrix_load(sg, ax, ap + row * D + k, D);
                joint_matrix_load(sg, bx, bp + k * D + col, Literal ? D : ldb);
                joint_matrix_mad(sg, acc, ax, bx, acc);
            }
            joint_matrix_store(sg, acc, cp + row * D + col, D, layout::row_major);
        });
}
template<class T> std::vector<T> read_input(const char *name) {
    std::vector<T> values(D*D);
    if (!std::ifstream(name,std::ios::binary).read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(T)))
        throw std::runtime_error(name);
    return values;
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::enable_profiling{},sycl::property::queue::in_order{}});
    auto dev=q.get_device();
    std::cout << dev.get_info<sycl::info::device::name>() << " " << dev.get_info<sycl::info::device::driver_version>() << std::endl;
    if (dev.get_info<sycl::info::device::name>().find("B570")==std::string::npos) return 3;
    int ldb=std::stoi(argv[2]);
    if (ldb!=D) return 4;
    auto ha=read_input<sycl::half>("a.f16"), hb=read_input<sycl::half>("b.f16");
    auto a=sycl::malloc_device<sycl::half>(D*D,q), b=sycl::malloc_device<sycl::half>(D*D,q);
    auto c=sycl::malloc_device<float>(D*D,q);
    q.copy(ha.data(),a,D*D); q.copy(hb.data(),b,D*D);
    bool literal=std::stoi(argv[1])%2;
    for (int pass=0; pass<2; ++pass,literal=!literal) {
        std::string label=literal?"constant":"runtime";
        q.fill(c,std::numeric_limits<float>::quiet_NaN(),D*D);
        auto op=[&]() { return literal ? launch<true>(q,a,b,c,ldb) : launch<false>(q,a,b,c,ldb); };
        auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(600);
        do {
            for(int i=0; i<64; ++i) op();
            q.wait_and_throw();
        } while(std::chrono::steady_clock::now() < until);
        q.wait_and_throw();
        std::vector<sycl::event> samples;
        for(int i=0; i<80; ++i) samples.push_back(op());
        q.wait_and_throw();
        std::vector<float> host(D*D);
        q.copy(c,host.data(),D*D).wait_and_throw();
        std::ofstream(label+argv[1]+".f32",std::ios::binary).write(reinterpret_cast<char*>(host.data()),host.size()*sizeof(float));
        std::ofstream times(label+argv[1]+".ns");
        for(auto& event:samples)
            times << event.get_profiling_info<sycl::info::event_profiling::command_end>() -
                     event.get_profiling_info<sycl::info::event_profiling::command_start>() << '\n';
        auto id = literal ? sycl::get_kernel_id<Product<true>>() : sycl::get_kernel_id<Product<false>>();
        auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(),{dev},{id});
        for (auto mod: sycl::get_native<sycl::backend::ext_oneapi_level_zero>(bundle)) {
            size_t bytes=0;
            if (zeModuleGetNativeBinary(mod,&bytes,nullptr) != ZE_RESULT_SUCCESS) return 5;
            std::vector<uint8_t> data(bytes);
            if (zeModuleGetNativeBinary(mod,&bytes,data.data()) != ZE_RESULT_SUCCESS) return 5;
            std::ofstream(label+".zebin",std::ios::binary).write(reinterpret_cast<char*>(data.data()),bytes);
        }
    }
    sycl::free(a,q); sycl::free(b,q); sycl::free(c,q);
}
