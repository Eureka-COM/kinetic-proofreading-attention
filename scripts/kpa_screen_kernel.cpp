// Fixed-bank single-query kernels. All variants return ten unthresholded outputs.
// Each 16-component slice of q and k must have norm 4. Values can be arbitrary.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int bins = 2048;
struct Rates { float eta, load; };
struct Tables {
    float bind[bins+1];
    Rates rate[bins+1];
    Tables() {
        for (int i = 0; i <= bins; ++i) {
            double x = 2.0*i/bins-1;
            double a = std::log1p(std::exp(4*x));
            double t = a + .0001 + std::log1p(std::exp(-1.0)) + .001 + std::log(2.)*(2-2*x);
            bind[i] = a;
            rate[i] = {float((a+.0001)/t), float((a+.0001)/(t*t))};
        }
    }
} const tables;

inline float index(float x) {
    return std::clamp((x+1)*(bins/2), 0.f, float(bins));
}

inline Rates rates(float x) {
    float z = index(x);
    int i = std::min(int(z), bins-1);
    auto a = tables.rate[i], b = tables.rate[i+1];
    return {a.eta + (z-i)*(b.eta-a.eta), a.load + (z-i)*(b.load-a.load)};
}

inline float binding(float x) {
    float z = index(x);
    int i = std::min(int(z), bins-1);
    return tables.bind[i] + (z-i)*(tables.bind[i+1]-tables.bind[i]);
}

template<int D>
inline float dot(const float* q, const float* k) {
    float total = 0;
    for (int i = 0; i < D; ++i) total += q[i]*k[i];
    return total;
}

inline float raise(float x, float t) {
    if (t == 1) return x;
    if (t == .5f) return std::sqrt(x);
    if (t == .25f) return std::sqrt(std::sqrt(x));
    x *= x;
    if (t == 2) return x;
    x *= x;
    return t == 4 ? x : x*x;
}

enum Rule { DOT, KPA, MINIMUM };
template<Rule rule, bool screen, bool powered>
void read_one(const float* q, const float* k, const float* v, float* y,
              int n, float c, float t, float* weights, int* ids) {
    float flux_sum = 0, load = 0, max_score = -1.e30f;
    int kept = 0;
    for (int j = 0; j < n; ++j) {
        if constexpr (rule == DOT && !screen) {
            float s = dot<64>(q, k + 64*j)*(t/8);
            weights[j] = s;
            max_score = std::max(s, max_score);
            ++kept;
        } else {
            const float* first = screen ? k+16*j : k+64*j;
            const float* tail = screen ? k+16*n+48*j : first+16;
            float x = dot<16>(q, first)/16;
            if constexpr (screen) {
                if (x < c) continue;
                ids[kept] = j;
            }
            if constexpr (rule == DOT) {
                float s = (16*x+dot<48>(q+16,tail))*(t/8);
                weights[kept] = s;
                max_score = std::max(s, max_score);
            } else {
                float u = dot<16>(q+16, tail)/16;
                float w = dot<16>(q+32, tail+16)/16;
                float z = dot<16>(q+48, tail+32)/16;
                if constexpr (rule == MINIMUM) {
                    float s = std::min({u,w,z})*(4*t);
                    weights[kept] = s;
                    max_score = std::max(s, max_score);
                } else {
                    Rates a = rates(u), b = rates(w), d = rates(z);
                    float base = binding(x);
                    float f = base*a.eta*b.eta*d.eta;
                    load += base*(a.load+a.eta*(b.load+b.eta*d.load));
                    flux_sum += f;
                    weights[kept] = powered ? raise(f,t) : f;
                }
            }
            ++kept;
        }
    }
    if constexpr (rule != KPA) {
        for (int i = 0; i < kept; ++i) weights[i] = std::exp(weights[i]-max_score);
    }
    float acc[10] = {}, total = 0;
    for (int i = 0; i < kept; ++i) {
        const float* value = v+10*(screen ? ids[i] : i);
        float weight = weights[i];
        total += weight;
        for (int d = 0; d < 10; ++d) acc[d] += weight*value[d];
    }
    float scale = total > 0 ? 1/total : 0;
    if constexpr (rule == KPA) scale = (powered ? flux_sum*scale : 1.f)/(1+load);
    for (int d = 0; d < 10; ++d) y[d] = acc[d]*scale;
}
}

// k for screened calls is packed as n x 16 followed by n x 48.
// Each query completes before the next one. Scratch belongs to the caller.
extern "C" void read_bank(int mode, int count, int n, const float* q, const float* k,
                          const float* v, float* out, float c, float t, float* weights, int* ids) {
    using Fn = decltype(&read_one<DOT,false,false>);
    static const Fn kernels[] = {
        read_one<DOT,false,false>, read_one<KPA,false,false>, read_one<DOT,true,false>,
        read_one<KPA,true,false>, read_one<KPA,false,true>, read_one<KPA,true,true>,
        read_one<MINIMUM,true,false>
    };
    for (int i = 0; i < count; ++i)
        kernels[mode](q+64*i, k, v, out+10*i, n, c, t, weights, ids);
}
