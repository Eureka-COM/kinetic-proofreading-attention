// Reuse the previous dense operators and interpolated scalar rate tables in
// this translation unit. The original file is also an archived timing input.
#include "kpa_screen_kernel.cpp"
#ifdef __ARM_FEATURE_DOTPROD
#include <arm_neon.h>
#endif

namespace {
constexpr int Q = 127;
// Unit vectors rounded to 16 signed bytes have L2 error <= 2/Q.
// The dot error is <= 4/Q + 4/Q^2. Allow additional FP32 slack.
constexpr float slack = 4.f/Q + 4.f/(Q*Q) + 1.e-5f;

// Groups of four keys store each 4-byte coordinate chunk for all four keys.
// The last group is padded to four. The caller provides n+4 scratch IDs.
inline int candidates(const float* q, const int8_t* packed, int n, float c, int* ids) {
    int8_t b[16];
    for (int i = 0; i < 16; ++i) b[i] = std::nearbyint(q[i]*(Q*.25f));
    int cutoff = std::floor((c-slack)*(Q*Q));
    int count = 0;
#ifdef __ARM_FEATURE_DOTPROD
    int8x16_t x = vld1q_s8(b);
#endif
    for (int j=0; j<n; j+=4, packed+=64) {
        int scores[4];
#ifdef __ARM_FEATURE_DOTPROD
        auto sums = vdotq_laneq_s32(vdupq_n_s32(0), vld1q_s8(packed), x, 0);
        sums = vdotq_laneq_s32(sums, vld1q_s8(packed+16), x, 1);
        sums = vdotq_laneq_s32(sums, vld1q_s8(packed+32), x, 2);
        sums = vdotq_laneq_s32(sums, vld1q_s8(packed+48), x, 3);
        if (vmaxvq_s32(sums) < cutoff) continue;
        vst1q_s32(scores, sums);
#else
        for (int k=0; k<4; ++k) {
            scores[k] = 0;
            for (int d=0; d<16; ++d) scores[k] += b[d]*packed[16*(d/4)+4*k+d%4];
        }
#endif
        for (int k=0; k<4 && j+k<n; ++k) {
            ids[count] = j+k;
            count += scores[k] >= cutoff;
        }
    }
    return count;
}

template<Rule rule, bool byte_filter>
int read_views(const float* q, const float* k, const int8_t* packed, const float* v, float* y,
               int n, float c, float t, float* weights, int* ids) {
    int count = byte_filter ? candidates(q, packed, n, c, ids) : n;
    float load = 0, sum = 0, high = -1e30f;
    int kept = 0;
    for (int i=0; i<count; ++i) {
        int j = byte_filter ? ids[i] : i;
        float x = dot<16>(q, k+16*j)/16;
        if (x < c) continue;
        const float* tail = k+16*n+48*j;
        float score;
        if constexpr (rule == DOT) {
            score = (x*16+dot<48>(q+16, tail))*(t/8);
        } else {
            float u = dot<16>(q+16, tail)/16;
            float w = dot<16>(q+32, tail+16)/16;
            float z = dot<16>(q+48, tail+32)/16;
            if constexpr (rule == MINIMUM) {
                score = std::min({u,w,z})*(4*t);
            } else {
                Rates a = rates(u), b = rates(w), d = rates(z);
                float base = binding(x);
                score = base*a.eta*b.eta*d.eta;
                load += base*(a.load+a.eta*(b.load+b.eta*d.load));
                sum += score;
            }
        }
        high = std::max(high, score);
        ids[kept] = j;
        weights[kept++] = score;
    }
    if constexpr (rule == KPA) {
        // Rescale first so the dominant weight survives even at power 16.
        float inv = kept ? 1/high : 0;
        for (int i=0; i<kept; ++i) {
            float w = raise(weights[i]*inv, t);
            weights[i] = t == 16.f ? w*w : w;
        }
    } else {
        for (int i=0; i<kept; ++i) weights[i] = std::exp(weights[i]-high);
    }
    float acc[10] = {}, total = 0;
    for (int i=0; i<kept; ++i) {
        const float* value = v+10*ids[i];
        total += weights[i];
        for (int d=0; d<10; ++d) acc[d] += weights[i]*value[d];
    }
    float scale = kept ? 1/total : 0;
    if constexpr (rule == KPA) scale *= sum/(1+load);
    for (int d=0; d<10; ++d) y[d] = acc[d]*scale;
    return kept;
}
}

extern "C" void views(int mode, int count, int n, const float* q, const float* k, const int8_t* packed,
                      const float* v, float* out, float c, float t, float* weights, int* ids, int* trace) {
    using Fn = decltype(&read_views<KPA, false>);
    static const Fn fns[] = {read_views<KPA,false>, read_views<KPA,true>,
                             read_views<DOT,false>, read_views<DOT,true>,
                             read_views<MINIMUM,false>, read_views<MINIMUM,true>};
    for (int i=0; i<count; ++i) {
        int kept = fns[mode](q+64*i, k, packed, v, out+10*i, n, c, t, weights, ids);
        if (trace) {
            *trace = kept;
            std::copy_n(ids, kept, trace+1);
            trace += n+1;
        }
    }
}
