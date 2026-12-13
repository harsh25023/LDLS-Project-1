// Decode-step benchmark at a FIXED state size (default H=64 heads, P=64 headdim, N=128 d_state = 2 MiB fp32
// per layer, the Mamba-2 1.3B layer shape) for Mamba-2, Mamba-3 SISO and Mamba-3 MIMO (rank 2, 4).
//
// Modes
//   core-cache : state update + readout only, one layer -> the 2 MiB state stays in L2/L3
//   core-dram  : same kernel, cycling through L layers whose states together exceed the LLC
//                (what real decode does: each layer's state is touched once per token)
//   layer      : full layer step (in_proj GEMV, preprocessing, RoPE, update, gate, out_proj GEMV) cycling
//                through L layers with distinct bf16 (default) weights
// Output: one CSV row per (config, mode, threads, rep) with ns/step, FLOP and byte counts (analytical, see
// bytes_core/flops_core), arithmetic intensity, achieved GFLOP/s and GB/s.
//
//   bench_step [--threads 1,2,4] [--reps 3] [--modes core-cache,core-dram,layer] [--configs m2,siso,mimo2,mimo4]
//              [--d-model 2048] [--d-state 128] [--weights bf16|f32] [--llc-mib X] [--csv out.csv] [--min-time 0.25]
//              [--extra mimo4:unpacked,siso:pf2]  extra cases: kernel variants of a config
//                   unpacked : Mamba-3 core without operand packing (what the packing buys)
//                   pf<K>    : software prefetch of the state row K rows ahead (base: 8; pf0 = none)
//              [--no-peak 1]  (skip the register-only FMA peak measurement)
//              [--layers N]   core-dram cycles exactly N layers (a real model's depth); rows are labelled core-<N>L
//              mode token: one whole token of a language model (N layers of mixer + gated MLP, tied head; bf16 weights):
//                          --modes token --d-model 1024 --layers 24 --d-inter 1792 [--vocab 128256]; rows token-d<D>
// All cases of one mode are timed round-robin within each repetition (see Case).
#include "ssm.h"

#include <set>

struct Args {
    std::vector<int> threads;
    int reps = 3, d_model = 2048, d_state = 128, headdim = 64;
    std::set<std::string> modes{"core-cache", "core-dram", "layer"};
    std::vector<std::string> configs{"m2", "siso", "mimo2", "mimo4"};
    bool bf16 = true;
    double llc_mib = 0, min_time = 0.25;
    bool no_peak = false;
    int layers = 0;   // core-dram: cycle exactly this many layers (a real model's depth) instead of 4x the LLC
    int d_inter = 0, vocab = 128256;   // token mode: MLP width (0: 1.75 x d_model rounded to 16) and vocabulary
    std::string csv = "bench_step.csv";
};

static std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> o;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, d)) if (!t.empty()) o.push_back(t);
    return o;
}

static double detect_llc_mib() {
    double best = 0;
    for (int i = 0; i < 8; i++) {  // Linux sysfs
        std::ifstream f("/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(i) + "/size");
        std::string s;
        if (!(f >> s)) continue;
        double v = std::stod(s);
        if (s.back() == 'K') v /= 1024;
        best = std::max(best, v);
    }
#ifdef __APPLE__
    if (best == 0) best = 48;  // Apple SLC size is not exposed; assume large
#endif
    return best > 0 ? best : 32;
}

static std::mt19937 rng(42);
static void fill(std::vector<float> & v, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) x = d(rng);
}
static uint64_t g_xs = 0x9E3779B97F4A7C15ull;
static inline float fast_uniform(float lo, float hi) {   // xorshift64*: weight values only need to be "random"
    g_xs ^= g_xs >> 12; g_xs ^= g_xs << 25; g_xs ^= g_xs >> 27;
    const uint32_t r = (uint32_t) ((g_xs * 0x2545F4914F6CDD1Dull) >> 40);   // 24 bits
    return lo + (hi - lo) * (float) r * (1.0f / 16777216.0f);
}
static void fill_mat(Mat & m, int rows, int cols, bool bf16) {
    m.rows = rows;
    m.cols = cols;
    const size_t n = (size_t) rows * cols;
    if (bf16) {
        m.bf16.resize(n);
        for (size_t i = 0; i < n; i++) m.bf16[i] = f32_to_bf16(fast_uniform(-0.02f, 0.02f));
    } else {
        m.f32.resize(n);
        for (size_t i = 0; i < n; i++) m.f32[i] = fast_uniform(-0.02f, 0.02f);
    }
}

// ---------------------------------------------------------------- whole-model token (mode "token")
// The rest of a Mamba-3 / Mamba-2 language model around the mixers, as in mamba_ssm's MambaLMHeadModel with a
// gated MLP after every mixer (d_intermediate > 0) and a tied output head: per layer  h += mixer(norm(h));
// h += fc2(fc1(norm(h))[:I] * silu(fc1(norm(h))[I:]))  then  logits = W_emb norm(h).  bf16 weights, shared by all
// configs of one run (only the mixer differs between Mamba-2, SISO and MIMO).
struct Dense {
    int d_model = 0, d_inter = 0, vocab = 0, layers = 0;
    std::vector<Mat> fc1, fc2;
    Mat head;
    std::vector<float> nw;
};
static Dense g_dense;
static void build_dense(int d_model, int d_inter, int vocab, int layers) {
    g_dense = Dense();
    g_dense.d_model = d_model; g_dense.d_inter = d_inter; g_dense.vocab = vocab; g_dense.layers = layers;
    g_dense.fc1.resize(layers);
    g_dense.fc2.resize(layers);
    for (int l = 0; l < layers; l++) {
        fill_mat(g_dense.fc1[l], 2 * d_inter, d_model, true);
        fill_mat(g_dense.fc2[l], d_model, d_inter, true);
    }
    fill_mat(g_dense.head, vocab, d_model, true);
    g_dense.nw.assign(d_model, 1.0f);
}
static void rmsnorm(const float * x, const float * w, float * y, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double) x[i] * x[i];
    const float r = 1.0f / std::sqrt((float) (ss / n) + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = x[i] * r * w[i];
}
template <typename V>
static void mlp_step(int l, const float * x, float * out, float * g) {
    const int I = g_dense.d_inter;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        gemv<V>(g_dense.fc1[l], true, x, g);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < I; i++) g[i] = g[i] * silu_f(g[I + i]);
        gemv<V>(g_dense.fc2[l], true, g, out);
    }
}

// ---------------------------------------------------------------- analytical counts (per layer, per step)
// core: state update + readout (+ D skip, gate, MIMO projections); bytes = fp32 state read+write + operands
static double flops_core(const std::string & cfg, int H, int P, int N, int R) {
    const double e = (double) H * P * N;
    if (cfg == "m2") return 5.0 * e + 2.0 * H * P;                    // s*dA + (dt x) B ; y += s*C ; + D x
    return (1.0 + 6.0 * R) * e + (double) H * P * R * 10.0;           // decay + 2R FMA update + R FMA readout ; gate
}
static double bytes_core(const std::string & cfg, int H, int P, int N, int R) {
    const double st = 8.0 * H * P * N;                                // fp32 state: read 4 B + write 4 B
    if (cfg == "m2") return st + 4.0 * (2.0 * N + 2.0 * H * P);       // B, C, x in, y out
    return st + 4.0 * (3.0 * R * H * N + 4.0 * H * P + 3.0 * R * H * P);  // B,Bprev,C ; x,xprev,z,y ; MIMO proj
}

// Compute roof: every thread runs 12 independent FMA chains on registers (no memory traffic); the result is
// the sum of the per-thread rates, mean of 3 repetitions.
template <typename V>
static double fma_peak_gflops(int threads, double min_time) {
    set_threads(threads);
    double total = 0;
    const int reps = 3;
    for (int rep = 0; rep < reps; rep++) {
        double rate = 0;
        float sink = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : rate, sink)
#endif
        {
            V a[12];
            for (int k = 0; k < 12; k++) a[k] = V::set1(1.0f + 1e-3f * k);
            const V m = V::set1(0.999999f), c = V::set1(1e-7f);
            long n = 0;
            double el = 0;
            const double s0 = now_s();
            while (el < min_time) {
                for (int i = 0; i < 20000; i++)
                    for (int k = 0; k < 12; k++) a[k] = V::fma(a[k], m, c);
                n += 20000;
                el = now_s() - s0;
            }
            for (int k = 0; k < 12; k++) sink += a[k].hsum();
            rate += 12.0 * 2.0 * V::W * (double) n / el / 1e9;
        }
        if (sink == -1.0f) std::printf(" ");
        total += rate;
    }
    return total / reps;
}

// One benchmark case = one config (m2 | siso | mimo2 | mimo4) in one mode, with its own layers, plus a kernel
// variant (base | unpacked | pf<K>). All cases of a mode are built first and then timed round-robin inside each
// repetition, so that slow drifts of the machine (turbo, other load) hit every case alike; ratios between cases
// are taken within a repetition.
struct Case {
    std::string cfg, variant;
    int R = 1, L = 1, H = 0;
    bool m2 = false;
    M3Config c3;
    M2Config c2;
    std::vector<M3Weights> w3;
    std::vector<M2Weights> w2;
    std::vector<M3State> s3;
    std::vector<M2State> s2;
    M3Scratch k3;
    M2Scratch k2;
    double fl = 0, by = 0;
};

struct Row {
    std::string cfg, variant, mode;
    int R, threads, rep, layers;
    double ns, flops, bytes;
};

static void build_case(Case & k, const std::string & mode, const Args & a) {
    k.m2 = k.cfg == "m2";
    k.R = k.cfg == "mimo4" ? 4 : k.cfg == "mimo2" ? 2 : 1;
    k.c3 = m3_config(a.d_model, a.d_state, a.headdim, k.R > 1, k.R);
    k.c2 = m2_config(a.d_model, a.d_state, a.headdim);
    const int H = k.m2 ? k.c2.nheads : k.c3.nheads, P = a.headdim, N = a.d_state, R = k.R;
    k.H = H;
    const double state_mib = 4.0 * H * P * N / (1 << 20);
    const double win = (double) (k.m2 ? k.c2.d_in_proj : k.c3.d_in_proj) * a.d_model;
    const double wout = (double) a.d_model * (k.m2 ? k.c2.d_inner : k.c3.d_inner);
    const double layer_w_mib = (win + wout) * (a.bf16 ? 2 : 4) / (1 << 20);
    k.L = 1;
    if (mode == "core-dram") k.L = a.layers > 0 ? a.layers : std::max(16, (int) std::ceil(4.0 * a.llc_mib / state_mib));
    if (mode == "layer") k.L = std::max(3, (int) std::ceil(2.0 * a.llc_mib / (layer_w_mib + state_mib)));
    const bool token = mode == "token";
    const int L = token ? g_dense.layers : k.L;   // token: one call = one token through all the model's layers
    const bool own_w = mode == "layer" || token;
    if (k.m2) k.w2.resize(own_w ? L : 1); else k.w3.resize(own_w ? L : 1);
    if (k.m2) k.s2.resize(L); else k.s3.resize(L);
    for (int l = 0; l < L; l++) {
        if (k.m2) { m2_alloc(k.c2, k.s2[l], k.k2); fill(k.s2[l].ssm, -1, 1); }
        else { m3_alloc(k.c3, k.s3[l], k.k3); fill(k.s3[l].ssm, -1, 1); }
    }
    for (size_t l = 0; l < (k.m2 ? k.w2.size() : k.w3.size()); l++) {
        if (k.m2) {
            auto & w = k.w2[l];
            if (own_w) { fill_mat(w.in_proj, k.c2.d_in_proj, a.d_model, a.bf16); fill_mat(w.out_proj, a.d_model, k.c2.d_inner, a.bf16); }
            w.conv_w.resize((size_t) k.c2.conv_dim * k.c2.d_conv); fill(w.conv_w, -0.3f, 0.3f);
            w.conv_b.assign(k.c2.conv_dim, 0.0f);
            w.dt_bias.assign(H, -4.0f);
            w.A.resize(H); fill(w.A, -8.0f, -1.0f);
            w.D.assign(H, 1.0f);
            w.norm_w.assign(k.c2.d_inner, 1.0f);
        } else {
            auto & w = k.w3[l];
            if (own_w) { fill_mat(w.in_proj, k.c3.d_in_proj, a.d_model, a.bf16); fill_mat(w.out_proj, a.d_model, k.c3.d_inner, a.bf16); }
            w.dt_bias.assign(H, -4.0f);
            w.B_bias.assign((size_t) H * R * N, 1.0f);
            w.C_bias.assign((size_t) H * R * N, 1.0f);
            w.B_norm_w.assign(N, 1.0f);
            w.C_norm_w.assign(N, 1.0f);
            w.D.assign(H, 1.0f);
            if (R > 1) {
                w.mimo_x.assign((size_t) R * H * P, 1.0f / R);
                w.mimo_z.assign((size_t) R * H * P, 1.0f);
                w.mimo_o.assign((size_t) R * H * P, 1.0f / R);
            }
        }
    }
    if (k.m2) {   // core modes: realistic pre-processed operands in scratch
        fill(k.k2.xbc, -1, 1); fill(k.k2.dt, 0.001f, 0.1f); fill(k.k2.dA, 0.9f, 0.999f);
    } else {
        fill(k.k3.zx, -1, 1); fill(k.k3.Brot, -1, 1); fill(k.k3.Crot, -1, 1);
        fill(k.k3.alpha, 0.9f, 0.999f); fill(k.k3.beta, 0.001f, 0.05f); fill(k.k3.gamma, 0.001f, 0.05f);
        for (auto & st : k.s3) { fill(st.k, -1, 1); fill(st.v, -1, 1); }
    }
    k.fl = flops_core(k.cfg, H, P, N, R);
    k.by = bytes_core(k.cfg, H, P, N, R);
    if (mode == "layer") { k.fl += 2.0 * (win + wout); k.by += (win + wout) * (a.bf16 ? 2 : 4); }
    if (token) {   // whole model: L x (mixer + MLP) + head, bf16 weights + fp32 states
        const double dense = (double) L * 3.0 * g_dense.d_inter * a.d_model + (double) g_dense.vocab * a.d_model;
        k.fl = L * (k.fl + 2.0 * (win + wout)) + 2.0 * dense;
        k.by = L * (k.by + (win + wout) * 2.0) + 2.0 * dense;
    }
}

static void set_variant(const std::string & v) {   // base = packed MIMO operands + prefetch 8 rows ahead
    g_m3_unpacked = v == "unpacked";
    g_pf_rows = v.rfind("pf", 0) == 0 ? std::stoi(v.substr(2)) : 8;
}

int main(int argc, char ** argv) {
    Args a;
    std::vector<std::string> extra;   // cfg:variant, e.g. mimo4:unpacked, siso:pf2
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--threads") for (auto & t : split(v, ',')) a.threads.push_back(std::stoi(t));
        else if (k == "--reps") a.reps = std::stoi(v);
        else if (k == "--modes") { a.modes.clear(); for (auto & m : split(v, ',')) a.modes.insert(m); }
        else if (k == "--configs") a.configs = split(v, ',');
        else if (k == "--extra") extra = split(v, ',');
        else if (k == "--d-model") a.d_model = std::stoi(v);
        else if (k == "--d-state") a.d_state = std::stoi(v);
        else if (k == "--weights") a.bf16 = v == "bf16";
        else if (k == "--llc-mib") a.llc_mib = std::stod(v);
        else if (k == "--csv") a.csv = v;
        else if (k == "--min-time") a.min_time = std::stod(v);
        else if (k == "--no-peak") a.no_peak = v == "1";
        else if (k == "--layers") a.layers = std::stoi(v);
        else if (k == "--d-inter") a.d_inter = std::stoi(v);
        else if (k == "--vocab") a.vocab = std::stoi(v);
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2; }
    }
    if (a.threads.empty()) for (int t = 1; t <= num_threads(); t++) a.threads.push_back(t);
    if (a.llc_mib <= 0) a.llc_mib = detect_llc_mib();
    std::vector<std::pair<std::string, std::string>> spec;
    for (auto & c : a.configs) spec.push_back({c, "base"});
    for (auto & e : extra) { auto q = split(e, ':'); spec.push_back({q.at(0), q.at(1)}); }
    std::vector<Row> rows;
    std::printf("# simd=%s  LLC=%.0f MiB  d_model=%d d_state=%d  weights=%s  reps=%d (round-robin)\n", NativeV::name,
                a.llc_mib, a.d_model, a.d_state, a.bf16 ? "bf16" : "f32", a.reps);
    std::printf("%-6s %-9s %-10s %3s %3s %6s %10s %8s %8s %7s\n", "config", "variant", "mode", "thr", "rep", "layers",
                "us/step", "GFLOP/s", "GB/s", "FLOP/B");
    std::vector<float> u(a.d_model), out(a.d_model);
    fill(u, -1, 1);
    if (!a.no_peak) {   // clock check before timing (the laptop's turbo state drifts); also written to the CSV
        std::ofstream fp(a.csv.substr(0, a.csv.rfind('.')) + "_fma_peak_before.csv");
        fp << "simd,threads,gflops\n";
        for (int T : a.threads) fp << NativeV::name << "," << T << "," << fma_peak_gflops<NativeV>(T, 0.3) << "\n";
    }
    std::vector<float> th, txn, to, tg, tlog;   // token-mode buffers
    for (const std::string mode : {"core-cache", "core-dram", "layer", "token"}) {
        if (!a.modes.count(mode)) continue;
        if (mode == "token") {
            const int I = a.d_inter > 0 ? a.d_inter : ((int) (1.75 * a.d_model) + 15) / 16 * 16;
            build_dense(a.d_model, I, a.vocab, a.layers > 0 ? a.layers : 24);
            th.assign(a.d_model, 0.0f); txn.assign(a.d_model, 0.0f); to.assign(a.d_model, 0.0f);
            tg.assign(2 * (size_t) I, 0.0f); tlog.assign(a.vocab, 0.0f);
            std::printf("# token: d_model %d, %d layers, d_inter %d, vocab %d (bf16, tied head)\n", a.d_model,
                        g_dense.layers, I, a.vocab);
        }
        std::vector<Case> cases(spec.size());
        for (size_t i = 0; i < spec.size(); i++) { cases[i].cfg = spec[i].first; cases[i].variant = spec[i].second; build_case(cases[i], mode, a); }
        for (int T : a.threads) {
            set_threads(T);
            for (int rep = 1; rep <= a.reps; rep++) {
                for (size_t ii = 0; ii < cases.size(); ii++) {
                    Case & k = cases[(ii + rep) % cases.size()];   // rotate the order every repetition
                    set_variant(k.variant);
                    auto step = [&](int l) {
                        if (mode == "token") {   // one whole token through the model
                            th = u;
                            for (int ly = 0; ly < g_dense.layers; ly++) {
                                rmsnorm(th.data(), g_dense.nw.data(), txn.data(), a.d_model);
                                if (k.m2) m2_layer_step<NativeV>(k.c2, k.w2[ly], k.s2[ly], k.k2, txn.data(), to.data(), a.bf16);
                                else m3_layer_step<NativeV>(k.c3, k.w3[ly], k.s3[ly], k.k3, txn.data(), to.data(), a.bf16);
                                for (int i = 0; i < a.d_model; i++) th[i] += to[i];
                                rmsnorm(th.data(), g_dense.nw.data(), txn.data(), a.d_model);
                                mlp_step<NativeV>(ly, txn.data(), to.data(), tg.data());
                                for (int i = 0; i < a.d_model; i++) th[i] += to[i];
                            }
                            rmsnorm(th.data(), g_dense.nw.data(), txn.data(), a.d_model);
#ifdef _OPENMP
#pragma omp parallel
#endif
                            gemv<NativeV>(g_dense.head, true, txn.data(), tlog.data());
                            return;
                        }
                        if (mode == "layer") {
                            if (k.m2) m2_layer_step<NativeV>(k.c2, k.w2[l], k.s2[l], k.k2, u.data(), out.data(), a.bf16);
                            else m3_layer_step<NativeV>(k.c3, k.w3[l], k.s3[l], k.k3, u.data(), out.data(), a.bf16);
                        } else {
                            if (k.m2) m2_core_step<NativeV>(k.c2, k.w2[0], k.s2[l], k.k2);
                            else m3_core_step<NativeV>(k.c3, k.w3[0], k.s3[l], k.k3);
                        }
                    };
                    for (int i = 0; i < 2 * k.L; i++) step(i % k.L);  // warm-up: touch everything once
                    long n = 0;
                    double t0 = now_s(), el = 0;
                    while (el < a.min_time || n < 2 * k.L) {
                        for (int i = 0; i < k.L; i++) step(i);
                        n += k.L;
                        el = now_s() - t0;
                    }
                    const double ns = el / n * 1e9;
                    const std::string label = (mode == "core-dram" && a.layers > 0) ? "core-" + std::to_string(a.layers) + "L"
                                              : mode == "token" ? "token-d" + std::to_string(a.d_model) : mode;
                    rows.push_back({k.cfg, k.variant, label, k.R, T, rep, mode == "token" ? g_dense.layers : k.L, ns, k.fl, k.by});
                    std::printf("%-6s %-9s %-10s %3d %3d %6d %10.2f %8.2f %8.2f %7.2f\n", k.cfg.c_str(), k.variant.c_str(),
                                label.c_str(), T, rep, mode == "token" ? g_dense.layers : k.L, ns / 1e3, k.fl / ns, k.by / ns,
                                k.fl / k.by);
                    std::fflush(stdout);
                }
            }
        }
        set_variant("base");
        if (mode == "token") g_dense = Dense();   // free the dense weights
    }
    if (!a.no_peak) {   // compute roof for the roofline plot
        std::ofstream fp(a.csv.substr(0, a.csv.rfind('.')) + "_fma_peak_after.csv");
        fp << "simd,threads,gflops\n";
        for (int T : a.threads) {
            const double gf = fma_peak_gflops<NativeV>(T, 0.3);
            fp << NativeV::name << "," << T << "," << gf << "\n";
            std::printf("# FMA peak (%s, registers only): %d threads %.1f GFLOP/s\n", NativeV::name, T, gf);
        }
    }
    std::ofstream f(a.csv);
    f << "variant,simd,llc_mib,d_model,d_state,heads,headdim,weights,config,R,mode,threads,rep,layers,ns_per_step,"
         "flops_per_step,bytes_per_step,flop_per_byte,gflops,gbps\n";
    for (auto & r : rows) {
        f << r.variant << "," << NativeV::name << "," << a.llc_mib << "," << a.d_model << "," << a.d_state << ","
          << (a.d_model * 2 / a.headdim) << "," << a.headdim << "," << (a.bf16 ? "bf16" : "f32") << "," << r.cfg << ","
          << r.R << "," << r.mode << "," << r.threads << "," << r.rep << "," << r.layers << "," << r.ns << ","
          << r.flops << "," << r.bytes << "," << r.flops / r.bytes << "," << r.flops / r.ns << "," << r.bytes / r.ns << "\n";
    }
    std::printf("# wrote %s\n", a.csv.c_str());
    return 0;
}
