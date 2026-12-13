// Is our Mamba-2 step a fair baseline? Compare it with llama.cpp's own Mamba-2 operator, ggml SSM_SCAN (ggml from
// llama.cpp 2bc46ba, CPU backend), on one decode token at the bonus state size (64 heads x 64 x 128 fp32 = 2 MiB).
//
//   1. correctness: one decode step of our m2 core (D = 0: ggml's op has no skip term) vs SSM_SCAN on the same inputs
//   2. time per layer: state cache-resident (1 layer) and states in DRAM (cycling L layers), our kernel vs a ggml
//      graph of L SSM_SCAN nodes, timed round-robin in each repetition.
// Note: SSM_SCAN writes the new state to its output tensor, not in place (llama.cpp then copies it back into the
// cache with a separate GGML_OP_CPY, not timed here); our kernel updates the state in place.
//
//   ggml_ssm_scan_cmp [--threads 1,2,4,8] [--reps 5] [--min-time 0.25] [--layers 66] [--csv out.csv]
#include "ssm.h"

#include "ggml-cpu.h"
#include "ggml.h"

static std::mt19937 rng(11);
static void rnd(float * p, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (size_t i = 0; i < n; i++) p[i] = d(rng);
}

static const int H = 64, P = 64, N = 128;

struct GG {   // ggml graph with L independent SSM_SCAN nodes (one per layer)
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    std::vector<ggml_tensor *> s, x, dt, A, B, C, y;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    int planned_threads = 0;
};

static GG build_ggml(int L) {
    GG g;
    const size_t per = sizeof(float) * ((size_t) N * P * H * 2 + (size_t) P * H * 2 + H * 2 + 2 * N);
    ggml_init_params ip = {per * L + (size_t) L * 16 * ggml_tensor_overhead() + ggml_graph_overhead() + (8 << 20), nullptr, false};
    g.ctx = ggml_init(ip);
    g.gf = ggml_new_graph(g.ctx);
    ggml_tensor * ids = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 1);
    ((int32_t *) ids->data)[0] = 0;
    for (int l = 0; l < L; l++) {
        auto s = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, N, P, H, 1);
        auto x = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, P, H, 1, 1);
        auto dt = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, H, 1, 1);
        auto A = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, H);
        auto B = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, N, 1, 1, 1);
        auto C = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, N, 1, 1, 1);
        rnd((float *) s->data, ggml_nelements(s), -1, 1);
        rnd((float *) x->data, ggml_nelements(x), -1, 1);
        rnd((float *) dt->data, ggml_nelements(dt), -5, -2);   // raw dt: the op applies softplus itself
        rnd((float *) A->data, ggml_nelements(A), -8, -1);
        rnd((float *) B->data, ggml_nelements(B), -1, 1);
        rnd((float *) C->data, ggml_nelements(C), -1, 1);
        auto y = ggml_ssm_scan(g.ctx, s, x, dt, A, B, C, ids, 1);
        ggml_build_forward_expand(g.gf, y);
        g.s.push_back(s); g.x.push_back(x); g.dt.push_back(dt); g.A.push_back(A); g.B.push_back(B); g.C.push_back(C);
        g.y.push_back(y);
    }
    return g;
}

static void compute(GG & g, int threads) {
    if (g.planned_threads != threads) {
        g.plan = ggml_graph_plan(g.gf, threads, nullptr);
        g.work.assign(g.plan.work_size + 1, 0);
        g.plan.work_data = g.work.data();
        g.planned_threads = threads;
    }
    ggml_graph_compute(g.gf, &g.plan);
}

// our Mamba-2 core on the same inputs as layer l of the graph (D = 0)
struct Ours {
    M2Config c;
    M2Weights w;
    std::vector<M2State> st;
    std::vector<M2Scratch> sc;
};
static Ours build_ours(const GG & g) {
    Ours o;
    o.c = m2_config(H * P / 2, N, P);
    o.w.D.assign(H, 0.0f);
    const int L = (int) g.s.size();
    o.st.resize(L);
    o.sc.resize(L);
    for (int l = 0; l < L; l++) {
        m2_alloc(o.c, o.st[l], o.sc[l]);
        std::memcpy(o.st[l].ssm.data(), g.s[l]->data, ggml_nbytes(g.s[l]));
        const float * x = (const float *) g.x[l]->data;
        std::copy(x, x + o.c.d_inner, o.sc[l].xbc.begin());
        std::memcpy(o.sc[l].xbc.data() + o.c.d_inner, g.B[l]->data, sizeof(float) * N);
        std::memcpy(o.sc[l].xbc.data() + o.c.d_inner + N, g.C[l]->data, sizeof(float) * N);
        for (int h = 0; h < H; h++) {
            o.sc[l].dt[h] = softplus_f(((const float *) g.dt[l]->data)[h]);
            o.sc[l].dA[h] = std::exp(o.sc[l].dt[h] * ((const float *) g.A[l]->data)[h]);
        }
    }
    return o;
}

static std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> o;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, d)) if (!t.empty()) o.push_back(t);
    return o;
}

int main(int argc, char ** argv) {
    std::vector<int> threads;
    int reps = 5, layers = 66;
    double min_time = 0.25;
    std::string csv = "ggml_ssm_scan_cmp.csv";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--threads") for (auto & t : split(v, ',')) threads.push_back(std::stoi(t));
        else if (k == "--reps") reps = std::stoi(v);
        else if (k == "--min-time") min_time = std::stod(v);
        else if (k == "--layers") layers = std::stoi(v);
        else if (k == "--csv") csv = v;
    }
    if (threads.empty()) threads = {1};

    {   // 1. correctness, one token
        GG g = build_ggml(1);
        Ours o = build_ours(g);
        compute(g, 1);
        set_threads(1);
        m2_core_step<NativeV>(o.c, o.w, o.st[0], o.sc[0]);
        const float * gy = (const float *) g.y[0]->data;   // y, then the final state
        const float * gs = gy + (size_t) P * H;
        double e = 0, den = 0, es = 0, dens = 0;
        for (int i = 0; i < o.c.d_inner; i++) {
            e = std::max(e, (double) std::fabs(gy[i] - o.sc[0].y[i]));
            den = std::max(den, (double) std::fabs(gy[i]));
        }
        for (size_t i = 0; i < o.st[0].ssm.size(); i++) {
            es = std::max(es, (double) std::fabs(gs[i] - o.st[0].ssm[i]));
            dens = std::max(dens, (double) std::fabs(gs[i]));
        }
        const double err = std::max(e / den, es / dens);
        std::printf("RESULT our Mamba-2 step vs ggml SSM_SCAN (one decode token, 64 x 64 x 128): max rel.err %.2e  %s\n", err,
                    err <= 1e-5 ? "PASS" : "FAIL");
        ggml_free(g.ctx);
    }

    // 2. timing
    std::ofstream f(csv);
    f << "impl,mode,layers,threads,rep,us_per_layer\n";
    std::printf("%-10s %-10s %6s %4s %4s %12s\n", "impl", "mode", "layers", "thr", "rep", "us/layer");
    for (const std::string mode : {"core-cache", "core-dram"}) {
        const int L = mode == "core-cache" ? 1 : layers;
        GG g = build_ggml(L);
        Ours o = build_ours(g);
        for (int T : threads) {
            set_threads(T);
            for (int rep = 1; rep <= reps; rep++) {
                for (int which = 0; which < 2; which++) {
                    const bool ggml_first = rep % 2 == 1;
                    const bool is_ggml = (which == 0) == ggml_first;   // alternate which runs first
                    auto run = [&]() {
                        if (is_ggml) compute(g, T);
                        else for (int l = 0; l < L; l++) m2_core_step<NativeV>(o.c, o.w, o.st[l], o.sc[l]);
                    };
                    run(); run();   // warm-up
                    long n = 0;
                    double t0 = now_s(), el = 0;
                    while (el < min_time || n < 2) { run(); n++; el = now_s() - t0; }
                    const double us = el / n / L * 1e6;
                    const char * impl = is_ggml ? "ggml" : "ours";
                    f << impl << "," << mode << "," << L << "," << T << "," << rep << "," << us << "\n";
                    std::printf("%-10s %-10s %6d %4d %4d %12.2f\n", impl, mode.c_str(), L, T, rep, us);
                    std::fflush(stdout);
                }
            }
        }
        ggml_free(g.ctx);
    }
    std::printf("# wrote %s\n", csv.c_str());
    return 0;
}
