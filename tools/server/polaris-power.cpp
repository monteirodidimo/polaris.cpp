// Polaris power governor (D-76). See polaris-power.h.
#include "polaris-power.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

void polaris_power_shutdown();
void polaris_power_crash();

namespace {

enum state_t { ST_UNKNOWN = -1, ST_IDLE = 0, ST_PREFILL = 1, ST_DECODE = 2 };
constexpr int MAX_CPU = 256;

static bool env_on(const char * n) { const char * e = getenv(n); return e && strcmp(e, "1") == 0; }

struct gov {
    bool gpu = false, cpu = false, enabled = false, verbose = false;
    int  fd_level = -1, fd_sclk = -1, fd_mclk = -1, fd_prof = -1;
    int  sclk_top = 0, mclk_top = 0, decode_sclk = -1, idle_ms = 30000;
    int  prof_idle = 2, prof_work = 5, prof_prev = -1;   // POWER_SAVING / COMPUTE
    char prev_level[32] = "auto";
    char b_idle_s[8], b_idle_m[8], b_top_s[8], b_top_m[8], b_dec_s[8], b_prof_idle[4], b_prof_work[4], b_prof_prev[4];
    // CPU: per-cpu scaling_governor fds + the governor found at init (restored on work/exit)
    int  ncpu = 0, fd_gov[MAX_CPU];
    char prev_gov[32] = "performance";
    char idle_gov[32] = "powersave";
    std::atomic<int>       cur{ST_UNKNOWN};
    std::atomic<long long> last_ms{0};
    std::atomic<bool>      manual{false}, cpu_low{false};
    std::mutex             mu;
    std::condition_variable cv;
    bool                   stop = false;
    std::thread            wd;
    std::once_flag         once;

    static long long now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static void put(int fd, const char * s) { // async-signal-safe
        if (fd >= 0) { ssize_t r = pwrite(fd, s, strlen(s), 0); (void) r; }
    }
    static int count_states(const std::string & path) {
        FILE * f = fopen(path.c_str(), "r");
        if (!f) return 0;
        int n = 0; char line[256];
        while (fgets(line, sizeof line, f)) if (strchr(line, ':')) n++;
        fclose(f);
        return n;
    }
    static int active_profile(const std::string & path) { // line like "  1 3D_FULL_SCREEN *: ..."
        FILE * f = fopen(path.c_str(), "r");
        if (!f) return -1;
        int r = -1, n; char line[256];
        while (fgets(line, sizeof line, f)) {
            char * st = strchr(line, '*'), * col = strchr(line, ':');
            if (st && col && st < col && sscanf(line, " %d", &n) == 1) { r = n; break; }
        }
        fclose(f);
        return r;
    }
    void log(const char * m, long long us = -1) {
        if (!verbose) return;
        if (us >= 0) fprintf(stderr, "polaris-power: %s (%lld us)\n", m, us);
        else         fprintf(stderr, "polaris-power: %s\n", m);
    }

    void cpu_set(const char * g) { for (int i = 0; i < ncpu; i++) put(fd_gov[i], g); }
    void restore_raw() { // also from the crash handler (raw writes only)
        if (cpu && cpu_low.load()) { cpu_set(prev_gov); cpu_low.store(false); }
        if (gpu && manual.load()) {
            if (fd_prof >= 0 && prof_prev >= 0) put(fd_prof, b_prof_prev);
            put(fd_level, prev_level);
            manual.store(false);
        }
    }

    bool init_gpu() {
        std::string dev;
        if (const char * d = getenv("POLARIS_POWER_DEV")) dev = d;
        else for (int i = 0; i < 4; i++) {
            std::string c = "/sys/class/drm/card" + std::to_string(i) + "/device";
            if (access((c + "/pp_dpm_sclk").c_str(), W_OK) == 0) { dev = c; break; }
        }
        if (dev.empty() || access((dev + "/power_dpm_force_performance_level").c_str(), W_OK) != 0 ||
            access((dev + "/pp_dpm_sclk").c_str(), W_OK) != 0 || access((dev + "/pp_dpm_mclk").c_str(), W_OK) != 0) {
            fprintf(stderr, "polaris-power: GPU sysfs not writable (%s), GPU governor disabled\n", dev.empty() ? "no card" : dev.c_str());
            return false;
        }
        int ns = count_states(dev + "/pp_dpm_sclk"), nm = count_states(dev + "/pp_dpm_mclk");
        if (ns < 2 || nm < 2) { fprintf(stderr, "polaris-power: cannot parse dpm states, GPU governor disabled\n"); return false; }
        sclk_top = ns - 1; mclk_top = nm - 1;
        if (const char * s = getenv("POLARIS_POWER_DECODE_SCLK")) decode_sclk = atoi(s);
        if (decode_sclk < 0 || decode_sclk > sclk_top) decode_sclk = sclk_top;
        fd_level = open((dev + "/power_dpm_force_performance_level").c_str(), O_RDWR);
        fd_sclk  = open((dev + "/pp_dpm_sclk").c_str(), O_WRONLY);
        fd_mclk  = open((dev + "/pp_dpm_mclk").c_str(), O_WRONLY);
        if (fd_level < 0 || fd_sclk < 0 || fd_mclk < 0) { fprintf(stderr, "polaris-power: open failed, GPU governor disabled\n"); return false; }
        ssize_t r = pread(fd_level, prev_level, sizeof prev_level - 1, 0);
        if (r <= 0) strcpy(prev_level, "auto"); else { prev_level[r] = 0; prev_level[strcspn(prev_level, "\r\n")] = 0; }
        if (!strcmp(prev_level, "manual")) strcpy(prev_level, "auto");
        // power profile (best effort; only meaningful in manual level)
        if (access((dev + "/pp_power_profile_mode").c_str(), W_OK) == 0) {
            prof_prev = active_profile(dev + "/pp_power_profile_mode");
            fd_prof = open((dev + "/pp_power_profile_mode").c_str(), O_WRONLY);
            if (const char * s = getenv("POLARIS_POWER_PROF_IDLE")) prof_idle = atoi(s);
            if (const char * s = getenv("POLARIS_POWER_PROF_WORK")) prof_work = atoi(s);
            if (prof_idle < 0 || prof_idle > 9) prof_idle = 2;
            if (prof_work < 0 || prof_work > 9) prof_work = 5;
            snprintf(b_prof_idle, sizeof b_prof_idle, "%d", prof_idle);
            snprintf(b_prof_work, sizeof b_prof_work, "%d", prof_work);
            snprintf(b_prof_prev, sizeof b_prof_prev, "%d", prof_prev);
        }
        snprintf(b_idle_s, sizeof b_idle_s, "0"); snprintf(b_idle_m, sizeof b_idle_m, "0");
        snprintf(b_top_s, sizeof b_top_s, "%d", sclk_top); snprintf(b_top_m, sizeof b_top_m, "%d", mclk_top);
        snprintf(b_dec_s, sizeof b_dec_s, "%d", decode_sclk);
        fprintf(stderr, "polaris-power: GPU on (prev=%s prof=%d sclk_top=%d mclk_top=%d decode_sclk=%d)\n", prev_level, prof_prev, sclk_top, mclk_top, decode_sclk);
        return true;
    }

    bool init_cpu() {
        for (int i = 0; i < MAX_CPU; i++) {
            std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/scaling_governor";
            if (access(p.c_str(), F_OK) != 0) { if (i > 0 && access(("/sys/devices/system/cpu/cpu" + std::to_string(i)).c_str(), F_OK) != 0) break; continue; }
            if (access(p.c_str(), W_OK) != 0) { fprintf(stderr, "polaris-power: %s not writable, CPU governor disabled\n", p.c_str()); return false; }
            if (ncpu == 0) {
                FILE * f = fopen(p.c_str(), "r");
                if (f) { if (fgets(prev_gov, sizeof prev_gov, f)) prev_gov[strcspn(prev_gov, "\r\n")] = 0; fclose(f); }
            }
            fd_gov[ncpu] = open(p.c_str(), O_WRONLY);
            if (fd_gov[ncpu] < 0) return false;
            ncpu++;
        }
        if (ncpu == 0) { fprintf(stderr, "polaris-power: no cpufreq, CPU governor disabled\n"); return false; }
        if (const char * s = getenv("POLARIS_POWER_CPU_IDLE_GOV")) snprintf(idle_gov, sizeof idle_gov, "%s", s);
        fprintf(stderr, "polaris-power: CPU on (%d cpus prev=%s idle=%s)\n", ncpu, prev_gov, idle_gov);
        return true;
    }

    void init() {
        gpu = env_on("POLARIS_POWER_GOV"); cpu = env_on("POLARIS_POWER_CPU");
        if (!gpu && !cpu) return;
        verbose = getenv("POLARIS_POWER_LOG") && strcmp(getenv("POLARIS_POWER_LOG"), "0") != 0;
        if (const char * s = getenv("POLARIS_POWER_IDLE_MS")) { int v = atoi(s); if (v > 0) idle_ms = v; }
        if (gpu && !init_gpu()) gpu = false;
        if (cpu && !init_cpu()) cpu = false;
        if (!gpu && !cpu) return;
        enabled = true;
        std::atexit([]() { polaris_power_shutdown(); });
        for (int sg : {SIGSEGV, SIGABRT, SIGBUS, SIGFPE, SIGILL}) {
            struct sigaction sa; memset(&sa, 0, sizeof sa);
            sa.sa_handler = [](int s) { polaris_power_crash(); signal(s, SIG_DFL); raise(s); };
            sa.sa_flags = SA_RESETHAND;
            sigaction(sg, &sa, nullptr);
        }
        last_ms.store(now_ms());
        wd = std::thread([this]() { watchdog(); });
        fprintf(stderr, "polaris-power: enabled idle_ms=%d\n", idle_ms);
    }

    void apply(int st) { // caller holds mu
        auto t0 = std::chrono::steady_clock::now();
        if (st == ST_IDLE) {
            if (gpu) {
                if (!manual.load()) { put(fd_level, "manual"); manual.store(true); }
                put(fd_sclk, b_idle_s); put(fd_mclk, b_idle_m);
                if (fd_prof >= 0) put(fd_prof, b_prof_idle);
            }
            if (cpu) { cpu_set(idle_gov); cpu_low.store(true); }
        } else {
            if (cpu && cpu_low.load()) { cpu_set(prev_gov); cpu_low.store(false); }  // CPU first: cheap, overlaps GPU ramp
            if (gpu) {
                if (!manual.load()) { put(fd_level, "manual"); manual.store(true); }
                if (fd_prof >= 0) put(fd_prof, b_prof_work);
                put(fd_mclk, b_top_m);                                              // memory first
                put(fd_sclk, st == ST_PREFILL ? b_top_s : b_dec_s);
            }
        }
        cur.store(st);
        long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        static const char * nm[] = {"idle", "prefill", "decode"};
        log(nm[st], us);
    }

    void work(int st) {
        last_ms.store(now_ms(), std::memory_order_relaxed);
        if (cur.load(std::memory_order_relaxed) == st) return;
        std::lock_guard<std::mutex> lk(mu);
        if (cur.load() != st) apply(st);
    }

    void watchdog() {
        std::unique_lock<std::mutex> lk(mu);
        while (!stop) {
            cv.wait_for(lk, std::chrono::milliseconds(500));
            if (stop) break;
            if (cur.load() != ST_IDLE && now_ms() - last_ms.load() >= idle_ms) apply(ST_IDLE);
        }
    }

    void shutdown() {
        if (!enabled) return;
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        if (wd.joinable()) wd.join();
        std::lock_guard<std::mutex> lk(mu);
        restore_raw();
        log("restored previous state");
        enabled = false;
    }
};

gov & G() { static gov * g = new gov(); return *g; } // leaked on purpose: usable from atexit/crash

} // namespace

void polaris_power_shutdown() { G().shutdown(); }
void polaris_power_crash()    { G().restore_raw(); }

void polaris_power_work(polaris_power_phase phase) {
    gov & g = G();
    std::call_once(g.once, [&]() { g.init(); });
    if (!g.enabled) return;
    g.work(phase == POLARIS_POWER_PREFILL ? ST_PREFILL : ST_DECODE);
}
