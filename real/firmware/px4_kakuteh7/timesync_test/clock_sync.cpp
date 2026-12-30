// PX4's real Timesync.cpp against a companion computer whose crystal runs `ppm` faster or slower. Why: docs/journal/2026-12-30_vio-first.md.
// 500 quick samples at the start (one per 15 ms), then one per second, as uxrce_dds_client.cpp takes them. A sample is wrong by half the
// difference between the way there and the way back; replies slower than 10 ms are thrown away by Timesync itself and asked for again.
// Usage: clock_sync <final alpha> <final beta> <check 0|1>
#include "Timesync.hpp"
#include <random>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static uint64_t g_now;
hrt_abstime hrt_absolute_time() { return g_now; }

struct Out { double max, late, rms, conv; };

// load: mean of the random part of each way, ms. drop: one stretch without any reply, s. wander: ppm the crystal changes over 10 min.
static Out run(double alpha, double beta, double ppm, double load, double drop, double wander, unsigned seed)
{
	std::mt19937 g(seed);
	std::exponential_distribution<double> up(1.0 / load), down(1.0 / (0.5 * load));
	Timesync ts(0, alpha, beta);
	const double base = 1.2; // ms each way: about 100 bytes at 921600 baud
	double t = 1.0, tconv = -1, mx = 0, late = 0, sq = 0; int n = 0;
	auto remote = [&](double x) { return x * (1 + 1e-6 * (ppm + 0.5 * wander * std::min(x, 600.) / 600.)) + 1000.0; };

	while (t < 1200) {
		const double a = base + up(g), b = base + down(g);
		if (drop > 0 && t > 300 && t < 300 + drop) { t += 1; continue; }
		const double t1 = t + (a + b) * 1e-3;
		g_now = (uint64_t)(t1 * 1e6);
		ts.update(g_now, (int64_t)(remote(t + a * 1e-3) * 1e9), (int64_t)(t * 1e6) * 1000);
		const bool ok = a + b < 10;
		if (tconv < 0 && ts.sync_converged()) { tconv = t; }
		if (tconv > 0) {
			// offset() = local - remote; a mean error from (up - down) / 2 cannot be seen by any filter and is not counted
			const double e = ts.offset() * 1e-3 - (t1 - remote(t1)) * 1e3;
			const double bias = -(load - 0.5 * load) / 2 * 0.8;
			const double x = std::abs(e - bias);
			mx = std::max(mx, x); if (t > tconv + 30) { late = std::max(late, x); }
			sq += x * x; n++;
		}
		t = t1 + (tconv < 0 ? 0.012 : ok ? 1.0 : 0.01);
	}
	return {mx, late, std::sqrt(sq / std::max(n, 1)), tconv};
}

int main(int c, char **v)
{
	const double a = atof(v[1]), b = atof(v[2]); double worst = 0;
	struct { const char *name; double ppm, load, drop, wander; } T[] = {
		{"60 ppm, quiet link", 60, 0.5, 0, 0}, {"-60 ppm, quiet link", -60, 0.5, 0, 0}, {"40 ppm, normal link", 40, 1.5, 0, 0},
		{"60 ppm, busy link", 60, 4, 0, 0}, {"60 ppm, crystal warms by 20 ppm", 60, 1.5, 0, 20}, {"60 ppm, 30 s without replies", 60, 1.5, 30, 0},
		{"no drift, busy link", 0, 4, 0, 0}};
	for (auto &k : T) {
		std::vector<double> m, l, r;
		for (unsigned s = 0; s < 40; s++) { Out o = run(a, b, k.ppm, k.load, k.drop, k.wander, s); m.push_back(o.max); l.push_back(o.late); r.push_back(o.rms); }
		std::sort(m.begin(), m.end()); std::sort(l.begin(), l.end()); std::sort(r.begin(), r.end());
		printf("  %-34s largest error, median of 40 runs %5.2f ms, worst run %5.2f ms; rms %.2f ms\n", k.name, m[20], m[39], r[20]);
		worst = std::max(worst, m[39]);
	}
	if (atoi(v[3])) { printf("%s: worst error %.2f ms, limit 3.0 ms\n", worst < 3 ? "PASS" : "FAIL", worst); return worst < 3 ? 0 : 1; }
	return 0;
}
