#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "calibration.h"
#include "test_helpers.h"

using json = nlohmann::json;

static s_membrane_calib_point	pt(uint32_t ctx, uint64_t obs, uint64_t theo)
{
	s_membrane_calib_point	p;

	p.ctx = ctx;
	p.observed_bytes = obs;
	p.theoretical_bytes = theo;
	return (p);
}

static void	test_fit_exact_line(void)
{
	std::vector<s_membrane_calib_point>	pts = {pt(512, 1000 + 512 * 30, 0),
		pt(1024, 1000 + 1024 * 30, 0), pt(2048, 1000 + 2048 * 30, 0)};
	double								a = 0;
	double								b = 0;
	std::string							err;

	TEST_ASSERT(membrane_calib_fit(pts, &a, &b, &err), "exact line fits");
	TEST_ASSERT(std::fabs(b - 30) < 1e-6 && std::fabs(a - 1000) < 1e-3,
		"recovers intercept and slope");
}

static void	test_fit_covers_every_point(void)
{
	/* Noisy: the least-squares line passes below the middle point; the
	 * intercept must be raised so no measurement is above the line. */
	std::vector<s_membrane_calib_point>	pts = {pt(512, 20000, 0),
		pt(1024, 60000, 0), pt(2048, 70000, 0), pt(4096, 140000, 0)};
	double								a = 0;
	double								b = 0;
	std::string							err;

	TEST_ASSERT(membrane_calib_fit(pts, &a, &b, &err), "noisy data fits");
	for (const auto &p : pts)
		TEST_ASSERT(a + b * p.ctx >= (double)p.observed_bytes - 1e-6,
			"fit is never below a measured point");
}

static void	test_fit_rejects_bad_data(void)
{
	double		a = 0;
	double		b = 0;
	std::string	err;

	TEST_ASSERT(!membrane_calib_fit({pt(512, 100, 0)}, &a, &b, &err),
		"one point is not enough");
	TEST_ASSERT(!membrane_calib_fit({pt(512, 100, 0), pt(512, 200, 0)}, &a, &b,
		&err), "two points at the same context are not enough");
	TEST_ASSERT(!membrane_calib_fit({pt(512, 900000, 0), pt(4096, 100, 0)},
		&a, &b, &err), "memory shrinking with context is rejected");
}

static void	test_estimate_never_below_theoretical(void)
{
	s_membrane_calib_entry	e;

	e.base_bytes = 1000;
	e.per_token_bytes = 10;
	e.margin = 1.10;
	TEST_ASSERT(membrane_calib_estimate(e, 100, 0) == 2200, "(1000+1000)*1.1");
	TEST_ASSERT(membrane_calib_estimate(e, 100, 5000) == 5000,
		"floored at the theoretical figure");
	e.per_token_bytes = 1e30;
	TEST_ASSERT(membrane_calib_estimate(e, 1000000, 77) == 77,
		"absurd values fall back to theoretical");
}

static void	test_evaluate_reports_underestimates(void)
{
	/* Observed = 2 MiB + 60 KiB/token; the theoretical figure only counts
	 * 28 KiB/token (KV), like the v1.3 server estimate. */
	std::vector<s_membrane_calib_point>	all;

	for (uint32_t c : {512u, 1024u, 2048u, 4096u})
		all.push_back(pt(c, 2097152 + (uint64_t)c * 61440,
			(uint64_t)c * 28672));
	json	ev = membrane_calib_evaluate({all[0], all[2]}, {all[1], all[3]},
		1.10);

	TEST_ASSERT(ev["ok"] == true, "evaluation ran");
	TEST_ASSERT(ev["theoretical"]["underestimates"] == 2,
		"theoretical underestimates both held-out points");
	TEST_ASSERT(ev["calibrated"]["underestimates"] == 0,
		"calibrated covers both held-out points");
	TEST_ASSERT(ev["calibrated"]["mean_rel_error"].get<double>() < 0.11,
		"calibrated error is about the 10% margin");
}

static void	test_key_diff(void)
{
	s_membrane_calib_key	a;
	s_membrane_calib_key	b;

	a.cpu = "AMD Ryzen 7 260";
	a.model_path = "/m/q.gguf";
	a.model_bytes = 10;
	a.membrane_version = "1.3.0";
	a.backend = "CPU";
	b = a;
	TEST_ASSERT(membrane_calib_key_diff(a, b).empty(), "same key matches");
	b.model_mtime_ns = 5;
	TEST_ASSERT(membrane_calib_key_diff(a, b).find("model file changed")
		!= std::string::npos, "model change detected");
	b = a;
	b.gpu_layers = 28;
	TEST_ASSERT(membrane_calib_key_diff(a, b).find("GPU offload")
		!= std::string::npos, "offload change detected");
	b = a;
	b.membrane_version = "1.3.1";
	TEST_ASSERT(!membrane_calib_key_diff(a, b).empty(), "update detected");
	b = a;
	b.ram_gib = 32;
	TEST_ASSERT(!membrane_calib_key_diff(a, b).empty(), "RAM change detected");
}

static void	test_store_roundtrip_and_rejects(void)
{
	std::string							path = std::string(getenv("TEMP")
		? getenv("TEMP") : "/tmp") + "/membrane-test-calibration.json";
	s_membrane_calib_entry				e;
	std::vector<s_membrane_calib_entry>	back;
	bool								present = false;
	std::string							err;

	e.key.model_path = "/m/q.gguf";
	e.key.cpu = "cpu";
	e.measured_at = "2026-12-17T00:00:00Z";
	e.points = {pt(512, 100, 50), pt(2048, 400, 200)};
	e.base_bytes = 1;
	e.per_token_bytes = 0.2;
	TEST_ASSERT(membrane_calibration_save(path, {e}, &err), "save");
	TEST_ASSERT(membrane_calibration_load(path, &back, &present, &err)
		&& present && back.size() == 1, "load");
	TEST_ASSERT(back[0].points.size() == 2 && back[0].key.cpu == "cpu"
		&& back[0].per_token_bytes == 0.2, "round trip keeps values");

	FILE	*f = fopen(path.c_str(), "w");

	fputs("{\"schema_version\": 1, \"entries\": [{\"key\": {}}]}", f);
	fclose(f);
	TEST_ASSERT(!membrane_calibration_load(path, &back, &present, &err),
		"incomplete entry rejected");
	f = fopen(path.c_str(), "w");
	fputs("{\"schema_version\": 2, \"entries\": []}", f);
	fclose(f);
	TEST_ASSERT(!membrane_calibration_load(path, &back, &present, &err),
		"unknown schema rejected");
	remove(path.c_str());
	TEST_ASSERT(membrane_calibration_load(path, &back, &present, &err)
		&& !present && back.empty(), "missing file = no calibration");
}

int	main(void)
{
	test_fit_exact_line();
	test_fit_covers_every_point();
	test_fit_rejects_bad_data();
	test_estimate_never_below_theoretical();
	test_evaluate_reports_underestimates();
	test_key_diff();
	test_store_roundtrip_and_rejects();
	printf("test_calibration: all passed\n");
	return (0);
}
