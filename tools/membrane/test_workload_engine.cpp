#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "test_helpers.h"
#include "workload_engine.h"

/*
 * v1.3 (Milestones O and P): deterministic tests for size parsing,
 * budgets, the reservation ledger, identity/profile resolution and the
 * scheduler. Scheduler timing uses an injected clock; the few threaded
 * tests only rely on ordering, never on sleeps for correctness.
 */

using json = nlohmann::json;

static uint64_t	sz(const char *s)
{
	uint64_t	v = 0;
	std::string	e;

	TEST_ASSERT(membrane_parse_size(s, &v, &e), s);
	return (v);
}

static void	test_sizes(void)
{
	uint64_t	v;
	std::string	e;

	TEST_ASSERT(sz("4GB") == 4000000000ULL, "GB is decimal");
	TEST_ASSERT(sz("4GiB") == 4294967296ULL, "GiB is binary");
	TEST_ASSERT(sz("1.5GB") == 1500000000ULL, "fractional GB");
	TEST_ASSERT(sz(" 512 mib ") == 536870912ULL, "spaces, case");
	TEST_ASSERT(sz("1048576") == 1048576ULL, "plain bytes");
	TEST_ASSERT(sz("0") == 0, "zero");
	for (const char *bad : {"", "GB", "-1GB", "4XB", "1.5", "1e3", "1.2.3GB",
			"99999999999TiB", "4 GB extra"})
		TEST_ASSERT(!membrane_parse_size(bad, &v, &e) && !e.empty(), bad);
	TEST_ASSERT(membrane_format_size(1536ULL * 1048576ULL) == "1.5 GiB",
		"format");
}

static void	test_budget_json(void)
{
	s_membrane_budget	b;
	std::string			e;

	TEST_ASSERT(membrane_budget_from_json(json::parse(R"({"max_host_ram":"6GB",
		"max_device_memory":3221225472,"reserved_host_ram":"1GB",
		"max_concurrent_requests":2})"), &b, &e), "valid budget");
	TEST_ASSERT(b.max_host_ram_bytes == 6000000000ULL
		&& b.max_device_memory_bytes == 3221225472ULL
		&& b.reserved_host_ram_bytes == 1000000000ULL
		&& b.max_concurrent_requests == 2, "values");
	TEST_ASSERT(!membrane_budget_from_json(json{{"max_ram", "1GB"}}, &b, &e),
		"unknown key");
	TEST_ASSERT(!membrane_budget_from_json(json{{"reserved_host_ram", "1GB"}},
		&b, &e), "reserve without max");
	TEST_ASSERT(!membrane_budget_from_json(json{{"max_host_ram", "1GB"},
		{"reserved_host_ram", "1GB"}}, &b, &e), "reserve >= max");
	TEST_ASSERT(!membrane_budget_from_json(json{{"max_host_ram", -5}}, &b, &e),
		"negative");
	TEST_ASSERT(!membrane_budget_from_json(json{{"max_concurrent_requests",
		1000}}, &b, &e), "out of range");
}

static s_membrane_estimate	est(uint64_t host, uint64_t dev = 0)
{
	s_membrane_estimate	e;

	e.known = true;
	e.host_bytes = host;
	e.device_bytes = dev;
	e.provenance = "estimated";
	return (e);
}

static void	test_ledger_boundaries(void)
{
	membrane_resource_ledger_t	l;
	s_membrane_budget			b;
	std::string					id;
	std::string					id2;

	b.max_host_ram_bytes = 1000;
	b.reserved_host_ram_bytes = 100;
	l.set_budget(b);
	TEST_ASSERT(l.reserve_model("m", est(500)).outcome
		== membrane_admission_t::ADMITTED, "model fits");
	TEST_ASSERT(l.reserve_model("m", est(500)).outcome
		== membrane_admission_t::ADMITTED, "same model is shared");
	{
		uint64_t	h;
		uint64_t	d;

		l.totals(&h, &d);
		TEST_ASSERT(h == 500, "shared weights counted once");
	}
	TEST_ASSERT(l.try_reserve_request("p", est(400), &id).outcome
		== membrane_admission_t::ADMITTED && !id.empty(),
		"exactly at limit (900 = 1000 - 100 headroom) is admitted");
	s_membrane_budget_decision	d = l.try_reserve_request("p", est(1), &id2);

	TEST_ASSERT(d.outcome == membrane_admission_t::QUEUED && id2.empty(),
		"one byte over, but would fit later: queued, nothing reserved");
	TEST_ASSERT(d.reason.find("host RAM") != std::string::npos,
		"reason names the resource");
	TEST_ASSERT(l.try_reserve_request("p", est(401), &id2).outcome
		== membrane_admission_t::REJECTED_BUDGET,
		"never fits even alone: rejected, not queued");
	l.release(id);
	TEST_ASSERT(l.try_reserve_request("p", est(1), &id2).outcome
		== membrane_admission_t::ADMITTED, "fits after release");
	l.release(id2);
	l.release_model("m");
	{
		uint64_t	h;
		uint64_t	dv;

		l.totals(&h, &dv);
		TEST_ASSERT(h == 0 && dv == 0 && l.snapshot().empty(),
			"no leaked reservations");
	}
}

static void	test_ledger_unknown_and_overflow(void)
{
	membrane_resource_ledger_t	l;
	s_membrane_budget			b;
	s_membrane_estimate			unknown;
	std::string					id;

	TEST_ASSERT(l.try_reserve_request("p", unknown, &id).outcome
		== membrane_admission_t::ADMITTED, "no budget: unknown is fine");
	l.release(id);
	b.max_device_memory_bytes = 1 << 30;
	l.set_budget(b);
	TEST_ASSERT(l.try_reserve_request("p", unknown, &id).outcome
		== membrane_admission_t::REJECTED_BUDGET,
		"budget set + unknown estimate: conservative rejection");
	TEST_ASSERT(l.reserve_model("x", unknown).outcome
		== membrane_admission_t::REJECTED_BUDGET, "same for model weights");
	TEST_ASSERT(l.try_reserve_request("p", est(1, UINT64_MAX), &id).outcome
		== membrane_admission_t::REJECTED_BUDGET, "huge request rejected");
	TEST_ASSERT(l.try_reserve_request("p", est(0, 1 << 30), &id).outcome
		== membrane_admission_t::ADMITTED, "device boundary exact");
	l.release(id);
}

static void	test_ledger_concurrent(void)
{
	membrane_resource_ledger_t	l;
	s_membrane_budget			b;
	std::atomic<int>			held{0};
	std::atomic<int>			peak{0};
	std::atomic<int>			admitted{0};
	std::vector<std::thread>	t;

	b.max_host_ram_bytes = 4000;
	l.set_budget(b);
	for (int i = 0; i < 16; ++i)
		t.emplace_back([&]()
		{
			for (int k = 0; k < 200; ++k)
			{
				std::string	id;

				if (l.try_reserve_request("p", est(1000), &id).outcome
					!= membrane_admission_t::ADMITTED)
					continue ;
				int	now = ++held;
				int	p = peak.load();

				while (now > p && !peak.compare_exchange_weak(p, now))
					;
				admitted++;
				--held;
				l.release(id);
			}
		});
	for (auto &x : t)
		x.join();
	TEST_ASSERT(peak.load() <= 4, "check-and-reserve is atomic: never more "
		"than 4 x 1000 in a 4000 budget");
	TEST_ASSERT(admitted.load() > 0, "some were admitted");
	TEST_ASSERT(l.snapshot().empty(), "all released");
}

static std::string	fake_hash(const std::string &k)
{
	std::string	h(64, '0');

	for (size_t i = 0; i < k.size() && i < 64; ++i)
		h[i] = "0123456789abcdef"[(unsigned char)k[i] % 16];
	return (h);
}

static void	test_identity(void)
{
	s_membrane_workload_config	cfg;
	s_membrane_identity			id;
	std::string					e;
	json						j = {{"clients", {{{"name", "editor"},
		{"key_sha256", fake_hash("secret-key")}, {"profile", "interactive"}}}},
		{"profiles", {{{"name", "nightly"}, {"priority", 1},
			{"max_concurrency", 1}}}}};

	TEST_ASSERT(membrane_workload_config_from_json(j, &cfg, &e), e.c_str());
	TEST_ASSERT(membrane_resolve_identity(cfg, "", "", fake_hash, &id, &e)
		&& id.profile == "default" && id.client.empty(), "anonymous default");
	TEST_ASSERT(membrane_resolve_identity(cfg, "", "background", fake_hash,
		&id, &e) && id.profile == "background", "anonymous may lower");
	TEST_ASSERT(!membrane_resolve_identity(cfg, "", "interactive", fake_hash,
		&id, &e), "anonymous may not raise priority by header");
	TEST_ASSERT(membrane_resolve_identity(cfg, "secret-key", "", fake_hash,
		&id, &e) && id.client == "editor" && id.profile == "interactive",
		"configured key -> its profile");
	TEST_ASSERT(membrane_resolve_identity(cfg, "wrong-key", "", fake_hash,
		&id, &e) && id.client.empty() && id.profile == "default",
		"unknown key is anonymous (v1.2 tolerated any Authorization header)");
	TEST_ASSERT(membrane_resolve_identity(cfg, "secret-key", "nightly",
		fake_hash, &id, &e) && id.profile == "nightly", "client may lower");
	TEST_ASSERT(!membrane_resolve_identity(cfg, "", "nope", fake_hash, &id,
		&e), "unknown profile");
	TEST_ASSERT(!membrane_workload_config_from_json(json{{"profiles",
		{{{"name", "batch"}}}}}, &cfg, &e), "builtin name reuse rejected");
	TEST_ASSERT(!membrane_workload_config_from_json(json{{"clients",
		{{{"name", "a"}, {"key_sha256", "plain-key"}, {"profile",
			"default"}}}}}, &cfg, &e), "raw key instead of hash rejected");
	TEST_ASSERT(!membrane_workload_config_from_json(json{{"clients",
		{{{"name", "a"}, {"key_sha256", fake_hash("k")}, {"profile",
			"ghost"}}}}}, &cfg, &e), "unknown client profile rejected");
	TEST_ASSERT(!membrane_workload_config_from_json(json{{"extra", 1}}, &cfg,
		&e), "unknown top-level key rejected");
}

static void	test_pick(void)
{
	std::vector<s_membrane_sched_waiter>	w = {
		{1, "background", 10, 0, 0}, {2, "interactive", 100, 500, 0},
		{3, "interactive", 100, 600, 0}};
	std::map<std::string, int>				run;
	std::map<std::string, int>				lim = {{"background", 1}};

	TEST_ASSERT(membrane_sched_pick(w, run, lim, 1000, 1000) == 1,
		"higher priority first; FIFO-ish among equal (seq 2 waited longer)");
	w.erase(w.begin() + 1);
	w.erase(w.begin() + 1);
	w.push_back({4, "interactive", 100, 100000, 0});
	TEST_ASSERT(membrane_sched_pick(w, run, lim, 100000, 1000) == 0,
		"aging: background waiting 100 s outranks a new interactive request");
	run["background"] = 1;
	TEST_ASSERT(membrane_sched_pick(w, run, lim, 100000, 1000) == 1,
		"a profile at its concurrency limit is skipped");
	std::vector<s_membrane_sched_waiter>	tie = {{7, "a", 50, 0, 0},
		{5, "b", 50, 0, 0}};

	TEST_ASSERT(membrane_sched_pick(tie, {}, {}, 0, 1000) == 1,
		"ties go to the earliest arrival");
	TEST_ASSERT(membrane_sched_pick({}, {}, {}, 0, 1000) == -1, "empty");
}

static std::atomic<int64_t>	g_now{0};

static int64_t	fake_now(void)
{
	return (g_now.load());
}

static void	wait_until(const std::function<bool(void)> &cond)
{
	for (int i = 0; i < 4000 && !cond(); ++i)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	TEST_ASSERT(cond(), "condition reached");
}

static void	test_scheduler_priority_and_release(void)
{
	membrane_scheduler_t	s(1, 1000, fake_now);
	std::vector<std::string>	order;
	std::mutex				om;

	s.set_profiles(membrane_builtin_profiles());
	TEST_ASSERT(s.acquire("default", 0, nullptr)
		== membrane_sched_result_t::GRANTED, "first request runs");
	std::thread	bg([&]()
	{
		TEST_ASSERT(s.acquire("background", 0, nullptr)
			== membrane_sched_result_t::GRANTED, "bg eventually");
		{ std::lock_guard<std::mutex> g(om); order.push_back("background"); }
		s.release("background");
	});
	wait_until([&]() { return (s.snapshot()["queued"].size() == 1); });
	std::thread	ia([&]()
	{
		TEST_ASSERT(s.acquire("interactive", 0, nullptr)
			== membrane_sched_result_t::GRANTED, "ia eventually");
		{ std::lock_guard<std::mutex> g(om); order.push_back("interactive"); }
		s.release("interactive");
	});
	wait_until([&]() { return (s.snapshot()["queued"].size() == 2); });
	s.release("default");
	bg.join();
	ia.join();
	TEST_ASSERT(order.size() == 2 && order[0] == "interactive",
		"interactive overtakes earlier background work at the next slot");
	TEST_ASSERT(s.snapshot()["running"] == 0, "all slots released");
}

static void	test_scheduler_deadline_cancel_queue_shutdown(void)
{
	membrane_scheduler_t	s(1, 1000, fake_now);
	std::atomic<bool>		cancel{false};
	std::vector<s_membrane_profile>	p = membrane_builtin_profiles();

	for (auto &x : p)
		if (x.name == "background")
			x.queue_limit = 1;
	s.set_profiles(p);
	g_now = 1000;
	TEST_ASSERT(s.acquire("default", 0, nullptr)
		== membrane_sched_result_t::GRANTED, "slot taken");
	std::thread	dl([&]()
	{
		TEST_ASSERT(s.acquire("background", 5000, nullptr)
			== membrane_sched_result_t::DEADLINE, "deadline while queued");
	});
	wait_until([&]() { return (s.snapshot()["queued"].size() == 1); });
	TEST_ASSERT(s.acquire("background", 0, nullptr)
		== membrane_sched_result_t::QUEUE_FULL, "bounded per-profile queue");
	g_now = 6000;
	dl.join();
	TEST_ASSERT(s.snapshot()["queued"].empty(), "expired waiter removed");
	std::thread	cn([&]()
	{
		TEST_ASSERT(s.acquire("default", 0, [&]() { return (cancel.load()); })
			== membrane_sched_result_t::CANCELLED, "cancelled while queued");
	});
	wait_until([&]() { return (s.snapshot()["queued"].size() == 1); });
	cancel = true;
	cn.join();
	std::thread	sd([&]()
	{
		TEST_ASSERT(s.acquire("default", 0, nullptr)
			== membrane_sched_result_t::SHUTDOWN, "shutdown wakes waiters");
	});
	wait_until([&]() { return (s.snapshot()["queued"].size() == 1); });
	s.shutdown();
	sd.join();
	TEST_ASSERT(s.acquire("default", 0, nullptr)
		== membrane_sched_result_t::SHUTDOWN, "no admission after shutdown");
	s.release("default");
}

static void	test_scheduler_global_capacity(void)
{
	membrane_scheduler_t		s(2, 1000, fake_now);
	std::atomic<int>			running{0};
	std::atomic<int>			peak{0};
	std::atomic<int>			bg_running{0};
	std::atomic<int>			bg_peak{0};
	std::vector<std::thread>	t;

	s.set_profiles(membrane_builtin_profiles());
	for (int i = 0; i < 24; ++i)
		t.emplace_back([&, i]()
		{
			const char	*prof = i % 3 == 0 ? "background" : (i % 3 == 1
				? "interactive" : "default");

			TEST_ASSERT(s.acquire(prof, 0, nullptr)
				== membrane_sched_result_t::GRANTED, "granted");
			int	now = ++running;
			int	p = peak.load();

			while (now > p && !peak.compare_exchange_weak(p, now))
				;
			if (i % 3 == 0)
			{
				int	b = ++bg_running;
				int	bp = bg_peak.load();

				while (b > bp && !bg_peak.compare_exchange_weak(bp, b))
					;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
			if (i % 3 == 0)
				--bg_running;
			--running;
			s.release(prof);
		});
	for (auto &x : t)
		x.join();
	TEST_ASSERT(peak.load() <= 2, "global capacity 2 is never exceeded");
	TEST_ASSERT(bg_peak.load() <= 1, "background max_concurrency 1 holds");
	TEST_ASSERT(s.snapshot()["running"] == 0, "all released");
}

/* ---------------- Milestone R ---------------- */

static s_membrane_route_candidate	rc(const char *name, bool inst,
										uint64_t ctx, uint64_t bytes)
{
	s_membrane_route_candidate	c;

	c.name = name;
	c.installed = inst;
	c.max_context = ctx;
	c.size_known = bytes > 0;
	c.host_bytes = bytes;
	return (c);
}

static void	test_route_select(void)
{
	s_membrane_budget	none;
	s_membrane_budget	ram;

	ram.max_host_ram_bytes = 2000;
	std::vector<s_membrane_route_candidate>	c = {rc("a", false, 0, 100),
		rc("b", true, 512, 100), rc("c", true, 8192, 5000),
		rc("d", true, 8192, 1000)};

	/* Not installed, then too little context, then the first that fits. */
	s_membrane_route_choice	r = membrane_route_select(c, 1000, none, 0, 0);

	TEST_ASSERT(r.index == 2, "no budget: c is the first eligible");
	TEST_ASSERT(r.candidates[0]["reason"] == "not installed", "a: reason");
	TEST_ASSERT(r.candidates[1]["reason"].get<std::string>().find("context")
		!= std::string::npos, "b: context reason");
	TEST_ASSERT(r.candidates[3]["eligible"] == false, "only one is chosen");
	r = membrane_route_select(c, 1000, ram, 2000, 0);
	TEST_ASSERT(r.index == 3, "RAM budget: c does not fit, d does");
	/* Deterministic: same input, same answer. */
	TEST_ASSERT(membrane_route_select(c, 1000, ram, 2000, 0).candidates
		== r.candidates, "deterministic");
	/* An already loaded model needs no new headroom. */
	c[2].loaded = true;
	TEST_ASSERT(membrane_route_select(c, 1000, ram, 10, 0).index == 2,
		"a loaded candidate is not re-charged for its weights");
	/* Excluded after a failure in this request. */
	c[2].excluded = true;
	c[2].excluded_reason = "failed in this request: MODEL_LOAD_FAILED";
	r = membrane_route_select(c, 1000, ram, 2000, 0);
	TEST_ASSERT(r.index == 3 && r.candidates[2]["reason"]
		== "failed in this request: MODEL_LOAD_FAILED", "excluded skipped");
	/* Unknown size with a memory budget: not chosen on a guess. */
	std::vector<s_membrane_route_candidate>	u = {rc("x", true, 0, 0)};

	TEST_ASSERT(membrane_route_select(u, 0, ram, 2000, 0).index == -1,
		"unknown size refused under a budget");
	TEST_ASSERT(membrane_route_select(u, 0, none, 0, 0).index == 0,
		"unknown size fine without a budget");
	TEST_ASSERT(membrane_route_select({}, 0, none, 0, 0).index == -1,
		"no candidates");
}

static void	test_profile_routing_config(void)
{
	s_membrane_workload_config	cfg;
	std::string					err;
	json						ok = json::parse(R"({"profiles": [{"name":
		"tr", "priority": 20, "models": ["big", "small"], "max_fallbacks": 1,
		"require_structured_output": true}]})");

	TEST_ASSERT(membrane_workload_config_from_json(ok, &cfg, &err), err.c_str());
	const s_membrane_profile	*p = membrane_find_profile(cfg, "tr");

	TEST_ASSERT(p != nullptr && p->models.size() == 2 && p->max_fallbacks == 1
		&& p->require_structured_output, "routing fields parsed");
	TEST_ASSERT(membrane_workload_config_to_json(cfg)["profiles"][0]["models"]
		.size() == 2, "routing fields saved");
	const char	*bad[] = {
		R"({"profiles": [{"name": "t", "models": ["a"], "max_fallbacks": 1}]})",
		R"({"profiles": [{"name": "t", "models": ["a", "a"]}]})",
		R"({"profiles": [{"name": "t", "models": ["auto"]}]})",
		R"({"profiles": [{"name": "t", "models": "a"}]})",
		R"({"profiles": [{"name": "t", "models": ["a","b"], "max_fallbacks": 4}]})",
		R"({"profiles": [{"name": "t", "require_structured_output": 1}]})"};

	for (const char *b : bad)
		TEST_ASSERT(!membrane_workload_config_from_json(json::parse(b), &cfg,
			&err), b);

	s_membrane_budget	bb;

	TEST_ASSERT(membrane_budget_from_json(json::parse(
		R"({"defer_background_below_free_vram": "2GB"})"), &bb, &err)
		&& bb.defer_background_below_free_vram_bytes == 2000000000ULL,
		"GPU deferral threshold parsed");
}

int	main(void)
{
	test_route_select();
	test_profile_routing_config();
	test_sizes();
	test_budget_json();
	test_ledger_boundaries();
	test_ledger_unknown_and_overflow();
	test_ledger_concurrent();
	test_identity();
	test_pick();
	test_scheduler_priority_and_release();
	test_scheduler_deadline_cancel_queue_shutdown();
	test_scheduler_global_capacity();
	printf("test_workload_engine: all passed\n");
	return (0);
}
