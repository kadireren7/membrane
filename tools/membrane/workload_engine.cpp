#include "workload_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

#include "fs_util.h"
#include "platform_paths.h"

using json = nlohmann::json;

/* ---------------- sizes ---------------- */

bool	membrane_parse_size(const std::string &text, uint64_t *out,
			std::string *err)
{
	static const std::map<std::string, long double>	units = {
		{"", 1.0L}, {"b", 1.0L},
		{"kb", 1e3L}, {"mb", 1e6L}, {"gb", 1e9L}, {"tb", 1e12L},
		{"kib", 1024.0L}, {"mib", 1048576.0L}, {"gib", 1073741824.0L},
		{"tib", 1099511627776.0L}};
	size_t		i = 0;
	std::string	num;
	std::string	unit;

	while (i < text.size() && std::isspace((unsigned char)text[i]))
		++i;
	while (i < text.size() && (std::isdigit((unsigned char)text[i])
			|| text[i] == '.'))
		num += text[i++];
	while (i < text.size() && std::isspace((unsigned char)text[i]))
		++i;
	while (i < text.size() && std::isalpha((unsigned char)text[i]))
		unit += (char)std::tolower((unsigned char)text[i++]);
	while (i < text.size() && std::isspace((unsigned char)text[i]))
		++i;
	if (num.empty() || i != text.size()
		|| std::count(num.begin(), num.end(), '.') > 1 || num == ".")
		return (*err = "'" + text + "' is not a size (examples: 4GB, "
			"512MiB, 1073741824)", false);
	auto	u = units.find(unit);

	if (u == units.end())
		return (*err = "unknown size unit '" + unit + "' (use B, KB, MB, GB, "
			"TB, KiB, MiB, GiB or TiB)", false);
	long double	v = std::stold(num) * u->second;

	if (!(v >= 0.0L) || v >= 18446744073709551615.0L)
		return (*err = "'" + text + "' is out of range", false);
	if (u->second == 1.0L && num.find('.') != std::string::npos)
		return (*err = "a size in bytes must be a whole number", false);
	*out = (uint64_t)std::llround((double)v);
	return (true);
}

std::string	membrane_format_size(uint64_t bytes)
{
	char		buf[32];
	const char	*u[] = {"B", "KiB", "MiB", "GiB", "TiB"};
	double		v = (double)bytes;
	int			k = 0;

	while (v >= 1024.0 && k < 4)
	{
		v /= 1024.0;
		++k;
	}
	if (k == 0)
		snprintf(buf, sizeof(buf), "%llu B", (unsigned long long)bytes);
	else
		snprintf(buf, sizeof(buf), "%.1f %s", v, u[k]);
	return (buf);
}

static bool	size_field(const json &j, const char *key, uint64_t *out,
				std::string *err)
{
	if (!j.contains(key))
		return (true);
	if (j[key].is_number_unsigned() || (j[key].is_number_integer()
			&& j[key].get<long long>() >= 0))
	{
		*out = j[key].get<uint64_t>();
		return (true);
	}
	if (j[key].is_string())
	{
		std::string	e;

		if (membrane_parse_size(j[key].get<std::string>(), out, &e))
			return (true);
		return (*err = std::string(key) + ": " + e, false);
	}
	return (*err = std::string(key) + " must be a size string or a "
		"non-negative integer", false);
}

static bool	int_field(const json &j, const char *key, int lo, int hi,
				int *out, std::string *err)
{
	if (!j.contains(key))
		return (true);
	if (!j[key].is_number_integer() || j[key].get<long long>() < lo
		|| j[key].get<long long>() > hi)
		return (*err = std::string(key) + " must be an integer from "
			+ std::to_string(lo) + " to " + std::to_string(hi), false);
	*out = j[key].get<int>();
	return (true);
}

bool	membrane_budget_from_json(const json &j, s_membrane_budget *out,
			std::string *err)
{
	static const std::set<std::string>	keys = {"max_host_ram",
		"max_device_memory", "reserved_host_ram", "reserved_device_memory",
		"max_concurrent_requests", "context_limit",
		"defer_background_below_free_vram"};
	s_membrane_budget	b;

	if (!j.is_object())
		return (*err = "budget must be a JSON object", false);
	for (auto it = j.begin(); it != j.end(); ++it)
		if (!keys.count(it.key()))
			return (*err = "unknown budget field '" + it.key() + "'", false);
	if (!size_field(j, "max_host_ram", &b.max_host_ram_bytes, err)
		|| !size_field(j, "max_device_memory", &b.max_device_memory_bytes, err)
		|| !size_field(j, "reserved_host_ram", &b.reserved_host_ram_bytes, err)
		|| !size_field(j, "reserved_device_memory",
			&b.reserved_device_memory_bytes, err)
		|| !int_field(j, "max_concurrent_requests", 0, 64,
			&b.max_concurrent_requests, err)
		|| !int_field(j, "context_limit", 0, 1 << 22, &b.context_limit, err)
		|| !size_field(j, "defer_background_below_free_vram",
			&b.defer_background_below_free_vram_bytes, err))
		return (false);
	if (b.reserved_host_ram_bytes > 0 && (b.max_host_ram_bytes == 0
			|| b.reserved_host_ram_bytes >= b.max_host_ram_bytes))
		return (*err = "reserved_host_ram needs max_host_ram and must be "
			"smaller than it", false);
	if (b.reserved_device_memory_bytes > 0 && (b.max_device_memory_bytes == 0
			|| b.reserved_device_memory_bytes >= b.max_device_memory_bytes))
		return (*err = "reserved_device_memory needs max_device_memory and "
			"must be smaller than it", false);
	*out = b;
	return (true);
}

json	membrane_budget_to_json(const s_membrane_budget &b)
{
	auto	sz = [](uint64_t v) { return (v ? json(v) : json(nullptr)); };
	auto	n = [](int v) { return (v ? json(v) : json(nullptr)); };

	return (json{{"max_host_ram_bytes", sz(b.max_host_ram_bytes)},
		{"max_device_memory_bytes", sz(b.max_device_memory_bytes)},
		{"reserved_host_ram_bytes", sz(b.reserved_host_ram_bytes)},
		{"reserved_device_memory_bytes", sz(b.reserved_device_memory_bytes)},
		{"max_concurrent_requests", n(b.max_concurrent_requests)},
		{"context_limit", n(b.context_limit)},
		{"defer_background_below_free_vram_bytes",
			sz(b.defer_background_below_free_vram_bytes)},
		{"enforcement", "admission limit on MEMBRANE's own estimated usage; "
			"not an operating-system memory limit"}});
}

/* ---------------- ledger ---------------- */

const char	*membrane_admission_name(membrane_admission_t a)
{
	switch (a)
	{
		case membrane_admission_t::ADMITTED: return ("admitted");
		case membrane_admission_t::QUEUED: return ("queued");
		case membrane_admission_t::REJECTED_BUDGET: return ("rejected_budget");
		case membrane_admission_t::REJECTED_CAPABILITY:
			return ("rejected_capability");
		case membrane_admission_t::REJECTED_DEADLINE:
			return ("rejected_deadline");
		case membrane_admission_t::REJECTED_UNAVAILABLE:
			return ("rejected_unavailable");
	}
	return ("unknown");
}

json	s_membrane_budget_decision::to_json(void) const
{
	auto	lim = [](uint64_t v) { return (v ? json(v) : json(nullptr)); };

	return (json{{"outcome", membrane_admission_name(outcome)},
		{"reason", reason},
		{"requested", {{"host_bytes", host_requested},
			{"device_bytes", device_requested}}},
		{"reserved_before", {{"host_bytes", host_reserved_before},
			{"device_bytes", device_reserved_before}}},
		{"limit", {{"host_bytes", lim(host_limit)},
			{"device_bytes", lim(device_limit)}}}});
}

void	membrane_resource_ledger_t::set_budget(const s_membrane_budget &b)
{
	std::lock_guard<std::mutex>	g(mtx_);

	budget_ = b;
}

s_membrane_budget	membrane_resource_ledger_t::budget(void) const
{
	std::lock_guard<std::mutex>	g(mtx_);

	return (budget_);
}

/* Decisions compare nearby numbers; one unit, one decimal, keeps them
 * readable ("1059.9 MiB reserved + 8.4 MiB requested > 1065.0 MiB"). */
static std::string	mib(uint64_t bytes)
{
	char	buf[32];

	snprintf(buf, sizeof(buf), "%.1f MiB", (double)bytes / 1048576.0);
	return (buf);
}

static bool	add_overflows(uint64_t a, uint64_t b)
{
	return (a > UINT64_MAX - b);
}

s_membrane_budget_decision	membrane_resource_ledger_t::check_locked(
				uint64_t host, uint64_t device) const
{
	s_membrane_budget_decision	d;
	uint64_t					h = 0;
	uint64_t					v = 0;

	for (const auto &e : entries_)
	{
		h += e.second.host_bytes;
		v += e.second.device_bytes;
	}
	d.host_requested = host;
	d.device_requested = device;
	d.host_reserved_before = h;
	d.device_reserved_before = v;
	d.host_limit = budget_.max_host_ram_bytes
		? budget_.max_host_ram_bytes - budget_.reserved_host_ram_bytes : 0;
	d.device_limit = budget_.max_device_memory_bytes
		? budget_.max_device_memory_bytes
			- budget_.reserved_device_memory_bytes : 0;
	if (add_overflows(h, host) || add_overflows(v, device))
	{
		d.outcome = membrane_admission_t::REJECTED_BUDGET;
		d.reason = "estimate overflows 64 bits";
		return (d);
	}
	if (d.host_limit && h + host > d.host_limit)
	{
		d.outcome = membrane_admission_t::REJECTED_BUDGET;
		d.reason = "host RAM: " + mib(h) + " reserved + " + mib(host)
			+ " requested > " + mib(d.host_limit) + " budget";
		return (d);
	}
	if (d.device_limit && v + device > d.device_limit)
	{
		d.outcome = membrane_admission_t::REJECTED_BUDGET;
		d.reason = "device memory: " + mib(v) + " reserved + " + mib(device)
			+ " requested > " + mib(d.device_limit) + " budget";
		return (d);
	}
	d.outcome = membrane_admission_t::ADMITTED;
	d.reason = "fits the budget";
	return (d);
}

s_membrane_budget_decision	membrane_resource_ledger_t::reserve_model(
				const std::string &model, const s_membrane_estimate &w)
{
	std::lock_guard<std::mutex>	g(mtx_);
	const std::string			id = "model:" + model;
	s_membrane_budget_decision	d;

	auto	it = entries_.find(id);

	if (it != entries_.end())
	{
		d.outcome = membrane_admission_t::ADMITTED;
		d.reason = "model weights already reserved (shared)";
		return (d);
	}
	if (!w.known)
	{
		if (budget_.any_memory_limit())
		{
			d.outcome = membrane_admission_t::REJECTED_BUDGET;
			d.reason = "model memory estimate unavailable and a memory "
				"budget is set (conservative rejection)";
			return (d);
		}
		entries_[id] = {id, "model", model, 0, 0, "unknown", 1};
		d.outcome = membrane_admission_t::ADMITTED;
		d.reason = "no memory budget set";
		return (d);
	}
	d = check_locked(w.host_bytes, w.device_bytes);
	if (d.outcome == membrane_admission_t::ADMITTED)
		entries_[id] = {id, "model", model, w.host_bytes, w.device_bytes,
			w.provenance, 1};
	return (d);
}

void	membrane_resource_ledger_t::release_model(const std::string &model)
{
	std::lock_guard<std::mutex>	g(mtx_);

	entries_.erase("model:" + model);
}

s_membrane_budget_decision	membrane_resource_ledger_t::try_reserve_request(
				const std::string &profile, const s_membrane_estimate &ctx,
				std::string *id_out)
{
	std::lock_guard<std::mutex>	g(mtx_);
	s_membrane_budget_decision	d;
	std::string					id;

	id_out->clear();
	if (!ctx.known && budget_.any_memory_limit())
	{
		d.outcome = membrane_admission_t::REJECTED_BUDGET;
		d.reason = "request memory estimate unavailable and a memory "
			"budget is set (conservative rejection)";
		return (d);
	}
	d = check_locked(ctx.host_bytes, ctx.device_bytes);
	if (d.outcome != membrane_admission_t::ADMITTED)
	{
		/* Would it fit if only the shared model weights stayed? Then
		 * waiting for other requests can help: QUEUED, not rejected. */
		uint64_t	h = 0;
		uint64_t	v = 0;

		for (const auto &e : entries_)
			if (e.second.kind == "model")
			{
				h += e.second.host_bytes;
				v += e.second.device_bytes;
			}
		if ((!d.host_limit || h + ctx.host_bytes <= d.host_limit)
			&& (!d.device_limit || v + ctx.device_bytes <= d.device_limit)
			&& !add_overflows(h, ctx.host_bytes)
			&& !add_overflows(v, ctx.device_bytes))
		{
			d.outcome = membrane_admission_t::QUEUED;
			d.reason += " -- waiting for running requests to finish";
		}
		return (d);
	}
	id = "req:" + std::to_string(next_id_++);
	entries_[id] = {id, "request", profile, ctx.host_bytes, ctx.device_bytes,
		ctx.known ? ctx.provenance : "unknown", 1};
	*id_out = id;
	return (d);
}

void	membrane_resource_ledger_t::release(const std::string &id)
{
	std::lock_guard<std::mutex>	g(mtx_);

	entries_.erase(id);
}

void	membrane_resource_ledger_t::totals(uint64_t *host,
			uint64_t *device) const
{
	std::lock_guard<std::mutex>	g(mtx_);

	*host = 0;
	*device = 0;
	for (const auto &e : entries_)
	{
		*host += e.second.host_bytes;
		*device += e.second.device_bytes;
	}
}

std::vector<s_membrane_reservation_view>	membrane_resource_ledger_t::snapshot(
				void) const
{
	std::lock_guard<std::mutex>				g(mtx_);
	std::vector<s_membrane_reservation_view>	out;

	for (const auto &e : entries_)
		out.push_back(e.second);
	return (out);
}

/* ---------------- profiles and identity ---------------- */

std::vector<s_membrane_profile>	membrane_builtin_profiles(void)
{
	std::vector<s_membrane_profile>	p = {
		{"default", "anonymous local clients (v1.2 behaviour)", 50, 0, 16, 0,
			0, true},
		{"interactive", "a person waiting for the reply", 100, 0, 8, 0, 0, true},
		{"coding", "editor assistants", 80, 0, 8, 0, 0, true},
		{"translation", "page translation: short structured replies", 30, 1,
			32, 2048, 0, true},
		{"background", "work nobody is waiting for", 10, 1, 8, 0, 0, true},
		{"batch", "bulk jobs", 5, 1, 64, 0, 0, true},
	};

	return (p);
}

const s_membrane_profile	*membrane_find_profile(
				const s_membrane_workload_config &cfg, const std::string &name)
{
	for (const auto &p : cfg.profiles)
		if (p.name == name)
			return (&p);
	return (nullptr);
}

static bool	is_hex64(const std::string &s)
{
	if (s.size() != 64)
		return (false);
	for (char c : s)
		if (!std::isxdigit((unsigned char)c) || std::isupper((unsigned char)c))
			return (false);
	return (true);
}

bool	membrane_workload_config_from_json(const json &j,
			s_membrane_workload_config *out, std::string *err)
{
	static const std::set<std::string>	top = {"profiles", "clients",
		"default_profile"};
	static const std::set<std::string>	pkeys = {"name", "description",
		"priority", "max_concurrency", "queue_limit", "max_tokens_cap",
		"default_deadline_ms", "models", "max_fallbacks",
		"require_structured_output"};
	static const std::set<std::string>	ckeys = {"name", "key_sha256",
		"profile"};
	s_membrane_workload_config	cfg;

	cfg.profiles = membrane_builtin_profiles();
	if (!j.is_object())
		return (*err = "workloads config must be a JSON object", false);
	for (auto it = j.begin(); it != j.end(); ++it)
		if (!top.count(it.key()))
			return (*err = "unknown field '" + it.key() + "'", false);
	for (const auto &pj : j.value("profiles", json::array()))
	{
		s_membrane_profile	p;

		if (!pj.is_object() || !pj.contains("name") || !pj["name"].is_string())
			return (*err = "every profile needs a string \"name\"", false);
		for (auto it = pj.begin(); it != pj.end(); ++it)
			if (!pkeys.count(it.key()))
				return (*err = "unknown profile field '" + it.key() + "'",
					false);
		p.name = pj["name"].get<std::string>();
		if (p.name.empty() || p.name.size() > 32
			|| p.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_")
				!= std::string::npos)
			return (*err = "profile names are 1-32 characters of a-z, 0-9, "
				"'-' and '_'", false);
		if (membrane_find_profile(cfg, p.name) != nullptr)
			return (*err = "profile '" + p.name + "' is defined twice or "
				"reuses a built-in name", false);
		p.description = pj.value("description", std::string());
		if (!int_field(pj, "priority", 0, 1000, &p.priority, err)
			|| !int_field(pj, "max_concurrency", 0, 64, &p.max_concurrency, err)
			|| !int_field(pj, "queue_limit", 0, 1024, &p.queue_limit, err)
			|| !int_field(pj, "max_tokens_cap", 0, 1 << 20,
				&p.max_tokens_cap, err)
			|| !int_field(pj, "default_deadline_ms", 0, 3600000,
				&p.default_deadline_ms, err)
			|| !int_field(pj, "max_fallbacks", 0, 3, &p.max_fallbacks, err))
			return (false);
		if (pj.contains("models"))
		{
			if (!pj["models"].is_array() || pj["models"].size() > 8)
				return (*err = "\"models\" must be a list of at most 8 model "
					"names", false);
			for (const auto &m : pj["models"])
			{
				if (!m.is_string() || m.get<std::string>().empty()
					|| m.get<std::string>().size() > 128
					|| m.get<std::string>() == "auto")
					return (*err = "every entry of \"models\" must be a "
						"registered model name", false);
				if (std::find(p.models.begin(), p.models.end(),
						m.get<std::string>()) != p.models.end())
					return (*err = "model '" + m.get<std::string>()
						+ "' is listed twice", false);
				p.models.push_back(m.get<std::string>());
			}
		}
		if (p.max_fallbacks > 0 && p.models.size() < 2)
			return (*err = "max_fallbacks needs at least two models", false);
		if (pj.contains("require_structured_output"))
		{
			if (!pj["require_structured_output"].is_boolean())
				return (*err = "require_structured_output must be true or "
					"false", false);
			p.require_structured_output
				= pj["require_structured_output"].get<bool>();
		}
		cfg.profiles.push_back(p);
	}
	cfg.default_profile = j.value("default_profile", std::string("default"));
	if (membrane_find_profile(cfg, cfg.default_profile) == nullptr)
		return (*err = "default_profile '" + cfg.default_profile
			+ "' does not exist", false);
	for (const auto &cj : j.value("clients", json::array()))
	{
		s_membrane_client	c;

		if (!cj.is_object())
			return (*err = "every client must be an object", false);
		for (auto it = cj.begin(); it != cj.end(); ++it)
			if (!ckeys.count(it.key()))
				return (*err = "unknown client field '" + it.key() + "'",
					false);
		c.name = cj.value("name", std::string());
		c.key_sha256 = cj.value("key_sha256", std::string());
		c.profile = cj.value("profile", std::string());
		if (c.name.empty() || !is_hex64(c.key_sha256))
			return (*err = "every client needs a name and key_sha256 (64 "
				"lower-case hex characters; never the key itself)", false);
		if (membrane_find_profile(cfg, c.profile) == nullptr)
			return (*err = "client '" + c.name + "' names unknown profile '"
				+ c.profile + "'", false);
		for (const auto &o : cfg.clients)
			if (o.key_sha256 == c.key_sha256 || o.name == c.name)
				return (*err = "client names and keys must be unique", false);
		cfg.clients.push_back(c);
	}
	*out = cfg;
	return (true);
}

static bool	consteq(const std::string &a, const std::string &b)
{
	unsigned char	diff = 0;

	if (a.size() != b.size())
		return (false);
	for (size_t i = 0; i < a.size(); ++i)
		diff |= (unsigned char)(a[i] ^ b[i]);
	return (diff == 0);
}

bool	membrane_resolve_identity(const s_membrane_workload_config &cfg,
			const std::string &bearer_key, const std::string &requested,
			const std::function<std::string(const std::string &)> &sha256_hex,
			s_membrane_identity *out, std::string *err)
{
	const s_membrane_profile	*base;
	const s_membrane_profile	*want;
	std::string					hash;

	*out = s_membrane_identity();
	out->profile = cfg.default_profile;
	out->reason = "anonymous: default profile";
	if (!bearer_key.empty() && !cfg.clients.empty())
	{
		hash = sha256_hex(bearer_key);
		for (const auto &c : cfg.clients)
			if (consteq(hash, c.key_sha256))
			{
				out->client = c.name;
				out->profile = c.profile;
				out->reason = "client '" + c.name + "' (key matched)";
			}
	}
	base = membrane_find_profile(cfg, out->profile);
	if (requested.empty() || requested == out->profile)
		return (true);
	want = membrane_find_profile(cfg, requested);
	if (want == nullptr)
		return (*err = "unknown workload profile '" + requested + "'", false);
	if (base != nullptr && want->priority > base->priority)
		return (*err = "profile '" + requested + "' has a higher priority "
			"than this caller's '" + out->profile + "'; a configured client "
			"key is required to raise priority", false);
	out->reason += "; lowered to '" + requested + "' on request";
	out->profile = requested;
	return (true);
}

/* ---------------- scheduler ---------------- */

int	membrane_sched_pick(const std::vector<s_membrane_sched_waiter> &w,
		const std::map<std::string, int> &running,
		const std::map<std::string, int> &limits, int64_t now_ms,
		int64_t aging_ms)
{
	int		best = -1;
	double	best_score = 0.0;

	for (size_t i = 0; i < w.size(); ++i)
	{
		auto	lim = limits.find(w[i].profile);
		auto	run = running.find(w[i].profile);
		int		r = run == running.end() ? 0 : run->second;

		if (lim != limits.end() && lim->second > 0 && r >= lim->second)
			continue ;
		double	waited = (double)std::max<int64_t>(0, now_ms - w[i].enqueued_ms);
		double	score = (double)w[i].priority
			+ (aging_ms > 0 ? waited / (double)aging_ms : 0.0);

		if (best < 0 || score > best_score + 1e-9
			|| (std::fabs(score - best_score) <= 1e-9
				&& w[i].seq < w[best].seq))
		{
			best = (int)i;
			best_score = score;
		}
	}
	return (best);
}

membrane_scheduler_t::membrane_scheduler_t(int capacity, int64_t aging_ms,
	clock_fn now_ms) : capacity_(capacity < 1 ? 1 : capacity),
	aging_ms_(aging_ms), now_(std::move(now_ms))
{
}

void	membrane_scheduler_t::set_profiles(const std::vector<s_membrane_profile> &p)
{
	std::lock_guard<std::mutex>	g(mtx_);

	for (const auto &x : p)
	{
		limits_[x.name] = x.max_concurrency;
		queue_limits_[x.name] = x.queue_limit;
		priorities_[x.name] = x.priority;
	}
}

bool	membrane_scheduler_t::grant_locked(uint64_t seq)
{
	int	idx;

	if (running_total_ >= capacity_)
		return (false);
	idx = membrane_sched_pick(waiters_, running_, limits_, now_(), aging_ms_);
	if (idx < 0 || waiters_[(size_t)idx].seq != seq)
		return (false);
	running_[waiters_[(size_t)idx].profile]++;
	running_total_++;
	waiters_.erase(waiters_.begin() + idx);
	return (true);
}

membrane_sched_result_t	membrane_scheduler_t::acquire(
			const std::string &profile, int64_t deadline_ms,
			const std::function<bool(void)> &cancelled)
{
	std::unique_lock<std::mutex>	lock(mtx_);
	s_membrane_sched_waiter			me;
	int								queued = 0;
	auto							ql = queue_limits_.find(profile);
	auto							pr = priorities_.find(profile);

	if (shutdown_)
		return (membrane_sched_result_t::SHUTDOWN);
	for (const auto &w : waiters_)
		if (w.profile == profile)
			++queued;
	me.seq = next_seq_++;
	me.profile = profile;
	me.priority = pr == priorities_.end() ? 50 : pr->second;
	me.enqueued_ms = now_();
	me.deadline_ms = deadline_ms;
	waiters_.push_back(me);
	if (grant_locked(me.seq))
		return (membrane_sched_result_t::GRANTED);
	if (queued >= (ql == queue_limits_.end() ? 16 : ql->second))
	{
		waiters_.pop_back();
		return (membrane_sched_result_t::QUEUE_FULL);
	}
	for (;;)
	{
		membrane_sched_result_t	stop = membrane_sched_result_t::GRANTED;

		if (shutdown_)
			stop = membrane_sched_result_t::SHUTDOWN;
		else if (deadline_ms > 0 && now_() >= deadline_ms)
			stop = membrane_sched_result_t::DEADLINE;
		else if (cancelled && cancelled())
			stop = membrane_sched_result_t::CANCELLED;
		if (stop != membrane_sched_result_t::GRANTED)
		{
			waiters_.erase(std::remove_if(waiters_.begin(), waiters_.end(),
				[&](const s_membrane_sched_waiter &w)
				{ return (w.seq == me.seq); }), waiters_.end());
			cv_.notify_all();
			return (stop);
		}
		if (grant_locked(me.seq))
			return (membrane_sched_result_t::GRANTED);
		cv_.wait_for(lock, std::chrono::milliseconds(25));
	}
}

void	membrane_scheduler_t::release(const std::string &profile)
{
	{
		std::lock_guard<std::mutex>	g(mtx_);

		if (running_[profile] > 0)
			running_[profile]--;
		if (running_total_ > 0)
			running_total_--;
	}
	cv_.notify_all();
}

void	membrane_scheduler_t::shutdown(void)
{
	{
		std::lock_guard<std::mutex>	g(mtx_);

		shutdown_ = true;
	}
	cv_.notify_all();
}

json	membrane_scheduler_t::snapshot(void) const
{
	std::lock_guard<std::mutex>	g(mtx_);
	json						q = json::array();
	json						r = json::object();
	int64_t						now = now_();

	for (const auto &w : waiters_)
		q.push_back({{"profile", w.profile}, {"priority", w.priority},
			{"waited_ms", now - w.enqueued_ms},
			{"waiting_reason", running_total_ >= capacity_
				? "all decode slots busy" : "profile concurrency limit"}});
	for (const auto &x : running_)
		if (x.second > 0)
			r[x.first] = x.second;
	return (json{{"capacity", capacity_}, {"running", running_total_},
		{"running_by_profile", r}, {"queued", q},
		{"policy", "priority + waited_ms/" + std::to_string(aging_ms_)
			+ " (aging), FIFO on ties; running requests are never preempted"}});
}

void	membrane_scheduler_t::set_capacity(int capacity)
{
	{
		std::lock_guard<std::mutex>	g(mtx_);

		capacity_ = capacity < 1 ? 1 : capacity;
	}
	cv_.notify_all();
}

/* ---------------- files ---------------- */

static std::string	path_from(const char *env, const char *file)
{
	const char	*e = getenv(env);
	std::string	dir;

	if (e != NULL && e[0] != '\0')
		return (e);
	dir = membrane_config_dir();
	if (dir.empty())
		return ("");
	return (dir + "/" + file);
}

std::string	membrane_budget_path(void)
{
	return (path_from("MEMBRANE_BUDGET_PATH", "budget.json"));
}

std::string	membrane_workloads_path(void)
{
	return (path_from("MEMBRANE_WORKLOADS_PATH", "workloads.json"));
}

static bool	read_json_file(const std::string &path, json *out, bool *present,
				std::string *err)
{
	std::ifstream		in(path, std::ios::binary);
	std::stringstream	ss;

	*present = false;
	if (path.empty() || !in)
		return (true);
	*present = true;
	ss << in.rdbuf();
	if (ss.str().size() > 256 * 1024)
		return (*err = path + ": file is larger than 256 KiB", false);
	*out = json::parse(ss.str(), nullptr, false);
	if (out->is_discarded())
		return (*err = path + ": not valid JSON", false);
	return (true);
}

bool	membrane_budget_load(const std::string &path, s_membrane_budget *out,
			bool *present, std::string *err)
{
	json	j;

	*out = s_membrane_budget();
	if (!read_json_file(path, &j, present, err))
		return (false);
	if (!*present)
		return (true);
	if (!membrane_budget_from_json(j, out, err))
		return (*err = path + ": " + *err, false);
	return (true);
}

bool	membrane_workload_config_load(const std::string &path,
			s_membrane_workload_config *out, bool *present, std::string *err)
{
	json	j;

	*out = s_membrane_workload_config();
	out->profiles = membrane_builtin_profiles();
	if (!read_json_file(path, &j, present, err))
		return (false);
	if (!*present)
		return (true);
	if (!membrane_workload_config_from_json(j, out, err))
		return (*err = path + ": " + *err, false);
	return (true);
}

json	membrane_workload_config_to_json(const s_membrane_workload_config &cfg)
{
	json	profiles = json::array();
	json	clients = json::array();

	for (const auto &p : cfg.profiles)
	{
		if (p.builtin)
			continue ;
		json	o = {{"name", p.name}, {"priority", p.priority},
			{"max_concurrency", p.max_concurrency},
			{"queue_limit", p.queue_limit},
			{"max_tokens_cap", p.max_tokens_cap},
			{"default_deadline_ms", p.default_deadline_ms}};

		if (!p.models.empty())
			o["models"] = p.models;
		if (p.max_fallbacks > 0)
			o["max_fallbacks"] = p.max_fallbacks;
		if (p.require_structured_output)
			o["require_structured_output"] = true;

		if (!p.description.empty())
			o["description"] = p.description;
		profiles.push_back(o);
	}
	for (const auto &c : cfg.clients)
		clients.push_back({{"name", c.name}, {"key_sha256", c.key_sha256},
			{"profile", c.profile}});
	return (json{{"default_profile", cfg.default_profile},
		{"profiles", profiles}, {"clients", clients}});
}

/* ---------------- routing (R1) ---------------- */

s_membrane_route_choice	membrane_route_select(
		const std::vector<s_membrane_route_candidate> &cands,
		uint64_t need_ctx, const s_membrane_budget &budget,
		uint64_t host_headroom, uint64_t device_headroom)
{
	s_membrane_route_choice	out;

	out.candidates = json::array();
	for (size_t i = 0; i < cands.size(); i++)
	{
		const auto	&c = cands[i];
		std::string	why;

		if (out.index >= 0)
			why = "not considered: an earlier candidate was chosen";
		else if (c.excluded)
			why = c.excluded_reason.empty() ? "failed earlier in this request"
				: c.excluded_reason;
		else if (!c.installed)
			why = "not installed";
		else if (need_ctx > 0 && c.max_context > 0 && need_ctx > c.max_context)
			why = "context too small (" + std::to_string(c.max_context)
				+ " < " + std::to_string(need_ctx) + " tokens needed)";
		else if (!c.loaded && budget.any_memory_limit() && !c.size_known)
			why = "size unknown and a memory budget is set";
		else if (!c.loaded && budget.max_host_ram_bytes > 0
			&& c.host_bytes > host_headroom)
			why = "does not fit the RAM budget headroom ("
				+ membrane_format_size(c.host_bytes) + " > "
				+ membrane_format_size(host_headroom) + ")";
		else if (!c.loaded && budget.max_device_memory_bytes > 0
			&& c.device_bytes > device_headroom)
			why = "does not fit the VRAM budget headroom ("
				+ membrane_format_size(c.device_bytes) + " > "
				+ membrane_format_size(device_headroom) + ")";
		bool	ok = why.empty() && out.index < 0;

		if (ok)
		{
			out.index = (int)i;
			why = c.loaded ? "first eligible candidate (already loaded)"
				: "first eligible candidate";
		}
		out.candidates.push_back({{"model", c.name}, {"eligible", ok},
			{"reason", why}});
	}
	return (out);
}
