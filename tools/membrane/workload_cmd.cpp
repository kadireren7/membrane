#include "workload_cmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "fs_util.h"
#include "server_config.h"
#include "sha256.h"
#include "ui.h"
#include "workload_engine.h"

#ifdef _WIN32
# include "membrane/windows_lean.h"
# include <bcrypt.h>
#else
# include <fstream>
#endif

/*
 * v1.3 (Milestones O and P): `membrane budget`, `membrane profile` and
 * `membrane workloads`. The CLI only edits budget.json/workloads.json
 * (the server re-reads them on the next request) and reads the running
 * server's GET /membrane/v1/workloads. Nothing here touches a model.
 */

using json = nlohmann::json;

static std::string	paint(membrane_ui_style_t s, const std::string &t)
{
	return (membrane_ui_paint(s, t));
}

static bool	load_server_cfg(membrane_server_config_t *cfg)
{
	membrane_server_config_error_t	e;
	std::string						path = membrane_server_config_resolve_path();

	*cfg = membrane_server_config_defaults();
	if (path.empty())
		return (true);
	return (membrane_server_config_load(path, cfg, &e));
}

static std::string	g_fetch_error;

static bool	fetch_workloads(json *out)
{
	membrane_server_config_t	cfg;

	g_fetch_error = "no MEMBRANE server is answering -- start one with "
		"`membrane serve` (workloads only exist while it runs)";
	if (!load_server_cfg(&cfg))
	{
		g_fetch_error = "the server config (" + membrane_server_config_resolve_path()
			+ ") could not be read, so the server's address is unknown -- "
			"see `membrane doctor`";
		return (false);
	}
	httplib::Client	cli(cfg.listen_address, cfg.port);

	cli.set_connection_timeout(0, 500000);
	cli.set_read_timeout(3, 0);
	auto	res = cli.Get("/membrane/v1/workloads");

	if (!res || res->status != 200)
		return (false);
	*out = json::parse(res->body, nullptr, false);
	return (!out->is_discarded() && out->is_object());
}

static int	fail(bool want_json, const std::string &code, const std::string &msg)
{
	if (want_json)
		printf("%s\n", json({{"ok", false}, {"error", {{"code", code},
			{"message", msg}}}}).dump(2).c_str());
	else
		fprintf(stderr, "%s %s\n", membrane_ui_sym_err().c_str(), msg.c_str());
	return (code == "CLI_ERROR" ? 2 : 1);
}

static bool	save_json(const std::string &path, const json &j, std::string *err)
{
	membrane_fs_error_t	e;

	if (path.empty())
		return (*err = "no config directory (set HOME)", false);
	if (!membrane_atomic_write_file(path, j.dump(2) + "\n", &e))
		return (*err = e.message, false);
	return (true);
}

static std::string	size_or_none(uint64_t v)
{
	return (v ? membrane_format_size(v) : std::string("no limit"));
}

/* ---------------- budget ---------------- */

static void	print_budget_human(const s_membrane_budget &b, bool present,
				const json *live)
{
	printf("%s\n", paint(MEMBRANE_UI_BOLD, "Budget").c_str());
	if (!present)
		printf("  none set -- MEMBRANE admits work the way v1.2 did "
			"(`membrane budget set --ram 6GB --vram 3GB`)\n");
	else
	{
		printf("  RAM     %s", size_or_none(b.max_host_ram_bytes).c_str());
		if (b.reserved_host_ram_bytes)
			printf(" (keep %s free)",
				membrane_format_size(b.reserved_host_ram_bytes).c_str());
		printf("\n  VRAM    %s", size_or_none(b.max_device_memory_bytes).c_str());
		if (b.reserved_device_memory_bytes)
			printf(" (keep %s free)",
				membrane_format_size(b.reserved_device_memory_bytes).c_str());
		printf("\n");
		if (b.max_concurrent_requests)
			printf("  At once %d request(s)\n", b.max_concurrent_requests);
		if (b.context_limit)
			printf("  Context %d tokens max\n", b.context_limit);
		if (b.defer_background_below_free_vram_bytes)
			printf("  GPU     background work waits while free VRAM < %s "
				"(NVIDIA driver)\n", membrane_format_size(
					b.defer_background_below_free_vram_bytes).c_str());
	}
	printf("  %s\n", paint(MEMBRANE_UI_DIM, "An admission limit on MEMBRANE's "
		"own estimated usage, not an operating-system memory limit.").c_str());
	if (live == NULL)
	{
		printf("\n%s server not running -- no reservations to show\n",
			membrane_ui_sym_dot().c_str());
		return ;
	}
	uint64_t	h = (*live)["reserved"].value("host_bytes", (uint64_t)0);
	uint64_t	d = (*live)["reserved"].value("device_bytes", (uint64_t)0);

	printf("\n%s\n", paint(MEMBRANE_UI_BOLD, "Estimated usage (reserved)").c_str());
	printf("  RAM %s   VRAM %s\n", membrane_format_size(h).c_str(),
		membrane_format_size(d).c_str());
	for (const auto &r : (*live)["reservations"])
		printf("  %-8s %-28s RAM %-10s VRAM %-10s %s\n",
			r.value("kind", "").c_str(), r.value("owner", "").c_str(),
			membrane_format_size(r.value("host_bytes", (uint64_t)0)).c_str(),
			membrane_format_size(r.value("device_bytes", (uint64_t)0)).c_str(),
			paint(MEMBRANE_UI_DIM, r.value("provenance", "")).c_str());
	printf("\n%s\n", paint(MEMBRANE_UI_BOLD, "Available headroom").c_str());
	if (b.max_host_ram_bytes)
	{
		uint64_t	lim = b.max_host_ram_bytes - b.reserved_host_ram_bytes;

		printf("  RAM  %s\n", h >= lim ? paint(MEMBRANE_UI_WARN, "none").c_str()
			: membrane_format_size(lim - h).c_str());
	}
	if (b.max_device_memory_bytes)
	{
		uint64_t	lim = b.max_device_memory_bytes
			- b.reserved_device_memory_bytes;

		printf("  VRAM %s\n", d >= lim ? paint(MEMBRANE_UI_WARN, "none").c_str()
			: membrane_format_size(lim - d).c_str());
	}
	if (!b.max_host_ram_bytes && !b.max_device_memory_bytes)
		printf("  unlimited (no memory budget)\n");
	if (!(*live).value("config_ok", true))
		printf("\n%s %s\n", membrane_ui_sym_err().c_str(),
			(*live).value("config_error", "").c_str());
}

static int	budget_cmd(const std::vector<std::string> &args, bool want_json)
{
	std::string			path = membrane_budget_path();
	s_membrane_budget	b;
	bool				present = false;
	std::string			err;
	std::string			sub = args.empty() ? "status" : args[0];

	if (!membrane_budget_load(path, &b, &present, &err))
	{
		if (sub != "clear" && sub != "set")
			return (fail(want_json, "CONFIG_INVALID", err));
		b = s_membrane_budget();
		present = false;
	}
	if (sub == "status")
	{
		json	live;
		bool	have = fetch_workloads(&live);

		if (want_json)
		{
			json	j = {{"ok", true}, {"path", path},
				{"configured", present}, {"budget", membrane_budget_to_json(b)},
				{"server", have ? live : json(nullptr)}};

			printf("%s\n", j.dump(2).c_str());
			return (0);
		}
		print_budget_human(b, present, have ? &live : NULL);
		return (0);
	}
	if (sub == "clear")
	{
		if (present && std::remove(path.c_str()) != 0)
			return (fail(want_json, "IO_ERROR", "could not remove " + path));
		if (want_json)
			printf("%s\n", json({{"ok", true}, {"cleared", present}}).dump(2)
				.c_str());
		else
			printf("%s budget cleared (no limits)\n",
				membrane_ui_sym_ok().c_str());
		return (0);
	}
	if (sub != "set")
		return (fail(want_json, "CLI_ERROR", "usage: membrane budget "
			"[status] | set [--ram SIZE] [--vram SIZE] [--keep-free-ram SIZE] "
			"[--keep-free-vram SIZE] [--concurrency N] [--context N] "
			"[--defer-background-vram SIZE] | clear"));
	json	out = json::object();
	static const struct { const char *flag; const char *key; bool size; }
		map[] = {{"--ram", "max_host_ram", true},
			{"--vram", "max_device_memory", true},
			{"--keep-free-ram", "reserved_host_ram", true},
			{"--keep-free-vram", "reserved_device_memory", true},
			{"--concurrency", "max_concurrent_requests", false},
			{"--context", "context_limit", false},
			{"--defer-background-vram", "defer_background_below_free_vram",
				true}};

	if (present)
	{
		if (b.max_host_ram_bytes) out["max_host_ram"] = b.max_host_ram_bytes;
		if (b.max_device_memory_bytes)
			out["max_device_memory"] = b.max_device_memory_bytes;
		if (b.reserved_host_ram_bytes)
			out["reserved_host_ram"] = b.reserved_host_ram_bytes;
		if (b.reserved_device_memory_bytes)
			out["reserved_device_memory"] = b.reserved_device_memory_bytes;
		if (b.max_concurrent_requests)
			out["max_concurrent_requests"] = b.max_concurrent_requests;
		if (b.context_limit)
			out["context_limit"] = b.context_limit;
		if (b.defer_background_below_free_vram_bytes)
			out["defer_background_below_free_vram"]
				= b.defer_background_below_free_vram_bytes;
	}
	if (args.size() < 3)
		return (fail(want_json, "CLI_ERROR", "membrane budget set needs at "
			"least one of --ram, --vram, --keep-free-ram, --keep-free-vram, "
			"--concurrency, --context, --defer-background-vram"));
	for (size_t i = 1; i < args.size(); ++i)
	{
		bool	known = false;

		for (const auto &m : map)
		{
			if (args[i] != m.flag)
				continue ;
			known = true;
			if (i + 1 >= args.size())
				return (fail(want_json, "CLI_ERROR", std::string(m.flag)
					+ " needs a value"));
			std::string	v = args[++i];

			if (v == "none" || v == "0")
			{
				out.erase(m.key);
				break ;
			}
			if (m.size)
				out[m.key] = v;
			else
			{
				char		*end = NULL;
				long long	n = strtoll(v.c_str(), &end, 10);

				if (end == NULL || *end != '\0')
					return (fail(want_json, "CLI_ERROR", std::string(m.flag)
						+ " needs a whole number"));
				out[m.key] = n;
			}
			break ;
		}
		if (!known)
			return (fail(want_json, "CLI_ERROR", "unknown option '" + args[i]
				+ "'"));
	}
	s_membrane_budget	nb;

	if (!membrane_budget_from_json(out, &nb, &err))
		return (fail(want_json, "CLI_ERROR", err));
	/* Store bytes, so the file means exactly what was validated. */
	json	store = json::object();

	if (nb.max_host_ram_bytes) store["max_host_ram"] = nb.max_host_ram_bytes;
	if (nb.max_device_memory_bytes)
		store["max_device_memory"] = nb.max_device_memory_bytes;
	if (nb.reserved_host_ram_bytes)
		store["reserved_host_ram"] = nb.reserved_host_ram_bytes;
	if (nb.reserved_device_memory_bytes)
		store["reserved_device_memory"] = nb.reserved_device_memory_bytes;
	if (nb.max_concurrent_requests)
		store["max_concurrent_requests"] = nb.max_concurrent_requests;
	if (nb.context_limit)
		store["context_limit"] = nb.context_limit;
	if (nb.defer_background_below_free_vram_bytes)
		store["defer_background_below_free_vram"]
			= nb.defer_background_below_free_vram_bytes;
	if (!save_json(path, store, &err))
		return (fail(want_json, "IO_ERROR", err));
	if (want_json)
	{
		printf("%s\n", json({{"ok", true}, {"path", path},
			{"budget", membrane_budget_to_json(nb)}}).dump(2).c_str());
		return (0);
	}
	printf("%s budget saved (%s)\n", membrane_ui_sym_ok().c_str(), path.c_str());
	print_budget_human(nb, true, NULL);
	printf("\nA running server applies it to the next request; model loads "
		"and `membrane plan` use it too.\n");
	return (0);
}

/* ---------------- profiles ---------------- */

static bool	random_key(std::string *out)
{
	unsigned char	buf[32];

#ifdef _WIN32
	if (BCryptGenRandom(NULL, buf, sizeof(buf),
			BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
		return (false);
#else
	std::ifstream	in("/dev/urandom", std::ios::binary);

	if (!in.read((char *)buf, sizeof(buf)))
		return (false);
#endif
	static const char	hex[] = "0123456789abcdef";

	*out = "mbk_";
	for (unsigned char c : buf)
	{
		*out += hex[c >> 4];
		*out += hex[c & 15];
	}
	return (true);
}

static json	profile_json(const s_membrane_profile &p)
{
	return (json{{"name", p.name}, {"priority", p.priority},
		{"max_concurrency", p.max_concurrency}, {"queue_limit", p.queue_limit},
		{"max_tokens_cap", p.max_tokens_cap},
		{"default_deadline_ms", p.default_deadline_ms},
		{"models", p.models}, {"max_fallbacks", p.max_fallbacks},
		{"require_structured_output", p.require_structured_output},
		{"builtin", p.builtin}, {"description", p.description}});
}

static int	profile_cmd(const std::vector<std::string> &args, bool want_json)
{
	std::string					path = membrane_workloads_path();
	s_membrane_workload_config	cfg;
	bool						present = false;
	std::string					err;
	std::string					sub = args.empty() ? "list" : args[0];
	static const char			*usage = "usage: membrane profile [list] | "
		"show NAME | use NAME | add NAME [--priority N] [--concurrency N] "
		"[--queue N] [--max-tokens N] [--deadline-ms N] [--models A,B] "
		"[--fallbacks N] [--require-json] | remove NAME | "
		"add-client CLIENT --profile NAME | remove-client CLIENT";

	if (!membrane_workload_config_load(path, &cfg, &present, &err))
		return (fail(want_json, "CONFIG_INVALID", err));
	auto	save = [&]() -> int
	{
		s_membrane_workload_config	check;

		if (!membrane_workload_config_from_json(
				membrane_workload_config_to_json(cfg), &check, &err))
			return (fail(want_json, "CLI_ERROR", err));
		if (!save_json(path, membrane_workload_config_to_json(cfg), &err))
			return (fail(want_json, "IO_ERROR", err));
		return (0);
	};

	if (sub == "list")
	{
		if (want_json)
		{
			json	a = json::array();

			for (const auto &p : cfg.profiles)
				a.push_back(profile_json(p));
			printf("%s\n", json({{"ok", true}, {"default_profile",
				cfg.default_profile}, {"profiles", a}}).dump(2).c_str());
			return (0);
		}
		printf("%-14s %8s %11s %6s %10s  %s\n", "PROFILE", "PRIORITY",
			"AT ONCE", "QUEUE", "MAX TOKENS", "USE");
		for (const auto &p : cfg.profiles)
		{
			std::string	mark = p.name == cfg.default_profile ? "*" : " ";

			printf("%s%-13s %8d %11s %6d %10s  %s\n", mark.c_str(),
				p.name.c_str(), p.priority, p.max_concurrency
					? std::to_string(p.max_concurrency).c_str() : "shared",
				p.queue_limit, p.max_tokens_cap
					? std::to_string(p.max_tokens_cap).c_str() : "-",
				paint(MEMBRANE_UI_DIM, p.description).c_str());
		}
		printf("\n* = used by clients without a key. %zu client key(s) "
			"configured.\n", cfg.clients.size());
		printf("%s\n", paint(MEMBRANE_UI_DIM, "Higher priority runs first; "
			"waiting work gains priority over time. A request may lower its "
			"own profile with X-Membrane-Profile; raising it needs a client "
			"key (`membrane profile add-client`).").c_str());
		return (0);
	}
	if (args.size() < 2)
		return (fail(want_json, "CLI_ERROR", usage));
	const std::string	name = args[1];

	if (sub == "show")
	{
		const s_membrane_profile	*p = membrane_find_profile(cfg, name);

		if (p == NULL)
			return (fail(want_json, "CLI_ERROR", "no profile '" + name
				+ "' (see `membrane profile list`)"));
		json	j = profile_json(*p);
		json	cl = json::array();

		for (const auto &c : cfg.clients)
			if (c.profile == name)
				cl.push_back(c.name);
		j["clients"] = cl;
		j["is_default"] = name == cfg.default_profile;
		if (want_json)
		{
			printf("%s\n", j.dump(2).c_str());
			return (0);
		}
		printf("%s  %s\n", paint(MEMBRANE_UI_BOLD, p->name).c_str(),
			p->description.c_str());
		printf("  priority %d, %s at once, queue %d, max tokens %s, "
			"deadline %s\n", p->priority, p->max_concurrency
				? std::to_string(p->max_concurrency).c_str() : "shared slots",
			p->queue_limit, p->max_tokens_cap
				? std::to_string(p->max_tokens_cap).c_str() : "none",
			p->default_deadline_ms
				? (std::to_string(p->default_deadline_ms) + " ms").c_str()
				: "none");
		if (!p->models.empty())
		{
			std::string	ms;

			for (const auto &m : p->models)
				ms += (ms.empty() ? "" : " > ") + m;
			printf("  \"model\": \"auto\" tries %s; fallback %s\n", ms.c_str(),
				p->max_fallbacks ? ("up to " + std::to_string(p->max_fallbacks)
					+ " other model(s), non-streaming only").c_str() : "off");
		}
		if (p->require_structured_output)
			printf("  every request must set response_format (json_object or "
				"json_schema)\n");
		printf("  clients: %s\n", cl.empty() ? "none" : cl.dump().c_str());
		return (0);
	}
	if (sub == "use")
	{
		if (membrane_find_profile(cfg, name) == NULL)
			return (fail(want_json, "CLI_ERROR", "no profile '" + name + "'"));
		cfg.default_profile = name;
		if (int rc = save())
			return (rc);
		printf("%s clients without a key now use '%s'\n",
			membrane_ui_sym_ok().c_str(), name.c_str());
		return (0);
	}
	if (sub == "add")
	{
		s_membrane_profile	p;

		p.name = name;
		for (size_t i = 2; i < args.size(); ++i)
		{
			int			*field = NULL;
			const std::string	&a = args[i];

			if (a == "--require-json")
			{
				p.require_structured_output = true;
				continue ;
			}
			if (a == "--models" && i + 1 < args.size())
			{
				std::string	list = args[++i];
				size_t		start = 0;

				while (start <= list.size())
				{
					size_t	c = list.find(',', start);
					std::string	m = list.substr(start, c == std::string::npos
						? std::string::npos : c - start);

					if (!m.empty())
						p.models.push_back(m);
					if (c == std::string::npos)
						break ;
					start = c + 1;
				}
				continue ;
			}
			if (a == "--priority") field = &p.priority;
			else if (a == "--fallbacks") field = &p.max_fallbacks;
			else if (a == "--concurrency") field = &p.max_concurrency;
			else if (a == "--queue") field = &p.queue_limit;
			else if (a == "--max-tokens") field = &p.max_tokens_cap;
			else if (a == "--deadline-ms") field = &p.default_deadline_ms;
			if (field == NULL || i + 1 >= args.size())
				return (fail(want_json, "CLI_ERROR", usage));
			*field = atoi(args[++i].c_str());
		}
		cfg.profiles.push_back(p);
		if (int rc = save())
			return (rc);
		printf("%s profile '%s' added\n", membrane_ui_sym_ok().c_str(),
			name.c_str());
		return (0);
	}
	if (sub == "remove")
	{
		const s_membrane_profile	*p = membrane_find_profile(cfg, name);

		if (p == NULL || p->builtin)
			return (fail(want_json, "CLI_ERROR", "'" + name + "' is not a "
				"profile you added (built-in profiles cannot be removed)"));
		for (const auto &c : cfg.clients)
			if (c.profile == name)
				return (fail(want_json, "CLI_ERROR", "client '" + c.name
					+ "' uses '" + name + "' -- remove or move it first"));
		if (cfg.default_profile == name)
			cfg.default_profile = "default";
		for (size_t i = 0; i < cfg.profiles.size(); ++i)
			if (cfg.profiles[i].name == name)
				cfg.profiles.erase(cfg.profiles.begin() + (long)i);
		if (int rc = save())
			return (rc);
		printf("%s profile '%s' removed\n", membrane_ui_sym_ok().c_str(),
			name.c_str());
		return (0);
	}
	if (sub == "add-client")
	{
		std::string	prof;
		std::string	key;

		for (size_t i = 2; i + 1 < args.size(); ++i)
			if (args[i] == "--profile")
				prof = args[i + 1];
		if (prof.empty() || membrane_find_profile(cfg, prof) == NULL)
			return (fail(want_json, "CLI_ERROR", "add-client needs --profile "
				"with an existing profile (see `membrane profile list`)"));
		if (!random_key(&key))
			return (fail(want_json, "IO_ERROR", "could not read random bytes "
				"from the operating system"));
		s_membrane_client	c;

		c.name = name;
		c.profile = prof;
		c.key_sha256 = membrane_sha256_hex(key.data(), key.size());
		cfg.clients.push_back(c);
		if (int rc = save())
			return (rc);
		if (want_json)
		{
			printf("%s\n", json({{"ok", true}, {"client", name},
				{"profile", prof}, {"key", key}}).dump(2).c_str());
			return (0);
		}
		printf("%s client '%s' -> profile '%s'\n\n  key: %s\n\n",
			membrane_ui_sym_ok().c_str(), name.c_str(), prof.c_str(),
			key.c_str());
		printf("Shown once; only its SHA-256 is stored. The app sends it as\n"
			"  Authorization: Bearer <key>\n"
			"(an OpenAI SDK sends its api_key this way).\n");
		return (0);
	}
	if (sub == "remove-client")
	{
		size_t	before = cfg.clients.size();

		for (size_t i = 0; i < cfg.clients.size(); ++i)
			if (cfg.clients[i].name == name)
				cfg.clients.erase(cfg.clients.begin() + (long)i);
		if (cfg.clients.size() == before)
			return (fail(want_json, "CLI_ERROR", "no client '" + name + "'"));
		if (int rc = save())
			return (rc);
		printf("%s client '%s' removed; its key no longer works\n",
			membrane_ui_sym_ok().c_str(), name.c_str());
		return (0);
	}
	return (fail(want_json, "CLI_ERROR", usage));
}

/* ---------------- workloads ---------------- */

static int	workloads_cmd(const std::vector<std::string> &args, bool want_json)
{
	json	live;

	(void)args;
	if (!fetch_workloads(&live))
		return (fail(want_json, "SERVER_UNREACHABLE", g_fetch_error));
	if (want_json)
	{
		printf("%s\n", live.dump(2).c_str());
		return (0);
	}
	const json	&sch = live["scheduler"];

	printf("%s  %d of %d decode slot(s) busy\n",
		paint(MEMBRANE_UI_BOLD, "Workloads").c_str(), sch.value("running", 0),
		sch.value("capacity", 0));
	for (auto it = sch["running_by_profile"].begin();
		it != sch["running_by_profile"].end(); ++it)
		printf("  %-14s running %d\n", it.key().c_str(), it.value().get<int>());
	if (sch["queued"].empty())
		printf("  nothing queued\n");
	for (const auto &q : sch["queued"])
		printf("  %-14s queued %lld ms  %s\n", q.value("profile", "").c_str(),
			(long long)q.value("waited_ms", (int64_t)0),
			paint(MEMBRANE_UI_DIM, q.value("waiting_reason", "")).c_str());
	printf("\n%s  RAM %s   VRAM %s",
		paint(MEMBRANE_UI_BOLD, "Reserved").c_str(),
		membrane_format_size(live["reserved"].value("host_bytes",
			(uint64_t)0)).c_str(),
		membrane_format_size(live["reserved"].value("device_bytes",
			(uint64_t)0)).c_str());
	printf("   (budget: %s)\n", live.value("budget_configured", false)
		? "`membrane budget status`" : "none");
	if (!live["recent_decisions"].empty())
	{
		const json	&rd = live["recent_decisions"];
		size_t		from = rd.size() > 5 ? rd.size() - 5 : 0;

		printf("\n%s\n", paint(MEMBRANE_UI_BOLD, "Recent decisions").c_str());
		for (size_t i = from; i < rd.size(); ++i)
		{
			std::string	o = rd[i].value("outcome", "");

			printf("  %-14s %-20s %s\n", rd[i].value("profile", "").c_str(),
				paint(o == "admitted" ? MEMBRANE_UI_OK : MEMBRANE_UI_WARN, o)
					.c_str(), rd[i].value("reason", "").c_str());
		}
	}
	if (!live.value("config_ok", true))
		printf("\n%s %s\n", membrane_ui_sym_err().c_str(),
			live.value("config_error", "").c_str());
	return (0);
}

int	membrane_workload_cmd_dispatch(const std::string &command,
		const std::vector<std::string> &args, bool want_json)
{
	if (command == "budget")
		return (budget_cmd(args, want_json));
	if (command == "profile")
		return (profile_cmd(args, want_json));
	return (workloads_cmd(args, want_json));
}
