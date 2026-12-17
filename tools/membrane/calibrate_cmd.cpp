#include "calibrate_cmd.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <sys/stat.h>

#include <nlohmann/json.hpp>

#include "calibration.h"
#include "fs_util.h"
#include "kv_store_telemetry.h"
#include "model_resolve.h"
#include "model_views.h"
#include "registry_core.h"
#include "server_runtime.h"
#include "ui.h"

using json = nlohmann::json;

/*
 * Milestone Q. Measures, in THIS process, what one model costs on this
 * computer, using the exact plan `membrane serve` would load it with:
 *
 *   1. process memory before loading            -> baseline
 *   2. load (timed), one short warm-up request  -> model memory = now - baseline
 *   3. one short request at contexts 512, 1024, 2048 and 4096
 *                                               -> extra memory per context
 *   4. one ~300-token prompt, 48 generated tokens -> throughput
 *
 * Process memory is the working set (Windows), /proc VmRSS (Linux) or the
 * mach resident size (macOS). GPU memory is not measured.
 */

static std::atomic<bool>	g_cancel{false};

static void	on_sigint(int sig)
{
	(void)sig;
	g_cancel.store(true);
}

static uint64_t	rss_now(bool *ok)
{
	membrane_kv_store_rss_t	r;

	membrane_kv_store_read_rss(&r);
	*ok = r.proc_status_ok != 0;
	return (r.vm_rss_kb * 1024ull);
}

static std::string	mib(uint64_t b)
{
	char	buf[32];

	snprintf(buf, sizeof(buf), "%.1f MiB", (double)b / (1024.0 * 1024.0));
	return (buf);
}

static std::string	utc_now(void)
{
	time_t	t = time(NULL);
	struct tm	tmv;
	char	buf[32];

#ifdef _WIN32
	gmtime_s(&tmv, &t);
#else
	gmtime_r(&t, &tmv);
#endif
	strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
	return (buf);
}

static int	fail(bool want_json, const std::string &code, const std::string &msg)
{
	if (want_json)
		printf("%s\n", json{{"ok", false}, {"error", {{"code", code},
			{"message", msg}}}}.dump(2).c_str());
	else
		fprintf(stderr, "%s %s\n", membrane_ui_sym_err().c_str(), msg.c_str());
	return (code == "CANCELLED" ? 130 : 2);
}

static bool	resolve_entry(const std::string &query, bool want_json,
				membrane_registry_entry_t *out, std::string *err)
{
	membrane_registry_t			reg;
	membrane_registry_error_t	rerr;
	std::string					name = query;

	if (!membrane_registry_load(membrane_registry_resolve_path(), &reg, &rerr))
		return (*err = "cannot read the model registry: " + rerr.message, false);
	if (membrane_registry_find(reg, name) == NULL)
	{
		membrane_resolve_io_t		io = want_json ? membrane_resolve_io_t()
			: membrane_resolve_io_for_terminal();
		membrane_resolve_result_t	rr = membrane_model_resolve(query,
			membrane_model_candidates(false), "membrane calibrate", io);

		if ((rr.status != MEMBRANE_RESOLVE_EXACT
				&& rr.status != MEMBRANE_RESOLVE_CONFIRMED) || !rr.installed)
			return (*err = rr.message.empty() ? "no installed model named '"
				+ query + "' (see `membrane models`)" : rr.message, false);
		name = rr.id;
	}
	const membrane_registry_entry_t	*e = membrane_registry_find(reg, name);

	if (e == NULL)
		return (*err = "no installed model named '" + name + "'", false);
	*out = *e;
	return (true);
}

static bool	run_one(membrane_model_session_t *s, const membrane_run_opts_t &base,
				const std::string &prompt, uint32_t ctx, int gen_tokens,
				membrane_generation_result_t *res)
{
	membrane_run_opts_t				o = base;
	membrane_generation_request_t	rq = {};

	o.gen_tokens = gen_tokens;
	rq.o = &o;
	rq.prompt_text = prompt;
	rq.ctx_size = ctx;
	rq.cancel_flag = &g_cancel;
	rq.parse_special_tokens = false;
	rq.hide_control_tokens = true;
	*res = membrane_generation_result_t();
	return (membrane_session_generate(s, rq, res) && res->ok && !res->cancelled);
}

static int	calibrate(const std::string &query, bool yes, bool want_json)
{
	membrane_registry_entry_t	entry;
	std::string					err;
	bool						ok = false;

	if (!resolve_entry(query, want_json, &entry, &err))
		return (fail(want_json, "NOT_FOUND", err));
	rss_now(&ok);
	if (!ok)
		return (fail(want_json, "UNSUPPORTED", "this platform does not "
			"report process memory, so nothing can be measured"));

	uint32_t	max_ctx = 4096;

	if (entry.model_max_context > 0 && entry.model_max_context < max_ctx)
		max_ctx = (uint32_t)entry.model_max_context;
	if (max_ctx < 1024)
		return (fail(want_json, "UNSUPPORTED", "the model's context is too "
			"small to calibrate (needs 1024 tokens)"));
	if (!yes)
	{
		if (want_json || !membrane_ui_is_tty())
			return (fail(want_json, "CONFIRMATION_REQUIRED", "calibration "
				"loads the model and runs short requests; add --yes to start"));
		printf("Calibrate %s on this computer\n\n", entry.name.c_str());
		printf("  What      loads the model once in this process and runs 6 "
			"short requests\n"
			"            (contexts 512-%u, 8 tokens each) plus one ~300-token "
			"prompt.\n", max_ctx);
		printf("  Uses      about %s RAM (model) + up to ~0.5 GB, for "
			"usually under a minute;\n"
			"            the GPU too if this model runs on it. If `membrane "
			"serve` has it loaded,\n"
			"            it is in memory twice while this runs.\n",
			mib(entry.file_size_bytes).c_str());
		printf("  Gives     measured load time, speed and memory per "
			"context; the server then\n"
			"            budgets this model's requests from measurements "
			"instead of estimates.\n");
		printf("  Privacy   stored only in %s; nothing is uploaded.\n",
			membrane_calibration_path().c_str());
		printf("  Stop      Ctrl+C at any time; nothing is saved unless all "
			"steps finish.\n\nStart? [y/N] ");
		fflush(stdout);
		std::string	line;

		if (!std::getline(std::cin, line) || (line != "y" && line != "Y"
				&& line != "yes"))
		{
			printf("Cancelled. Nothing was changed.\n");
			return (1);
		}
	}
	signal(SIGINT, on_sigint);

	membrane_runtime_t			rt;
	membrane_model_session_t	sess;
	membrane_run_error_t		oerr;
	membrane_run_opts_t			o;
	double						load_ms = 0;
	uint64_t					ws0 = rss_now(&ok);

	membrane_server_auto_opts(&o, entry.path.c_str(), 8);
	o.ctx_mode = MEMBRANE_RUN_CTX_EXPLICIT;
	o.ctx = max_ctx;
	membrane_runtime_init(&rt);
	if (!want_json)
		printf("Loading %s...\n", entry.name.c_str());
	if (!membrane_model_open(&rt, entry.path.c_str(), o, max_ctx, &sess, &oerr,
			NULL, &load_ms))
	{
		membrane_runtime_shutdown(&rt);
		return (fail(want_json, "MODEL_LOAD_FAILED", "the model could not be "
			"loaded: " + oerr.message));
	}

	s_membrane_calib_entry			ce;
	membrane_generation_result_t	res;
	model_shape_t					sh;
	const std::string				short_prompt = "The capital of France is";
	const uint32_t					ctxs[4] = {512, 1024, 2048, 4096};
	bool							good = run_one(&sess, o, short_prompt, 512,
										4, &res);

	membrane_read_model_shape(sess.model, &sh);
	ce.key = membrane_server_calib_key(sess, entry.path);
	ce.load_ms = load_ms;
	ce.model_theoretical_bytes = llama_model_size(sess.model);
	{
		uint64_t	ws = rss_now(&ok);

		ce.model_host_bytes = ws > ws0 ? ws - ws0 : 0;
	}
	for (int i = 0; good && i < 4 && ctxs[i] <= max_ctx; i++)
	{
		uint64_t				before = rss_now(&ok);
		s_membrane_calib_point	p;

		if (!want_json)
			printf("  context %u...\n", ctxs[i]);
		good = run_one(&sess, o, short_prompt, ctxs[i], 8, &res);
		if (!good)
			break ;
		uint64_t	peak = std::max(std::max(res.tel.rss_after_context.vm_rss_kb,
			res.tel.rss_after_prompt.vm_rss_kb), res.tel.rss_final.vm_rss_kb)
			* 1024ull;

		p.ctx = ctxs[i];
		p.observed_bytes = peak > before ? peak - before : 0;
		p.theoretical_bytes = membrane_native_kv_bytes(sh, ctxs[i]);
		ce.points.push_back(p);
	}
	if (good)
	{
		std::string	long_prompt;

		for (int i = 0; i < 20; i++)
			long_prompt += "Local language models run on personal computers "
				"with limited memory. ";
		if (!want_json)
			printf("  throughput...\n");
		good = run_one(&sess, o, long_prompt, 0, 48, &res);
		ce.prompt_tok_per_s = res.tel.prompt_tok_per_s;
		ce.decode_tok_per_s = res.tel.generation_tok_per_s;
	}
	membrane_model_close(&sess);
	membrane_runtime_shutdown(&rt);
	signal(SIGINT, SIG_DFL);
	if (g_cancel.load())
		return (fail(want_json, "CANCELLED", "cancelled; nothing was saved"));
	if (!good)
		return (fail(want_json, "MEASUREMENT_FAILED", "a calibration request "
			"failed; nothing was saved"));
	if (!membrane_calib_fit(ce.points, &ce.base_bytes, &ce.per_token_bytes,
			&err))
		return (fail(want_json, "MEASUREMENT_UNUSABLE", err + "; nothing was "
			"saved"));
	{
		std::vector<s_membrane_calib_point>	train;
		std::vector<s_membrane_calib_point>	test;

		for (const auto &p : ce.points)
			(p.ctx == 512 || p.ctx == 2048 ? train : test).push_back(p);
		ce.evaluation = membrane_calib_evaluate(train, test, ce.margin);
	}
	ce.measured_at = utc_now();

	std::vector<s_membrane_calib_entry>	all;
	bool								present = false;
	std::string							path = membrane_calibration_path();

	if (!membrane_calibration_load(path, &all, &present, &err))
		all.clear();
	for (size_t i = 0; i < all.size(); i++)
		if (all[i].key.model_path == ce.key.model_path)
			all.erase(all.begin() + (long)i--);
	all.push_back(ce);
	if (!membrane_calibration_save(path, all, &err))
		return (fail(want_json, "IO_ERROR", "could not save: " + err));

	if (want_json)
	{
		printf("%s\n", json{{"ok", true}, {"model", entry.name},
			{"saved_to", path}, {"calibration",
			membrane_calib_entry_to_json(ce)}}.dump(2).c_str());
		return (0);
	}
	printf("\n%s Calibrated %s on this computer (%s, %d GPU layers)\n\n",
		membrane_ui_sym_ok().c_str(), entry.name.c_str(),
		ce.key.backend.c_str(), ce.key.gpu_layers);
	printf("  %-11s %.1f s\n", "Load", ce.load_ms / 1000.0);
	printf("  %-11s prompt %.0f tokens/s, generation %.1f tokens/s\n", "Speed",
		ce.prompt_tok_per_s, ce.decode_tok_per_s);
	printf("  %-11s %s measured (%s from tensor sizes)\n", "Model RAM",
		mib(ce.model_host_bytes).c_str(),
		mib(ce.model_theoretical_bytes).c_str());
	printf("  %-11s %-7s %-12s %s\n", "Context", "tokens", "measured",
		"old estimate (KV only)");
	for (const auto &p : ce.points)
		printf("  %-11s %-7u %-12s %s\n", "", p.ctx,
			mib(p.observed_bytes).c_str(), mib(p.theoretical_bytes).c_str());
	if (ce.evaluation.value("ok", false))
	{
		const json	&t = ce.evaluation["theoretical"];
		const json	&c = ce.evaluation["calibrated"];

		printf("  %-11s held-out contexts: old estimate under %d of %zu "
			"(worst %.0f%% low), calibrated under %d (mean error %.0f%%)\n",
			"Accuracy", t["underestimates"].get<int>(), t["points"].size(),
			t["worst_underestimate_rel"].get<double>() * 100,
			c["underestimates"].get<int>(),
			c["mean_rel_error"].get<double>() * 100);
	}
	printf("  %-11s %s\n", "Saved", path.c_str());
	printf("\nA running server uses it for this model within a second, while "
		"the model, its GPU\noffload, the computer and MEMBRANE stay the same "
		"(`membrane calibrate status`).\n");
	return (0);
}

static int	status(bool want_json)
{
	std::vector<s_membrane_calib_entry>	all;
	bool								present = false;
	std::string							err;
	std::string							path = membrane_calibration_path();
	json								out = json::array();

	if (!membrane_calibration_load(path, &all, &present, &err))
		return (fail(want_json, "INVALID_CALIBRATION", err));
	for (const auto &e : all)
	{
		s_membrane_calib_key	cur = e.key;
		struct stat				sb;
		membrane_host_meminfo_t	mi;

		/* What can be checked without loading the model; GPU offload and
		 * backend are re-checked by the server at load time. */
		cur.cpu = membrane_calib_cpu_identity();
		cur.membrane_version = MEMBRANE_VERSION;
		membrane_read_host_meminfo(&mi);
		if (mi.ok)
			cur.ram_gib = (mi.total_bytes + (1ull << 29)) >> 30;
		if (stat(e.key.model_path.c_str(), &sb) == 0)
		{
			cur.model_bytes = (uint64_t)sb.st_size;
			cur.model_mtime_ns = membrane_stat_mtime_ns(sb);
		}
		else
			cur.model_bytes = 0;
		std::string	why = membrane_calib_key_diff(e.key, cur);
		json		j = membrane_calib_entry_to_json(e);

		j["current"] = why.empty();
		j["stale_reason"] = why;
		out.push_back(j);
	}
	if (want_json)
	{
		printf("%s\n", json{{"path", path}, {"entries", out}}.dump(2).c_str());
		return (0);
	}
	if (all.empty())
	{
		printf("No calibration yet. Calibration is optional: without it, "
			"budgets use estimates.\n\nNext:\n  membrane calibrate MODEL\n");
		return (0);
	}
	for (size_t i = 0; i < all.size(); i++)
	{
		const auto	&e = all[i];
		std::string	name = e.key.model_path;
		size_t		sl = name.find_last_of("/\\");

		if (sl != std::string::npos)
			name = name.substr(sl + 1);
		printf("%s %s  (%s, %d GPU layers, %s)\n", out[i]["current"].get<bool>()
			? membrane_ui_sym_ok().c_str() : membrane_ui_sym_warn().c_str(),
			name.c_str(), e.key.backend.c_str(), e.key.gpu_layers,
			e.measured_at.c_str());
		if (!out[i]["current"].get<bool>())
			printf("    stale: %s; not used. Run `membrane calibrate` again.\n",
				out[i]["stale_reason"].get<std::string>().c_str());
		printf("    model RAM %s, context %.0f B/token + %s, prompt %.0f tok/s, "
			"generation %.1f tok/s\n", mib(e.model_host_bytes).c_str(),
			e.per_token_bytes, mib((uint64_t)e.base_bytes).c_str(),
			e.prompt_tok_per_s, e.decode_tok_per_s);
	}
	printf("\nStored in %s (local only).\n", path.c_str());
	return (0);
}

static int	clear(const std::vector<std::string> &args, bool want_json)
{
	std::vector<s_membrane_calib_entry>	all;
	bool								present = false;
	std::string							err;
	std::string							path = membrane_calibration_path();
	size_t								before;

	if (!membrane_calibration_load(path, &all, &present, &err))
		all.clear();
	before = all.size();
	if (args.size() >= 2)
	{
		membrane_registry_entry_t	e;

		if (!resolve_entry(args[1], want_json, &e, &err))
			return (fail(want_json, "NOT_FOUND", err));
		for (size_t i = 0; i < all.size(); i++)
			if (all[i].key.model_path == e.path)
				all.erase(all.begin() + (long)i--);
	}
	else
		all.clear();
	if (present && !membrane_calibration_save(path, all, &err))
		return (fail(want_json, "IO_ERROR", err));
	if (want_json)
		printf("%s\n", json{{"ok", true}, {"removed", before - all.size()}}
			.dump(2).c_str());
	else
		printf("Removed %zu calibration(s). Budgets use estimates for those "
			"models again.\n", before - all.size());
	return (0);
}

int	membrane_calibrate_cmd_dispatch(const std::vector<std::string> &args,
		bool want_json)
{
	bool						yes = false;
	std::vector<std::string>	pos;

	for (const auto &a : args)
	{
		if (a == "--yes" || a == "-y")
			yes = true;
		else if (a == "--help" || a == "-h")
		{
			printf("Usage:\n"
				"  membrane calibrate MODEL [--yes]   measure MODEL on this "
				"computer (opt-in, ~1 minute)\n"
				"  membrane calibrate status          stored measurements and "
				"whether they still apply\n"
				"  membrane calibrate clear [MODEL]   forget measurements\n");
			return (0);
		}
		else if (!a.empty() && a[0] == '-')
			return (fail(want_json, "INVALID_ARGUMENT", "unknown option " + a));
		else
			pos.push_back(a);
	}
	if (pos.empty() || pos[0] == "status")
		return (status(want_json));
	if (pos[0] == "clear")
		return (clear(pos, want_json));
	if (pos.size() > 1)
		return (fail(want_json, "INVALID_ARGUMENT", "calibrate takes one "
			"model name"));
	return (calibrate(pos[0], yes, want_json));
}
