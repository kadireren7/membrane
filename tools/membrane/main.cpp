#include <cerrno>
#include "membrane/cpu_baseline.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "llama.h"

#include "model_cmd.h"
#include "server.h"
#include "server_config.h"
#include "service_cmd.h"
#include "status_client.h"
#include "doctor_cmd.h"
#include "setup_cmd.h"
#include "use_cmd.h"
#include "chat_cmd.h"
#include "plan_cmd.h"
#include "observe_cmd.h"
#include "advise_cmd.h"
#include "adaptive_cmd.h"
#include "workload_cmd.h"
#include "calibrate_cmd.h"
#include "ui.h"
#include "dashboard_cmd.h"
#include "models_cmd.h"
#include "orchestrate_cmd.h"
#include "apply_cmd.h"
#include "runtime_cmd.h"
#include "product_cli.h"

using json = nlohmann::json;

/*
 * `membrane`, the product CONTROL CLI -- distinct from `membrane-run`,
 * which stays the inference entry point (backwards compatible, unchanged
 * since Mega Phase A, PR A2). `membrane model ...` (A2), `membrane serve`
 * (A3, the local OpenAI-compatible HTTP server -- see server.h),
 * `membrane status` (A4 -- a thin HTTP client against a running
 * instance), and `membrane service ...` (Mega Phase B, PR B1 -- manages
 * membrane.service as a systemd --user unit, see service_cmd.h) are all
 * here. `membrane serve` itself is completely unchanged by PR B1 --
 * still the direct foreground/debug entry point service_cmd.cpp's
 * generated unit's own ExecStart calls.
 */

static void	print_usage(FILE *out)
{
	fprintf(out, "membrane %s -- hardware-aware memory intelligence and "
		"control for local LLM inference\n\n", MEMBRANE_VERSION);
	fprintf(out, "Start here:\n");
	fprintf(out, "  membrane                           a status screen with "
		"the next step\n");
	fprintf(out, "  membrane models                    what is installed "
		"(also: models available, models recommend)\n");
	fprintf(out, "  membrane use [MODEL]               install/select a "
		"model (a numbered list on a terminal)\n");
	fprintf(out, "  membrane chat                      talk to it\n");
	fprintf(out, "  membrane doctor                    check that "
		"everything works\n\n");
	fprintf(out, "Understand memory (read-only):  plan -> observe -> "
		"advise\n");
	fprintf(out, "Change things (explicit):       apply (dry run by "
		"default)   adaptive (opt-in)\n");
	fprintf(out, "Pick a runtime:                 run MODEL   runtime "
		"list|inspect\n");
	fprintf(out, "Serve to apps:                  serve | service ... "
		"(OpenAI-compatible API, loopback only)\n");
	fprintf(out, "Share it between apps:          budget   profile   "
		"workloads   calibrate (opt-in)\n\n");
	fprintf(out, "Human output is the default; add --json for machines and "
		"--verbose for every detail. Docs: docs/quickstart.md, "
		"docs/cli-reference.md\n\n");
	fprintf(out, "All commands:\n");
	fprintf(out, "  membrane model add NAME PATH      register a local "
		"GGUF model under NAME\n");
	fprintf(out, "  membrane model remove NAME        unregister NAME\n");
	fprintf(out, "  membrane model list                list every "
		"registered model\n");
	fprintf(out, "  membrane model inspect NAME       show one "
		"registered model's details\n");
	fprintf(out, "  membrane model use NAME           set NAME as the "
		"default model for `membrane serve`\n");
	fprintf(out, "  membrane model search [QUERY]     search the built-in "
		"model catalog (offline, no network)\n");
	fprintf(out, "  membrane model info NAME          show one catalog "
		"model's full detail (variants, sizes, license)\n");
	fprintf(out, "  membrane model install NAME       download and "
		"register a catalog model (see install options)\n");
	fprintf(out, "  membrane model uninstall NAME     delete a "
		"catalog-installed model's file and unregister it\n");
	fprintf(out, "  membrane use MODEL                 select/activate "
		"MODEL -- installs it first (with consent) if not already "
		"installed\n");
	fprintf(out, "  membrane plan MODEL                READ-ONLY: show "
		"the hardware-aware plan MEMBRANE would use for MODEL (see "
		"plan options)\n");
	fprintf(out, "  membrane runtime list              READ-ONLY: list "
		"the inference runtimes this build can describe\n");
	fprintf(out, "  membrane runtime inspect ID        READ-ONLY: show "
		"one runtime's identity and capability matrix\n");
	fprintf(out, "  membrane runtime models ID         READ-ONLY: list "
		"an external runtime's own models (e.g. ollama)\n");
	fprintf(out, "  membrane runtime model inspect ID MODEL\n"
		"                                     READ-ONLY: show one "
		"external-runtime model's metadata\n");
	fprintf(out, "  membrane observe                   READ-ONLY: "
		"point-in-time facts (RAM, GPU, model, context, KV, service), "
		"each labeled measured/estimated/...\n");
	fprintf(out, "  membrane advise                    READ-ONLY: "
		"explainable memory-pressure findings + capability-aware "
		"recommendations -- never applies anything (see advise "
		"options)\n");
	fprintf(out, "  membrane apply                     MUTATING, dry-run by "
		"default: shows what advice could be applied; --yes applies it "
		"(see apply options)\n");
	fprintf(out, "  membrane budget [status|set|clear]  resource budget for "
		"the server: RAM/VRAM limits on MEMBRANE's own estimated use\n");
	fprintf(out, "  membrane profile [list|show|use|add|add-client]\n"
		"                                     workload profiles (priority, "
		"queue, concurrency) and client keys\n");
	fprintf(out, "  membrane workloads                 what the running server "
		"is doing now: running, queued, reserved\n");
	fprintf(out, "  membrane calibrate MODEL|status|clear\n"
		"                                     OPT-IN: measure a model's memory "
		"and speed on this computer (~1 min)\n");
	fprintf(out, "  membrane adaptive status|enable|disable\n"
		"                                     OPT-IN bounded runtime "
		"adaptation (off by default; see adaptive options)\n");
	fprintf(out, "  membrane models [available|recommend]\n"
		"                                     installed models; the "
		"catalog; what suits this computer\n");
	fprintf(out, "  membrane run MODEL                 choose the runtime that "
		"fits MODEL on this machine, say why, then use it (see run options)\n");
	fprintf(out, "  membrane chat [MODEL]              interactive "
		"terminal chat with the local server (see membrane chat "
		"--help)\n");
	fprintf(out, "  membrane serve                    start a local "
		"OpenAI-compatible HTTP server (foreground)\n");
	fprintf(out, "  membrane status                    check a running "
		"`membrane serve`/service instance\n");
	fprintf(out, "  membrane doctor                    unified diagnostic: "
		"installation, hardware, registry, config, service, HTTP\n");
	fprintf(out, "  membrane setup                     guided first-run: "
		"register a model, install/start the service, verify it\n");
	fprintf(out, "  membrane service install           install membrane."
		"service as a systemd --user unit\n");
	fprintf(out, "  membrane service uninstall         remove it\n");
	fprintf(out, "  membrane service start|stop|restart\n");
	fprintf(out, "                                      control the "
		"installed service\n");
	fprintf(out, "  membrane service status             systemd state + "
		"live HTTP status combined\n");
	fprintf(out, "  membrane service logs [-n N]       recent journalctl "
		"output (default 50 lines)\n");
	fprintf(out, "\n");
	fprintf(out, "service install options:\n");
	fprintf(out, "  --exec-path PATH                    use PATH instead "
		"of this binary's own real path\n");
	fprintf(out, "  --force                              overwrite a "
		"same-named unit MEMBRANE did not create\n");
	fprintf(out, "\n");
	fprintf(out, "setup options:\n");
	fprintf(out, "  --model PATH                        GGUF to register "
		"(prompted for interactively if omitted)\n");
	fprintf(out, "  --model-name NAME                   name to register "
		"it under (derived from the filename if omitted)\n");
	fprintf(out, "  --yes                                assume safe "
		"defaults, never prompt (for automation)\n");
	fprintf(out, "  --no-service                         skip service "
		"install/start (e.g. no systemd in this environment)\n");
	fprintf(out, "\n");
	fprintf(out, "install options:\n");
	fprintf(out, "  --quant QUANT                       exact variant to "
		"install, e.g. Q4_K_M (default: the largest variant\n");
	fprintf(out, "                                       "
		"real, current host memory is estimated to fit -- see\n");
	fprintf(out, "                                       "
		"docs/model-variant-selection.md)\n");
	fprintf(out, "  --variant QUANT                     alias for --quant\n");
	fprintf(out, "  --dry-run                           show which "
		"variant would be selected/why, no download\n");
	fprintf(out, "\n");
	fprintf(out, "use options (see docs/model-lifecycle.md):\n");
	fprintf(out, "  --quant QUANT / --variant QUANT     variant to "
		"install if MODEL is not installed yet\n");
	fprintf(out, "  --yes / -y                           allow an "
		"unattended download with no interactive prompt\n");
	fprintf(out, "\n");
	fprintf(out, "plan options (see docs/planner-v2-foundation.md):\n");
	fprintf(out, "  --ctx auto|N                        context target "
		"(default: auto)\n");
	fprintf(out, "  --kv native|q8|q5|adaptive          KV precision "
		"target (default: adaptive if a GPU is present, else native)\n");
	fprintf(out, "  --gpu-layers all|auto|N             GPU layer target "
		"(default: auto)\n");
	fprintf(out, "  --quant QUANT / --variant QUANT     variant to plan "
		"for (catalog-only models; ignored for an installed model)\n");
	fprintf(out, "  --runtime ID                        READ-ONLY: assess "
		"which planned/requested settings runtime ID\n"
		"                                     can control (membrane-native, "
		"ollama); applies nothing\n");
	fprintf(out, "\n");
	fprintf(out, "apply options (see docs/active-control.md):\n");
	fprintf(out, "  (default)                           DRY RUN -- nothing "
		"is changed\n");
	fprintf(out, "  --yes / -y                          actually apply "
		"(required when not on a TTY)\n");
	fprintf(out, "  --runtime ID                        membrane-native "
		"(default) or ollama\n");
	fprintf(out, "  --context N|auto, --kv native|q8|q5|auto, --kv-placement "
		"default|cpu|gpu|auto, --gpu-layers all|auto|N\n");
	fprintf(out, "                                      explicit setting "
		"requests, validated by Planner v2 first\n");
	fprintf(out, "  --unload M, --activate M, --pin M, --unpin M, --reload "
		"[--model M]\n");
	fprintf(out, "                                      explicit model "
		"residency actions\n");
	fprintf(out, "\n");
	fprintf(out, "run options (see docs/orchestration.md):\n");
	fprintf(out, "  --runtime auto|membrane-native|ollama|vllm   default auto: "
		"consider every runtime\n");
	fprintf(out, "  --intent general|interactive|memory_saving|long_context  "
		"default general\n");
	fprintf(out, "  --explain                           choose and explain; "
		"change nothing\n");
	fprintf(out, "\n");
	fprintf(out, "adaptive options (see docs/adaptive-runtime.md):\n");
	fprintf(out, "  status                              live controller "
		"state (or the saved policy if the service is stopped)\n");
	fprintf(out, "  enable [--mode observe|recommend|apply]  default "
		"recommend (never changes anything); apply needs --yes or a TTY "
		"confirmation\n");
	fprintf(out, "         [--runtime ID] [--allow context,kv_precision,"
		"kv_placement,gpu_layers,unload] [--interval S] [--cooldown S]\n");
	fprintf(out, "  disable                             turn it off\n");
	fprintf(out, "\n");
	fprintf(out, "advise options (see docs/memory-intelligence.md):\n");
	fprintf(out, "  --runtime ID                        runtime to assess "
		"(membrane-native, ollama) -- default membrane-native\n");
	fprintf(out, "\n");
	fprintf(out, "serve options:\n");
	fprintf(out, "  --port N                           listen port "
		"(default 8642)\n");
	fprintf(out, "  --bind ADDRESS                     bind address "
		"(default 127.0.0.1 -- loopback only)\n");
	fprintf(out, "  --allow-non-loopback                required to bind "
		"any address other than 127.0.0.1/localhost;\n");
	fprintf(out, "                                      the server has "
		"NO authentication, see --help output above\n");
	fprintf(out, "\n");
	fprintf(out, "status options:\n");
	fprintf(out, "  --port N                           port to check "
		"(default 8642)\n");
	fprintf(out, "  --bind ADDRESS                     address to check "
		"(default 127.0.0.1)\n");
	fprintf(out, "\n");
	fprintf(out, "Options:\n");
	fprintf(out, "  --json                             machine-readable "
		"JSON output (never colored)\n");
	fprintf(out, "  --no-color                         plain output (also "
		"honored: NO_COLOR; color is only used on a terminal)\n");
	fprintf(out, "  --help                             show this help\n");
	fprintf(out, "  --version                          show version\n");
	fprintf(out, "\n");
	fprintf(out, "The registry is stored at $XDG_DATA_HOME/membrane/"
		"models.json\n");
	fprintf(out, "(or $HOME/.local/share/membrane/models.json if "
		"XDG_DATA_HOME is unset).\n");
	fprintf(out, "\n");
	fprintf(out, "membrane-run remains the inference entry point -- see "
		"membrane-run --help.\n");
}

static int	membrane_main(int argc, char **argv)
{
	std::vector<std::string>	args;
	bool						want_json = false;
	int							i;

	/* Special-cased BEFORE the generic --help/--json scan below so
	 * `membrane chat --help` shows chat's own per-command help text
	 * (Section 20 of the task) instead of this file's top-level usage --
	 * every other subcommand's `--help` is still intercepted globally by
	 * that scan, unchanged, pre-existing behavior (deliberately out of
	 * this prompt's narrow scope). `membrane chat` is also the one
	 * subcommand that reads raw stdin itself (an interactive REPL), so
	 * it parses its own remaining argv directly rather than going
	 * through the shared want_json/args plumbing below, which no other
	 * subcommand needs either. */
	if (argc >= 2 && std::string(argv[1]) == "chat")
	{
		std::vector<std::string>	chat_args;

		for (int k = 2; k < argc; ++k)
			chat_args.push_back(argv[k]);
		return (membrane_chat_cmd_dispatch(chat_args, false));
	}
	bool						no_color = false;

	/* Backend/device enumeration chatter ("ggml_vulkan: Found 2 Vulkan
	 * devices", "register_backend: ...") is engine logging, not product
	 * output: silence it for every command except `serve` (where it is
	 * useful in a log). MEMBRANE_LOG=1 turns it back on anywhere. */
	if (!(argc >= 2 && std::string(argv[1]) == "serve")
		&& getenv("MEMBRANE_LOG") == NULL)
		llama_log_set([](enum ggml_log_level, const char *, void *) {},
			NULL);

	for (int k = 1; k < argc; ++k)
		if (std::string(argv[k]) == "--no-color")
			no_color = true;
	membrane_ui_configure(no_color);
	i = 1;
	while (i < argc)
	{
		std::string	a = argv[i];

		if (a == "--json")
			want_json = true;
		else if (a == "--no-color")
			;			/* consumed above, before any output is styled */
		else if (a == "--help" || a == "-h")
			return (print_usage(stdout), MEMBRANE_EXIT_SUCCESS);
		else if (a == "--version")
			return (printf("membrane %s\n", MEMBRANE_VERSION),
				MEMBRANE_EXIT_SUCCESS);
		else
			args.push_back(a);
		i++;
	}
	if (args.empty())
		return (membrane_dashboard_cmd_dispatch(want_json));
	if (args[0] == "help")
		return (print_usage(stdout), MEMBRANE_EXIT_SUCCESS);
	if (args[0] == "model")
	{
		std::vector<std::string>	model_args(args.begin() + 1,
				args.end());

		return (membrane_model_cmd_dispatch(model_args, want_json));
	}
	if (args[0] == "use")
	{
		std::vector<std::string>	use_args(args.begin() + 1, args.end());

		return (membrane_use_cmd_dispatch(use_args, want_json));
	}
	if (args[0] == "plan")
	{
		std::vector<std::string>	plan_args(args.begin() + 1, args.end());

		return (membrane_plan_cmd_dispatch(plan_args, want_json));
	}
	if (args[0] == "runtime")
	{
		std::vector<std::string>	runtime_args(args.begin() + 1,
				args.end());

		return (membrane_runtime_cmd_dispatch(runtime_args, want_json));
	}
	if (args[0] == "observe")
	{
		std::vector<std::string>	observe_args(args.begin() + 1,
				args.end());

		return (membrane_observe_cmd_dispatch(observe_args, want_json));
	}
	if (args[0] == "advise")
	{
		std::vector<std::string>	advise_args(args.begin() + 1,
				args.end());

		return (membrane_advise_cmd_dispatch(advise_args, want_json));
	}
	if (args[0] == "models")
	{
		std::vector<std::string>	models_args(args.begin() + 1, args.end());

		return (membrane_models_cmd_dispatch(models_args, want_json));
	}
	if (args[0] == "run")
	{
		std::vector<std::string>	run_args(args.begin() + 1, args.end());

		return (membrane_run_cmd_dispatch(run_args, want_json));
	}
	if (args[0] == "calibrate")
	{
		std::vector<std::string>	cal_args(args.begin() + 1, args.end());

		return (membrane_calibrate_cmd_dispatch(cal_args, want_json));
	}
	if (args[0] == "budget" || args[0] == "profile" || args[0] == "workloads")
	{
		std::vector<std::string>	wl_args(args.begin() + 1, args.end());

		return (membrane_workload_cmd_dispatch(args[0], wl_args, want_json));
	}
	if (args[0] == "adaptive")
	{
		std::vector<std::string>	adaptive_args(args.begin() + 1, args.end());

		return (membrane_adaptive_cmd_dispatch(adaptive_args, want_json));
	}
	if (args[0] == "apply")
	{
		std::vector<std::string>	apply_args(args.begin() + 1, args.end());

		return (membrane_apply_cmd_dispatch(apply_args, want_json));
	}
	if (args[0] == "serve")
	{
		/* Section 8 of the Mega Phase B task: `membrane serve` (no
		 * flags) reads listen_address/port from the persistent config
		 * so a `membrane service install`-generated unit's own
		 * ExecStart can stay a plain "<path> serve" -- changing the
		 * port/bind later never requires regenerating/reinstalling the
		 * unit. An explicit --port/--bind on the command line always
		 * wins (checked via want_port/want_bind, same "explicit beats
		 * implicit" convention every other flag in this project uses).
		 * A missing/malformed config is never fatal here -- membrane_
		 * server_config_load() itself already falls back to defaults
		 * for "file does not exist"; a genuinely malformed config
		 * (parse error/bad schema) is reported but does not block
		 * startup, since sensible defaults are always available. */
		membrane_server_config_t		cfg
				= membrane_server_config_defaults();
		membrane_server_config_error_t	cfg_err;
		std::string						config_path
				= membrane_server_config_resolve_path();

		if (!config_path.empty()
			&& !membrane_server_config_load(config_path, &cfg, &cfg_err))
			fprintf(stderr, "membrane serve: WARNING -- could not read "
				"server config, using defaults: %s\n",
				cfg_err.message.c_str());
		membrane_server_options_t	opts;

		opts.bind_address = cfg.listen_address;
		opts.port = cfg.port;
		opts.default_model = cfg.default_model;
		opts.allow_non_loopback = false;
		for (i = 1; i < (int)args.size(); ++i)
		{
			if (args[i] == "--port" && i + 1 < (int)args.size())
				opts.port = atoi(args[++i].c_str());
			else if (args[i] == "--bind" && i + 1 < (int)args.size())
				opts.bind_address = args[++i];
			else if (args[i] == "--allow-non-loopback")
				opts.allow_non_loopback = true;
			else
			{
				fprintf(stderr, "membrane serve: unknown option '%s'\n",
					args[i].c_str());
				return (MEMBRANE_EXIT_CLI_ERROR);
			}
		}
		return (membrane_server_run(opts));
	}
	if (args[0] == "service")
	{
		std::vector<std::string>	service_args(args.begin() + 1,
				args.end());

		return (membrane_service_cmd_dispatch(service_args, want_json));
	}
	if (args[0] == "doctor")
	{
		std::vector<std::string>	doctor_args(args.begin() + 1,
				args.end());

		return (membrane_doctor_cmd_dispatch(doctor_args, want_json));
	}
	if (args[0] == "setup")
	{
		std::vector<std::string>	setup_args(args.begin() + 1,
				args.end());

		return (membrane_setup_cmd_dispatch(setup_args, want_json));
	}
	if (args[0] == "status")
	{
		std::string	bind = "127.0.0.1";
		int			port = 8642;

		for (i = 1; i < (int)args.size(); ++i)
		{
			if (args[i] == "--port" && i + 1 < (int)args.size())
				port = atoi(args[++i].c_str());
			else if (args[i] == "--bind" && i + 1 < (int)args.size())
				bind = args[++i];
			else
			{
				fprintf(stderr, "membrane status: unknown option '%s'\n",
					args[i].c_str());
				return (MEMBRANE_EXIT_CLI_ERROR);
			}
		}
		json	j;

		if (!membrane_fetch_server_status(bind, port, &j))
		{
			if (want_json)
				printf("{\"running\":false}\n");
			else
				printf("MEMBRANE server\n  running: no (no response from "
					"http://%s:%d)\n", bind.c_str(), port);
			return (MEMBRANE_EXIT_SUCCESS);
		}
		if (want_json)
			printf("%s\n", j.dump().c_str());
		else
		{
			printf("MEMBRANE server\n");
			membrane_print_server_status_human(j);
		}
		return (MEMBRANE_EXIT_SUCCESS);
	}
	fprintf(stderr, "membrane: unknown command '%s'\n", args[0].c_str());
	print_usage(stderr);
	return (MEMBRANE_EXIT_CLI_ERROR);
}

/* Every command's stdout (above all `--json`, which scripts parse) is
 * flushed here, while the whole program is still alive, instead of being
 * left to the C runtime's exit-time flush; and a failed write is never
 * reported as success. Stability audit (2026-12): a Windows CI run once
 * received `observe --json` cut off after the first 4 KiB stdio buffer
 * while the process exited 0. The cause was not reproduced; this makes
 * such a failure loud instead of silent. A reader that stopped early
 * (`membrane observe | head`, EPIPE) is not a failure. */
int	main(int argc, char **argv)
{
	const char	*missing = membrane_cpu_missing_feature();

	if (missing != NULL)
	{
		fprintf(stderr, "membrane: this package needs an x86-64 CPU with "
			"AVX2, FMA and F16C (missing: %s).\n"
			"See docs/support-matrix.md (CPU requirements).\n", missing);
		return (MEMBRANE_EXIT_RUNTIME_ERROR);
	}

	int	rc = membrane_main(argc, argv);

	errno = 0;
	if (fflush(stdout) != 0 && errno != EPIPE)
	{
		fprintf(stderr, "membrane: writing to standard output failed\n");
		if (rc == MEMBRANE_EXIT_SUCCESS)
			rc = MEMBRANE_EXIT_RUNTIME_ERROR;
	}
	return (rc);
}
