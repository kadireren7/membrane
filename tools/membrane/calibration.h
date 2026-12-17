#ifndef MEMBRANE_CALIBRATION_H
# define MEMBRANE_CALIBRATION_H

# include <cstdint>
# include <string>
# include <vector>

# include <nlohmann/json.hpp>

/*
 * v1.3 (Milestone Q): opt-in local calibration.
 *
 * `membrane calibrate MODEL` loads a model once and measures, on THIS
 * computer: load time, prompt and decode throughput, the process memory
 * the loaded model occupies, and the extra process memory one request
 * context takes at a few context sizes. The result is stored locally
 * (<config dir>/calibration.json) and used only while every part of its
 * key still matches -- otherwise it is reported as stale and ignored.
 *
 * Nothing here measures device (GPU) memory: llama.cpp exposes no
 * per-context device allocation figure and the process working set does
 * not include VRAM. Device estimates stay theoretical.
 *
 * Pure data + arithmetic: no llama.cpp, so it is unit-testable.
 */

struct	s_membrane_calib_key
{
	std::string	cpu;				/* CPU brand string, never a serial */
	std::string	gpus;				/* GPU device descriptions, "" = none */
	uint64_t	ram_gib = 0;		/* total RAM, rounded to GiB */
	std::string	backend;			/* "CPU", "Vulkan0", ... */
	std::string	membrane_version;
	std::string	model_path;
	uint64_t	model_bytes = 0;	/* file size */
	int64_t		model_mtime_ns = 0;
	int32_t		gpu_layers = 0;		/* layers offloaded in this plan */
};

/* "" if equal, else the first difference in words ("model file changed"). */
std::string	membrane_calib_key_diff(const s_membrane_calib_key &stored,
				const s_membrane_calib_key &current);

struct	s_membrane_calib_point
{
	uint32_t	ctx = 0;			/* context tokens of the request */
	uint64_t	observed_bytes = 0;	/* process memory added by it */
	uint64_t	theoretical_bytes = 0;	/* the v1.3 server estimate */
};

struct	s_membrane_calib_entry
{
	s_membrane_calib_key				key;
	std::string							measured_at;	/* UTC ISO-8601 */
	double								load_ms = 0;
	double								prompt_tok_per_s = 0;
	double								decode_tok_per_s = 0;
	uint64_t							model_host_bytes = 0;	/* observed */
	uint64_t							model_theoretical_bytes = 0;
	std::vector<s_membrane_calib_point>	points;
	/* bytes(ctx) = base + per_token * ctx, then the safety margin.
	 * Fitted so no measured point is above the estimate. */
	double								base_bytes = 0;
	double								per_token_bytes = 0;
	double								margin = 1.10;
	nlohmann::json						evaluation;	/* see docs/calibration.md */
};

/* Least-squares line through `pts` (>= 2 distinct ctx values), then the
 * intercept is raised until every point is covered. False if the data
 * cannot be fitted (fewer than 2 distinct contexts, negative slope). */
bool	membrane_calib_fit(const std::vector<s_membrane_calib_point> &pts,
			double *base, double *per_token, std::string *err);

/* Calibrated per-request host estimate for a context of `ctx` tokens:
 * (base + per_token * ctx) * margin, never below `theoretical`. */
uint64_t	membrane_calib_estimate(const s_membrane_calib_entry &e,
				uint64_t ctx, uint64_t theoretical);

/* Held-out evaluation: fit on `train`, predict `test`, compare with the
 * theoretical estimate at the same points. Reports absolute and relative
 * error for both estimators and counts underestimates (observed above the
 * estimate), which are the dangerous direction for admission control. */
nlohmann::json	membrane_calib_evaluate(
					const std::vector<s_membrane_calib_point> &train,
					const std::vector<s_membrane_calib_point> &test,
					double margin);

nlohmann::json	membrane_calib_entry_to_json(const s_membrane_calib_entry &e);
bool	membrane_calib_entry_from_json(const nlohmann::json &j,
			s_membrane_calib_entry *out, std::string *err);

/* <config dir>/calibration.json, or $MEMBRANE_CALIBRATION_PATH. */
std::string	membrane_calibration_path(void);
/* Missing file = empty list, present=false. Invalid = false + err. */
bool	membrane_calibration_load(const std::string &path,
			std::vector<s_membrane_calib_entry> *out, bool *present,
			std::string *err);
/* Replaces any entry for the same model path; atomic write. */
bool	membrane_calibration_save(const std::string &path,
			const std::vector<s_membrane_calib_entry> &entries,
			std::string *err);

/* Identity of this computer for the key: CPU brand string (x86 CPUID or
 * macOS sysctl), "" when unknown. No serial numbers, no MAC addresses. */
std::string	membrane_calib_cpu_identity(void);

#endif
