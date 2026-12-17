#include "calibration.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "fs_util.h"
#include "platform_paths.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
# if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
# else
#  include <cpuid.h>
# endif
#endif
#if defined(__APPLE__)
# include <sys/sysctl.h>
#endif

using json = nlohmann::json;

std::string	membrane_calib_key_diff(const s_membrane_calib_key &a,
				const s_membrane_calib_key &b)
{
	if (a.model_path != b.model_path)
		return ("a different model file");
	if (a.model_bytes != b.model_bytes || a.model_mtime_ns != b.model_mtime_ns)
		return ("the model file changed since calibration");
	if (a.membrane_version != b.membrane_version)
		return ("MEMBRANE was updated (" + a.membrane_version + " -> "
			+ b.membrane_version + ")");
	if (a.backend != b.backend)
		return ("a different backend (" + a.backend + " -> " + b.backend + ")");
	if (a.gpu_layers != b.gpu_layers)
		return ("a different GPU offload (" + std::to_string(a.gpu_layers)
			+ " -> " + std::to_string(b.gpu_layers) + " layers)");
	if (a.cpu != b.cpu)
		return ("a different CPU");
	if (a.gpus != b.gpus)
		return ("a different GPU");
	if (a.ram_gib != b.ram_gib)
		return ("a different amount of RAM");
	return ("");
}

bool	membrane_calib_fit(const std::vector<s_membrane_calib_point> &pts,
			double *base, double *per_token, std::string *err)
{
	double	n = 0;
	double	sx = 0;
	double	sy = 0;
	double	sxx = 0;
	double	sxy = 0;

	for (const auto &p : pts)
	{
		n += 1;
		sx += p.ctx;
		sy += (double)p.observed_bytes;
		sxx += (double)p.ctx * p.ctx;
		sxy += (double)p.ctx * (double)p.observed_bytes;
	}
	double	den = n * sxx - sx * sx;

	if (n < 2 || den <= 0)
		return (*err = "need measurements at two or more context sizes", false);
	double	b = (n * sxy - sx * sy) / den;
	double	a = (sy - b * sx) / n;

	if (b < 0)
		return (*err = "memory did not grow with context; the measurement "
			"is not usable (another program may have changed memory use)",
			false);
	/* Cover every measured point: an estimator meant for admission must
	 * not sit below what was actually observed. */
	for (const auto &p : pts)
		a = std::max(a, (double)p.observed_bytes - b * p.ctx);
	*base = std::max(0.0, a);
	*per_token = b;
	return (true);
}

uint64_t	membrane_calib_estimate(const s_membrane_calib_entry &e,
				uint64_t ctx, uint64_t theoretical)
{
	double	v = (e.base_bytes + e.per_token_bytes * (double)ctx) * e.margin;

	if (!(v > 0) || v > 1.8e19)
		return (theoretical);
	return (std::max<uint64_t>((uint64_t)std::ceil(v), theoretical));
}

static json	error_stats(const std::vector<s_membrane_calib_point> &test,
				const std::vector<uint64_t> &est)
{
	double	abs_sum = 0;
	double	rel_sum = 0;
	double	worst_under = 0;
	int		under = 0;
	json	rows = json::array();

	for (size_t i = 0; i < test.size(); i++)
	{
		double	obs = (double)test[i].observed_bytes;
		double	e = (double)est[i];
		double	diff = e - obs;

		abs_sum += std::fabs(diff);
		rel_sum += obs > 0 ? std::fabs(diff) / obs : 0;
		if (diff < 0)
		{
			under++;
			worst_under = std::max(worst_under, obs > 0 ? -diff / obs : 0);
		}
		rows.push_back({{"ctx", test[i].ctx}, {"observed_bytes",
			test[i].observed_bytes}, {"estimate_bytes", est[i]},
			{"error_bytes", (int64_t)diff}});
	}
	double	k = test.empty() ? 1 : (double)test.size();

	return (json{{"mean_abs_error_bytes", (uint64_t)(abs_sum / k)},
		{"mean_rel_error", rel_sum / k}, {"underestimates", under},
		{"worst_underestimate_rel", worst_under}, {"points", rows}});
}

json	membrane_calib_evaluate(const std::vector<s_membrane_calib_point> &train,
			const std::vector<s_membrane_calib_point> &test, double margin)
{
	s_membrane_calib_entry	e;
	std::string				err;
	std::vector<uint64_t>	theo;
	std::vector<uint64_t>	cal;

	e.margin = margin;
	if (!membrane_calib_fit(train, &e.base_bytes, &e.per_token_bytes, &err))
		return (json{{"ok", false}, {"error", err}});
	for (const auto &p : test)
	{
		theo.push_back(p.theoretical_bytes);
		/* Pure calibrated prediction (not floored at theoretical) so the
		 * two estimators are compared independently. */
		cal.push_back((uint64_t)std::ceil((e.base_bytes + e.per_token_bytes
			* p.ctx) * margin));
	}
	std::vector<uint32_t>	tr;

	for (const auto &p : train)
		tr.push_back(p.ctx);
	return (json{{"ok", true}, {"method", "fit on train contexts, predict "
		"held-out contexts"}, {"train_ctx", tr},
		{"theoretical", error_stats(test, theo)},
		{"calibrated", error_stats(test, cal)}});
}

json	membrane_calib_entry_to_json(const s_membrane_calib_entry &e)
{
	json	pts = json::array();

	for (const auto &p : e.points)
		pts.push_back({{"ctx", p.ctx}, {"observed_bytes", p.observed_bytes},
			{"theoretical_bytes", p.theoretical_bytes}});
	return (json{
		{"key", {{"cpu", e.key.cpu}, {"gpus", e.key.gpus},
			{"ram_gib", e.key.ram_gib}, {"backend", e.key.backend},
			{"membrane_version", e.key.membrane_version},
			{"model_path", e.key.model_path},
			{"model_bytes", e.key.model_bytes},
			{"model_mtime_ns", e.key.model_mtime_ns},
			{"gpu_layers", e.key.gpu_layers}}},
		{"measured_at", e.measured_at}, {"load_ms", e.load_ms},
		{"prompt_tok_per_s", e.prompt_tok_per_s},
		{"decode_tok_per_s", e.decode_tok_per_s},
		{"model_host_bytes", e.model_host_bytes},
		{"model_theoretical_bytes", e.model_theoretical_bytes},
		{"context_points", pts},
		{"fit", {{"base_bytes", e.base_bytes},
			{"per_token_bytes", e.per_token_bytes}, {"margin", e.margin}}},
		{"evaluation", e.evaluation}});
}

bool	membrane_calib_entry_from_json(const json &j, s_membrane_calib_entry *o,
			std::string *err)
{
	try
	{
		const json	&k = j.at("key");

		o->key.cpu = k.at("cpu").get<std::string>();
		o->key.gpus = k.at("gpus").get<std::string>();
		o->key.ram_gib = k.at("ram_gib").get<uint64_t>();
		o->key.backend = k.at("backend").get<std::string>();
		o->key.membrane_version = k.at("membrane_version").get<std::string>();
		o->key.model_path = k.at("model_path").get<std::string>();
		o->key.model_bytes = k.at("model_bytes").get<uint64_t>();
		o->key.model_mtime_ns = k.at("model_mtime_ns").get<int64_t>();
		o->key.gpu_layers = k.at("gpu_layers").get<int32_t>();
		o->measured_at = j.at("measured_at").get<std::string>();
		o->load_ms = j.at("load_ms").get<double>();
		o->prompt_tok_per_s = j.at("prompt_tok_per_s").get<double>();
		o->decode_tok_per_s = j.at("decode_tok_per_s").get<double>();
		o->model_host_bytes = j.at("model_host_bytes").get<uint64_t>();
		o->model_theoretical_bytes
			= j.at("model_theoretical_bytes").get<uint64_t>();
		o->points.clear();
		for (const auto &p : j.at("context_points"))
		{
			s_membrane_calib_point	pt;

			pt.ctx = p.at("ctx").get<uint32_t>();
			pt.observed_bytes = p.at("observed_bytes").get<uint64_t>();
			pt.theoretical_bytes = p.at("theoretical_bytes").get<uint64_t>();
			o->points.push_back(pt);
		}
		o->base_bytes = j.at("fit").at("base_bytes").get<double>();
		o->per_token_bytes = j.at("fit").at("per_token_bytes").get<double>();
		o->margin = j.at("fit").at("margin").get<double>();
		o->evaluation = j.value("evaluation", json());
	}
	catch (const std::exception &)
	{
		return (*err = "calibration entry is missing a field or has the "
			"wrong type", false);
	}
	if (!(o->margin >= 1.0 && o->margin <= 4.0) || o->base_bytes < 0
		|| o->per_token_bytes < 0 || !std::isfinite(o->base_bytes)
		|| !std::isfinite(o->per_token_bytes))
		return (*err = "calibration fit values are out of range", false);
	return (true);
}

std::string	membrane_calibration_path(void)
{
	const char	*env = getenv("MEMBRANE_CALIBRATION_PATH");

	if (env != NULL && env[0] != '\0')
		return (env);
	std::string	dir = membrane_config_dir();

	return (dir.empty() ? std::string() : dir + "/calibration.json");
}

bool	membrane_calibration_load(const std::string &path,
			std::vector<s_membrane_calib_entry> *out, bool *present,
			std::string *err)
{
	out->clear();
	*present = false;
	if (path.empty())
		return (*err = "no config directory", false);
	std::ifstream	f(path, std::ios::binary);

	if (!f)
		return (true);
	*present = true;
	std::stringstream	ss;

	ss << f.rdbuf();
	if (ss.str().size() > 1024 * 1024)
		return (*err = path + ": file is larger than 1 MiB", false);
	json	j = json::parse(ss.str(), nullptr, false);

	if (j.is_discarded() || !j.is_object() || !j.contains("entries")
		|| !j["entries"].is_array() || j.value("schema_version", 0) != 1)
		return (*err = path + ": not a calibration file (schema_version 1)",
			false);
	for (const auto &e : j["entries"])
	{
		s_membrane_calib_entry	ce;

		if (!membrane_calib_entry_from_json(e, &ce, err))
			return (*err = path + ": " + *err, false);
		out->push_back(ce);
	}
	return (true);
}

bool	membrane_calibration_save(const std::string &path,
			const std::vector<s_membrane_calib_entry> &entries,
			std::string *err)
{
	json				arr = json::array();
	membrane_fs_error_t	e;

	for (const auto &ce : entries)
		arr.push_back(membrane_calib_entry_to_json(ce));
	if (!membrane_atomic_write_file(path, json{{"schema_version", 1},
			{"entries", arr}}.dump(2) + "\n", &e))
		return (*err = e.message, false);
	return (true);
}

std::string	membrane_calib_cpu_identity(void)
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
	unsigned int	r[4] = {0, 0, 0, 0};
	char			brand[49];

	memset(brand, 0, sizeof(brand));
# if defined(_MSC_VER) && !defined(__clang__)
	int				v[4];

	__cpuid(v, (int)0x80000000);
	if ((unsigned int)v[0] < 0x80000004u)
		return ("");
	for (int i = 0; i < 3; i++)
	{
		__cpuid(v, (int)(0x80000002 + i));
		memcpy(brand + i * 16, v, 16);
	}
# else
	__cpuid(0x80000000, r[0], r[1], r[2], r[3]);
	if (r[0] < 0x80000004u)
		return ("");
	for (unsigned int i = 0; i < 3; i++)
	{
		__cpuid(0x80000002 + i, r[0], r[1], r[2], r[3]);
		memcpy(brand + i * 16, r, 16);
	}
# endif
	std::string	s(brand);

	s.erase(0, s.find_first_not_of(' '));
	while (!s.empty() && (s.back() == ' ' || s.back() == '\0'))
		s.pop_back();
	return (s);
#elif defined(__APPLE__)
	char	buf[256];
	size_t	len = sizeof(buf);

	if (sysctlbyname("machdep.cpu.brand_string", buf, &len, NULL, 0) == 0
		&& len > 0)
		return (std::string(buf, strnlen(buf, len)));
	return ("");
#else
	return ("");
#endif
}
