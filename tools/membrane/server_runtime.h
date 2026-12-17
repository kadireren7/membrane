#ifndef MEMBRANE_SERVER_RUNTIME_H
# define MEMBRANE_SERVER_RUNTIME_H

# include <string>

# include "calibration.h"
# include "product_cli.h"
# include "runtime_session.h"

/* The exact options `membrane serve` loads a model with (automatic plan,
 * overrides from server.json, device budget applied) -- shared so that
 * `membrane calibrate` measures what the server actually runs. */
void	membrane_server_auto_opts(membrane_run_opts_t *o, const char *model_path,
			int gen_tokens);

/* The calibration key of a loaded model, as the server computes it. */
s_membrane_calib_key	membrane_server_calib_key(
							const membrane_model_session_t &s,
							const std::string &path);

#endif
