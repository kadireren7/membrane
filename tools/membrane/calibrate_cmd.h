#ifndef MEMBRANE_CALIBRATE_CMD_H
# define MEMBRANE_CALIBRATE_CMD_H

# include <string>
# include <vector>

/* `membrane calibrate MODEL [--yes]`, `membrane calibrate status`,
 * `membrane calibrate clear [MODEL]` (v1.3, Milestone Q). */
int	membrane_calibrate_cmd_dispatch(const std::vector<std::string> &args,
		bool want_json);

#endif
