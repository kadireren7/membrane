#ifndef MEMBRANE_WORKLOAD_CMD_H
# define MEMBRANE_WORKLOAD_CMD_H

# include <string>
# include <vector>

/* v1.3: `membrane budget ...`, `membrane profile ...`, `membrane
 * workloads` (command is "budget", "profile" or "workloads"). */
int	membrane_workload_cmd_dispatch(const std::string &command,
		const std::vector<std::string> &args, bool want_json);

#endif
