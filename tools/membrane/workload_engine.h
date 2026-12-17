#ifndef MEMBRANE_WORKLOAD_ENGINE_H
# define MEMBRANE_WORKLOAD_ENGINE_H

# include <condition_variable>
# include <cstdint>
# include <functional>
# include <map>
# include <mutex>
# include <string>
# include <vector>

# include <nlohmann/json.hpp>

/*
 * v1.3 (Milestones O and P): resource budgets, a reservation ledger,
 * workload profiles with authenticated identity, and a bounded priority
 * scheduler. Design and semantics: docs/design/workload-engine.md.
 *
 * Everything here is pure policy plus synchronisation -- no HTTP, no
 * llama.cpp -- so it is testable with a fake clock. The server owns one
 * instance of each and feeds it estimates.
 */

/* ---------------- sizes and budgets (O1) ---------------- */

/* "4GB" (10^9), "4GiB" (2^30), "512MiB", "1.5GB", "1048576" (bytes).
 * Case-insensitive units: B, KB, MB, GB, TB, KiB, MiB, GiB, TiB.
 * Rejects negatives, empty, unknown units and values that overflow
 * 64 bits. */
bool	membrane_parse_size(const std::string &text, uint64_t *out,
			std::string *err);
std::string	membrane_format_size(uint64_t bytes);

struct	s_membrane_budget
{
	/* 0 means "no limit" for every max_* field. */
	uint64_t	max_host_ram_bytes = 0;
	uint64_t	max_device_memory_bytes = 0;
	uint64_t	reserved_host_ram_bytes = 0;	/* headroom kept free */
	uint64_t	reserved_device_memory_bytes = 0;
	int			max_concurrent_requests = 0;
	int			context_limit = 0;
	/* v1.3 (Milestone R4): while the GPU's measured free memory (NVIDIA,
	 * NVML, system-wide) is below this, requests of profiles with a
	 * priority below 50 wait. 0 = off. Not a VRAM limit. */
	uint64_t	defer_background_below_free_vram_bytes = 0;

	bool	any_memory_limit(void) const
	{
		return (max_host_ram_bytes > 0 || max_device_memory_bytes > 0);
	}
};

/* Parses {"max_host_ram": "6GB", "max_device_memory": "3GiB",
 * "reserved_host_ram": "1GB", "max_concurrent_requests": 2,
 * "context_limit": 8192}.
 * Sizes may be strings with units or integers (bytes). Unknown keys
 * are rejected, as are reservations not smaller than their max. */
bool	membrane_budget_from_json(const nlohmann::json &j,
			s_membrane_budget *out, std::string *err);
nlohmann::json	membrane_budget_to_json(const s_membrane_budget &b);

/* ---------------- reservation ledger (O3/O4) ---------------- */

enum class membrane_admission_t
{
	ADMITTED,
	QUEUED,
	REJECTED_BUDGET,
	REJECTED_CAPABILITY,
	REJECTED_DEADLINE,
	REJECTED_UNAVAILABLE,
};
const char	*membrane_admission_name(membrane_admission_t a);

/* An estimate is either known (with its provenance) or unknown. */
struct	s_membrane_estimate
{
	bool		known = false;
	uint64_t	host_bytes = 0;
	uint64_t	device_bytes = 0;
	std::string	provenance;		/* "estimated", "calibrated", "measured" */
};

struct	s_membrane_reservation_view
{
	std::string	id;
	std::string	kind;			/* "model" (shared weights) or "request" */
	std::string	owner;			/* model name, or profile name */
	uint64_t	host_bytes;
	uint64_t	device_bytes;
	std::string	provenance;
	int			refcount;		/* always 1; kept for the JSON shape */
};

struct	s_membrane_budget_decision
{
	membrane_admission_t	outcome = membrane_admission_t::ADMITTED;
	std::string				reason;
	uint64_t				host_requested = 0;
	uint64_t				device_requested = 0;
	uint64_t				host_reserved_before = 0;
	uint64_t				device_reserved_before = 0;
	uint64_t				host_limit = 0;		/* 0 = none */
	uint64_t				device_limit = 0;

	nlohmann::json	to_json(void) const;
};

/*
 * Thread-safe ledger of MEMBRANE-managed allocations. Model weights are
 * one shared, ref-counted entry per resident model; each active request
 * adds its own context entry. A budget check and the matching insert
 * happen under one lock, so concurrent requests cannot both pass a
 * check that only one of them fits.
 */
class	membrane_resource_ledger_t
{
	public:
		void	set_budget(const s_membrane_budget &b);
		s_membrane_budget	budget(void) const;

		/* Model weights: one shared entry per resident model, however many
		 * requests use it (idempotent; checked against the budget only
		 * when first added). release_model() on unload/eviction. */
		s_membrane_budget_decision	reserve_model(const std::string &model,
				const s_membrane_estimate &weights);
		void	release_model(const std::string &model);

		/* Per-request context. On ADMITTED, *id_out names the entry to
		 * release. A request whose estimate is unknown is rejected when
		 * a memory limit is set (conservative), admitted otherwise. If
		 * it does not fit NOW but would fit within the budget once other
		 * requests finish, the outcome is QUEUED (nothing reserved). */
		s_membrane_budget_decision	try_reserve_request(
				const std::string &profile, const s_membrane_estimate &ctx,
				std::string *id_out);
		void	release(const std::string &id);

		void	totals(uint64_t *host, uint64_t *device) const;
		std::vector<s_membrane_reservation_view>	snapshot(void) const;

	private:
		s_membrane_budget_decision	check_locked(uint64_t host,
				uint64_t device) const;

		mutable std::mutex	mtx_;
		s_membrane_budget	budget_;
		std::map<std::string, s_membrane_reservation_view>	entries_;
		uint64_t			next_id_ = 1;
};

/* ---------------- profiles and identity (P1/P2/P6) ---------------- */

struct	s_membrane_profile
{
	std::string	name;
	std::string	description;
	int			priority = 50;			/* higher runs first */
	int			max_concurrency = 0;	/* 0 = only the global cap */
	int			queue_limit = 16;		/* waiting requests of this profile */
	int			max_tokens_cap = 0;		/* 0 = no cap */
	int			default_deadline_ms = 0;	/* 0 = none */
	bool		builtin = false;
	/* v1.3 (Milestone R): routing for requests with "model": "auto". */
	std::vector<std::string>	models;		/* ordered candidates */
	int			max_fallbacks = 0;		/* 0 = no fallback (default) */
	bool		require_structured_output = false;	/* R3 */
};

/* ---------------- routing (R1/R2) ---------------- */

/* What the server knows about one candidate when routing. Estimates are
 * the same ones admission uses; nothing is downloaded or loaded here. */
struct	s_membrane_route_candidate
{
	std::string	name;
	bool		installed = false;
	bool		loaded = false;			/* resident right now */
	uint64_t	max_context = 0;		/* 0 = unknown */
	bool		size_known = false;
	uint64_t	host_bytes = 0;			/* estimate if it had to be loaded */
	uint64_t	device_bytes = 0;
	bool		excluded = false;		/* already failed in this request */
	std::string	excluded_reason;
};

struct	s_membrane_route_choice
{
	int				index = -1;			/* -1 = none eligible */
	nlohmann::json	candidates;			/* [{model, eligible, reason}] */
};

/* Deterministic: the FIRST candidate, in the profile's order, that is
 * installed, not excluded, has enough context for `need_ctx` tokens (when
 * both are known), and -- when it is not already loaded and a memory
 * budget is set -- fits the given headroom. Order is the user's
 * preference; nothing is ranked by guessed quality. */
s_membrane_route_choice	membrane_route_select(
		const std::vector<s_membrane_route_candidate> &cands,
		uint64_t need_ctx, const s_membrane_budget &budget,
		uint64_t host_headroom, uint64_t device_headroom);

std::vector<s_membrane_profile>	membrane_builtin_profiles(void);

struct	s_membrane_client
{
	std::string	name;
	std::string	key_sha256;		/* lower-case hex; the key is never stored */
	std::string	profile;
};

struct	s_membrane_workload_config
{
	std::vector<s_membrane_profile>	profiles;	/* builtins + configured */
	std::vector<s_membrane_client>	clients;
	std::string						default_profile = "default";
};

/* {"profiles": [{name, priority, ...}], "clients": [{name, key_sha256,
 * profile}], "default_profile": "default"}. Configured profiles may not
 * reuse a builtin name. Strict: unknown keys are errors. */
bool	membrane_workload_config_from_json(const nlohmann::json &j,
			s_membrane_workload_config *out, std::string *err);
const s_membrane_profile	*membrane_find_profile(
			const s_membrane_workload_config &cfg, const std::string &name);

struct	s_membrane_identity
{
	std::string	client;		/* "" = anonymous */
	std::string	profile;
	std::string	reason;		/* why this profile, for explanations */
};

/*
 * Resolves who is calling and which profile applies.
 *   bearer_key: raw key from "Authorization: Bearer ..." ("" if absent)
 *   requested:  profile asked for via X-Membrane-Profile ("" if absent)
 *   sha256_hex: hashing function (injected; the server passes the
 *               project's own SHA-256)
 * Anonymous callers (no key, or a key no client matches) get the
 * default profile and may only switch to a profile whose priority is
 * not higher. A matched client gets its configured profile and may
 * likewise only lower it. Returns false (escalation refused / unknown
 * profile) with *err set.
 */
bool	membrane_resolve_identity(const s_membrane_workload_config &cfg,
			const std::string &bearer_key, const std::string &requested,
			const std::function<std::string(const std::string &)> &sha256_hex,
			s_membrane_identity *out, std::string *err);

/* ---------------- files ---------------- */

/* <config dir>/budget.json and <config dir>/workloads.json, overridable
 * with MEMBRANE_BUDGET_PATH / MEMBRANE_WORKLOADS_PATH (tests). */
std::string	membrane_budget_path(void);
std::string	membrane_workloads_path(void);

/* A missing file is not an error (*present = false, defaults). A file
 * that exists but does not parse or validate IS an error: the caller
 * must not silently run with a partly applied policy. */
bool	membrane_budget_load(const std::string &path, s_membrane_budget *out,
			bool *present, std::string *err);
bool	membrane_workload_config_load(const std::string &path,
			s_membrane_workload_config *out, bool *present, std::string *err);
/* Serialises only the configured (non-builtin) profiles and clients. */
nlohmann::json	membrane_workload_config_to_json(
			const s_membrane_workload_config &cfg);

/* ---------------- scheduler (P3/P4) ---------------- */

struct	s_membrane_sched_waiter
{
	uint64_t	seq;			/* arrival order, unique */
	std::string	profile;
	int			priority;
	int64_t		enqueued_ms;
	int64_t		deadline_ms;	/* absolute; 0 = none */
};

/* Pure selection rule, exposed for tests: among waiters whose profile
 * has a free slot (running[profile] < limit, limit 0 = unlimited),
 * pick the highest priority + waited_ms / aging_ms; ties go to the
 * earliest arrival. Returns the index or -1. */
int	membrane_sched_pick(const std::vector<s_membrane_sched_waiter> &waiters,
		const std::map<std::string, int> &running,
		const std::map<std::string, int> &profile_limits, int64_t now_ms,
		int64_t aging_ms);

enum class membrane_sched_result_t
{
	GRANTED,
	QUEUE_FULL,
	DEADLINE,
	CANCELLED,
	SHUTDOWN,
};

/*
 * Global decode-slot scheduler: at most `capacity` requests generate at
 * once (the old FIFO gate's capacity, default 2), each profile also at
 * most its max_concurrency. Waiters are bounded per profile. Never
 * preempts a running request.
 */
class	membrane_scheduler_t
{
	public:
		typedef std::function<int64_t(void)>	clock_fn;

		membrane_scheduler_t(int capacity, int64_t aging_ms,
			clock_fn now_ms);

		void	set_profiles(const std::vector<s_membrane_profile> &p);
		/* Lowers/raises the global cap (budget max_concurrent_requests);
		 * running requests are never interrupted. */
		void	set_capacity(int capacity);

		/* Blocks until granted, the deadline passes, cancelled() turns
		 * true (polled), or shutdown. On GRANTED the caller must call
		 * release(profile) exactly once. */
		membrane_sched_result_t	acquire(const std::string &profile,
				int64_t deadline_ms, const std::function<bool(void)> &cancelled);
		void	release(const std::string &profile);
		void	shutdown(void);

		nlohmann::json	snapshot(void) const;
		int		capacity(void) const { return (capacity_); }

	private:
		bool	grant_locked(uint64_t seq);

		mutable std::mutex					mtx_;
		std::condition_variable				cv_;
		int									capacity_;
		int64_t								aging_ms_;
		clock_fn							now_;
		std::vector<s_membrane_sched_waiter>	waiters_;
		std::map<std::string, int>			running_;
		std::map<std::string, int>			limits_;
		std::map<std::string, int>			queue_limits_;
		std::map<std::string, int>			priorities_;
		int									running_total_ = 0;
		uint64_t							next_seq_ = 1;
		bool								shutdown_ = false;
};

/* RAII slot: releases on destruction iff granted. */
class	membrane_sched_ticket_t
{
	public:
		membrane_sched_ticket_t(void) {}
		membrane_sched_ticket_t(membrane_scheduler_t *s, std::string profile)
			: s_(s), profile_(std::move(profile)) {}
		membrane_sched_ticket_t(const membrane_sched_ticket_t &) = delete;
		membrane_sched_ticket_t	&operator=(const membrane_sched_ticket_t &)
			= delete;
		membrane_sched_ticket_t(membrane_sched_ticket_t &&o) noexcept
			: s_(o.s_), profile_(std::move(o.profile_)) { o.s_ = nullptr; }
		~membrane_sched_ticket_t(void) { reset(); }
		void	reset(void)
		{
			if (s_ != nullptr)
				s_->release(profile_);
			s_ = nullptr;
		}
		bool	held(void) const { return (s_ != nullptr); }
		/* Takes ownership of an already-GRANTED slot. */
		void	bind(membrane_scheduler_t *s, const std::string &profile)
		{
			reset();
			s_ = s;
			profile_ = profile;
		}

	private:
		membrane_scheduler_t	*s_ = nullptr;
		std::string				profile_;
};

/* RAII request reservation in a ledger. */
class	membrane_reservation_ticket_t
{
	public:
		membrane_reservation_ticket_t(void) {}
		membrane_reservation_ticket_t(membrane_resource_ledger_t *l,
			std::string id) : l_(l), id_(std::move(id)) {}
		membrane_reservation_ticket_t(const membrane_reservation_ticket_t &)
			= delete;
		membrane_reservation_ticket_t	&operator=(
			const membrane_reservation_ticket_t &) = delete;
		membrane_reservation_ticket_t(membrane_reservation_ticket_t &&o)
			noexcept : l_(o.l_), id_(std::move(o.id_)) { o.l_ = nullptr; }
		~membrane_reservation_ticket_t(void) { reset(); }
		void	reset(void)
		{
			if (l_ != nullptr && !id_.empty())
				l_->release(id_);
			l_ = nullptr;
			id_.clear();
		}
		void	bind(membrane_resource_ledger_t *l, const std::string &id)
		{
			reset();
			l_ = l;
			id_ = id;
		}

	private:
		membrane_resource_ledger_t	*l_ = nullptr;
		std::string					id_;
};

#endif
