#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "server.h"
#include "sha256.h"
#include "registry_core.h"
#include "test_helpers.h"

using json = nlohmann::json;

/*
 * Mega Phase A, PR A3: black-box HTTP tests against a REAL
 * membrane_server_run() instance (run in a background thread, stopped via
 * membrane_server_request_stop() -- the same control surface a real
 * SIGTERM handler uses). CI-safe by construction: an EMPTY, isolated
 * temp-directory registry (no real GGUF model anywhere in this file), so
 * every test here covers request validation, routing, and error mapping
 * -- never real generation (that needs a real model; covered by the
 * separate, non-ctest-registered dev-local end-to-end smoke, same
 * precedent as runtime-session-smoke/context-recommender-dryrun).
 *
 * A fixed test port is used rather than engineering port-0 (OS-assigned)
 * discovery back out of membrane_server_run() -- simpler, and CI runners
 * are isolated enough that a collision is not a realistic risk (same
 * judgment call other test suites in this project already make for
 * fixed resource names).
 */

# define TEST_PORT	18942

static std::thread	*g_server_thread = NULL;

static std::string	make_temp_registry_dir(void)
{
	char	tmpl[] = "/tmp/membrane-server-test-XXXXXX";
	char	*dir = mkdtemp(tmpl);

	TEST_ASSERT(dir != NULL, "mkdtemp succeeded");
	return (std::string(dir));
}

static void	start_test_server(const std::string &registry_dir)
{
	membrane_server_options_t	opts;

	opts.bind_address = "127.0.0.1";
	opts.port = TEST_PORT;
	opts.allow_non_loopback = false;
	opts.registry_path = registry_dir + "/models.json";
	g_server_thread = new std::thread([opts]()
		{ membrane_server_run(opts); });
	/* No race-free "ready" signal is exposed across the process boundary
	 * this test uses (httplib::Client, real sockets) -- poll /health
	 * with a bounded retry budget instead of a fixed sleep guess. */
	httplib::Client	probe("127.0.0.1", TEST_PORT);
	int				attempts = 0;

	probe.set_connection_timeout(0, 50000);
	while (attempts < 100)
	{
		auto	res = probe.Get("/health");

		if (res && res->status == 200)
			return ;
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		attempts++;
	}
	TEST_ASSERT(false, "server did not become ready within 5s");
}

static void	stop_test_server(void)
{
	membrane_server_request_stop();
	if (g_server_thread != NULL)
	{
		g_server_thread->join();
		delete g_server_thread;
		g_server_thread = NULL;
	}
}

static void	test_health(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Get("/health");

	TEST_ASSERT(res != nullptr, "got an HTTP response");
	TEST_ASSERT(res->status == 200, "GET /health returns 200");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["status"] == "ok", "health status is \"ok\"");
	TEST_ASSERT(body.contains("version"), "health reports a version");
}

/* Mega Phase E, PR E3, Section 20 of the task: GET /membrane/v1/
 * capabilities -- CI-safe (no real GGUF needed; every field is either
 * a compile-time/host fact or a real, live device-enumeration call,
 * none of which depend on any model being registered/loaded). */
static void	test_capabilities(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Get("/membrane/v1/capabilities");

	TEST_ASSERT(res != nullptr && res->status == 200,
		"GET /membrane/v1/capabilities returns 200");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["streaming"] == true, "streaming capability is true");
	TEST_ASSERT(body["stop"] == true, "stop capability is true");
	TEST_ASSERT(body["tool_calling"] == false,
		"tool_calling capability is honestly false");
	TEST_ASSERT(body["embeddings"] == false,
		"embeddings capability is honestly false");
	TEST_ASSERT(body.contains("backends") && body["backends"].is_array()
		&& !body["backends"].empty(),
		"backends is a real, non-empty array (CPU always present)");
	TEST_ASSERT(body.contains("resident_model_limit")
		&& body["resident_model_limit"].is_number_integer()
		&& body["resident_model_limit"] >= 1,
		"resident_model_limit is a real, positive integer");
	TEST_ASSERT(body.contains("platform") && body["platform"].is_string(),
		"platform is reported");
}

static void	test_models_empty_registry(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Get("/v1/models");

	TEST_ASSERT(res != nullptr && res->status == 200,
		"GET /v1/models returns 200 even for an empty registry");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["object"] == "list", "response object is \"list\"");
	TEST_ASSERT(body["data"].is_array() && body["data"].empty(),
		"data is an empty array for an empty registry");
}

static void	test_status_no_model_loaded(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Get("/v1/status");

	TEST_ASSERT(res != nullptr && res->status == 200,
		"GET /v1/status returns 200");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["running"] == true, "running is true");
	/* Mega Phase E, PR E2: `loaded_model` (singular) was replaced by
	 * `resident_models` (an array) -- see server.cpp's own handle_
	 * status() comment. Before any generation/activation request, every
	 * slot is empty, so the array is present but empty (never a null
	 * placeholder, and never omitted). */
	TEST_ASSERT(body.contains("resident_models")
		&& body["resident_models"].is_array()
		&& body["resident_models"].empty(),
		"resident_models is an empty array before any generation "
		"request");
	TEST_ASSERT(body.contains("resident_model_limit")
		&& body["resident_model_limit"].is_number_integer()
		&& body["resident_model_limit"] >= 1,
		"resident_model_limit is a real, positive integer");
	TEST_ASSERT(body.contains("endpoint"), "endpoint field is present");
	TEST_ASSERT(body["context_policy"] == "automatic",
		"context_policy is \"automatic\"");
}

static void	test_chat_unknown_model(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "nonexistent"},
			{"messages", json::array({{{"role", "user"},
				{"content", "hi"}}})}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr, "got an HTTP response");
	TEST_ASSERT(res->status == 404, "an unknown model returns 404");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "MODEL_NOT_FOUND",
		"error code is MODEL_NOT_FOUND");
	/* Section 27: no local filesystem leak -- the registry is empty, so
	 * there is no real path to leak here, but the error message itself
	 * must never contain an absolute path shape. */
	TEST_ASSERT(body["error"]["message"].get<std::string>().find("/tmp/")
		== std::string::npos, "error message contains no filesystem path");
}

/* Mega Phase E, PR E2, Section 13 of the task: pin/unpin only ever
 * applies to a model that is ALREADY resident -- CI-safe (no real GGUF
 * needed), since this only needs to prove the "not resident" rejection,
 * never a real load. */
static void	test_pin_unpin_not_resident_returns_409(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json				req = {{"model", "nonexistent-model"}};

	auto	pin_res = cli.Post("/membrane/v1/models/pin", req.dump(),
			"application/json");

	TEST_ASSERT(pin_res != nullptr && pin_res->status == 409,
		"pinning a non-resident model returns 409");
	json	pin_body = json::parse(pin_res->body);

	TEST_ASSERT(pin_body["error"]["code"] == "MODEL_NOT_RESIDENT",
		"error code is MODEL_NOT_RESIDENT for pin");

	auto	unpin_res = cli.Post("/membrane/v1/models/unpin", req.dump(),
			"application/json");

	TEST_ASSERT(unpin_res != nullptr && unpin_res->status == 409,
		"unpinning a non-resident model also returns 409");
	json	unpin_body = json::parse(unpin_res->body);

	TEST_ASSERT(unpin_body["error"]["code"] == "MODEL_NOT_RESIDENT",
		"error code is MODEL_NOT_RESIDENT for unpin");
}

/* Milestone J: the new unload route obeys the same loopback-only admin
 * contract -- not resident => 409, bad shape => 400. (The pinned / busy
 * refusals need a loaded model and are exercised by the mock-based
 * test_apply_cmd and the lightweight real smoke in docs/active-control.md.) */
static void	test_unload_not_resident_and_bad_shape(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json				req = {{"model", "nonexistent-model"}};
	auto				res = cli.Post("/membrane/v1/models/unload", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 409,
		"unloading a non-resident model returns 409");
	TEST_ASSERT(json::parse(res->body)["error"]["code"]
		== "MODEL_NOT_RESIDENT", "error code is MODEL_NOT_RESIDENT");
	res = cli.Post("/membrane/v1/models/unload", "not json",
			"application/json");
	TEST_ASSERT(res != nullptr && res->status == 400, "bad JSON => 400");
	res = cli.Post("/membrane/v1/models/unload", "{\"model\":\"\"}",
			"application/json");
	TEST_ASSERT(res != nullptr && res->status == 400, "empty model => 400");
	res = cli.Get("/membrane/v1/models/unload");
	TEST_ASSERT(res != nullptr && res->status == 404,
		"unload is POST-only (no GET route)");
}

static void	test_pin_invalid_request_shape(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Post("/membrane/v1/models/pin",
			"not json at all", "application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"invalid JSON to the pin endpoint returns 400");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "INVALID_REQUEST",
		"error code is INVALID_REQUEST");

	json	missing_model = json::object();
	auto	res2 = cli.Post("/membrane/v1/models/pin", missing_model.dump(),
			"application/json");

	TEST_ASSERT(res2 != nullptr && res2->status == 400,
		"a pin request with no \"model\" field returns 400");
}


/* Stability audit (2026-12): browser-facing guard (DNS rebinding and
 * blind cross-site POSTs) -- pure function first, then over real HTTP. */
static void	test_browser_guard_pure(void)
{
	std::string	c;
	std::string	w;

	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:8642", "", "POST",
		"application/json", true, &c, &w) == 0, "loopback IPv4 host accepted");
	TEST_ASSERT(membrane_server_browser_guard("LOCALHOST:8642", "", "GET", "",
		true, &c, &w) == 0, "localhost accepted case-insensitively");
	TEST_ASSERT(membrane_server_browser_guard("[::1]:8642", "", "GET", "",
		true, &c, &w) == 0, "IPv6 loopback accepted");
	TEST_ASSERT(membrane_server_browser_guard("", "", "GET", "", true, &c, &w)
		== 0, "missing Host (HTTP/1.0 client) accepted");
	TEST_ASSERT(membrane_server_browser_guard("evil.example:8642", "", "GET",
		"", true, &c, &w) == 421, "rebinding host refused while loopback-only");
	TEST_ASSERT(c == "MISDIRECTED_HOST", "421 carries MISDIRECTED_HOST");
	TEST_ASSERT(membrane_server_browser_guard("localhost.evil.example", "",
		"GET", "", true, &c, &w) == 421, "suffix trick refused");
	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:x", "", "GET", "",
		true, &c, &w) == 421, "non-numeric port refused");
	TEST_ASSERT(membrane_server_browser_guard("lan-box:8642", "", "GET", "",
		false, &c, &w) == 0, "any host accepted after explicit non-loopback opt-in");
	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:8642",
		"https://evil.example", "POST", "text/plain", true, &c, &w) == 403,
		"cross-site text/plain POST refused");
	TEST_ASSERT(c == "CROSS_ORIGIN_REFUSED", "403 carries CROSS_ORIGIN_REFUSED");
	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:8642", "null", "POST",
		"application/x-www-form-urlencoded", true, &c, &w) == 403,
		"opaque (null) origin form POST refused");
	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:8642",
		"chrome-extension://abc", "POST", "application/json; charset=utf-8",
		true, &c, &w) == 0, "JSON body with foreign origin accepted (needs preflight from pages)");
	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:8642",
		"http://localhost:3000", "POST", "text/plain", true, &c, &w) == 0,
		"loopback origin accepted");
	TEST_ASSERT(membrane_server_browser_guard("127.0.0.1:8642",
		"https://evil.example", "GET", "", true, &c, &w) == 0,
		"cross-site GET passes (reply unreadable without CORS)");
}

static void	test_browser_guard_http(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);

	{
		httplib::Headers	h = {{"Host", "attacker.example:8642"}};
		auto				res = cli.Get("/v1/models", h);

		TEST_ASSERT(res != nullptr, "got an HTTP response");
		TEST_ASSERT(res->status == 421, "rebinding Host gets 421 over HTTP");
		TEST_ASSERT(res->get_header_value("Access-Control-Allow-Origin").empty(),
			"no CORS header on refusal");
	}
	{
		httplib::Headers	h = {{"Origin", "https://evil.example"}};
		auto				res = cli.Post("/membrane/v1/models/unload", h,
				"{\"model\":\"x\"}", "text/plain");

		TEST_ASSERT(res != nullptr, "got an HTTP response");
		TEST_ASSERT(res->status == 403, "blind cross-site POST to a control "
			"endpoint gets 403 over HTTP");
	}
	{
		auto	res = cli.Get("/health");

		TEST_ASSERT(res != nullptr && res->status == 200,
			"ordinary loopback request still served");
	}
	{
		std::string	big(MEMBRANE_SERVER_MAX_BODY_BYTES + 1024, 'a');
		auto		res = cli.Post("/v1/chat/completions", big,
				"application/json");

		TEST_ASSERT(res != nullptr && res->status == 413,
			"body above MEMBRANE_SERVER_MAX_BODY_BYTES gets 413");
	}
}

static void	test_chat_invalid_json(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Post("/v1/chat/completions", "not json at all",
			"application/json");

	TEST_ASSERT(res != nullptr, "got an HTTP response");
	TEST_ASSERT(res->status == 400, "invalid JSON returns 400");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "INVALID_REQUEST",
		"error code is INVALID_REQUEST");
}

static void	test_chat_missing_required_fields(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"}};	/* no "messages" */
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"a request missing \"messages\" returns 400");
}

/* Mega Phase B, PR B2: `stream: true` is now supported (real SSE
 * streaming, docs/server.md) -- these tests cover exactly what this
 * EMPTY-registry, no-real-model harness CAN cover: every failure path
 * that happens BEFORE headers are ever committed to text/event-stream
 * (Section 18 of the task) behaves identically whether stream is true
 * or false, since none of them reach the streaming code at all. Real
 * SSE wire-format/token-content/UTF-8/cancellation coverage needs a
 * real model and is covered by the separate, non-ctest-registered
 * dev-local end-to-end smoke (same precedent as the rest of this
 * file's own top comment) -- see results/background-service/
 * validation.json's sibling streaming evidence file for that. */
static void	test_chat_stream_unknown_model_still_404(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "nonexistent"},
			{"messages", json::array({{{"role", "user"},
				{"content", "hi"}}})}, {"stream", true}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr, "got an HTTP response");
	TEST_ASSERT(res->status == 404, "stream=true against an unregistered "
		"model still returns a normal 404 JSON error -- the registry "
		"lookup happens before any streaming decision");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "MODEL_NOT_FOUND",
		"error code is MODEL_NOT_FOUND");
	TEST_ASSERT(res->get_header_value("Content-Type").find("application/json")
		!= std::string::npos, "the response is still plain JSON, not "
		"text/event-stream -- headers were never committed to streaming");
}

static void	test_chat_stream_missing_messages_still_400(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"}, {"stream", true}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"stream=true with no \"messages\" still returns a normal 400 "
		"JSON error");
}

static void	test_chat_stream_malformed_message_still_400(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}}})},
			{"stream", true}};	/* missing "content" */
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"stream=true with a malformed message still returns a normal "
		"400 JSON error");
}

static void	test_chat_malformed_message_shape(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}}})}};
			/* missing "content" */
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"a message missing \"content\" returns 400");
}

/*
 * Mega Phase D, PR D7: request-shape/field-compatibility tests -- every
 * one of these checks (tools/tool_choice/response_format/stop) happens
 * BEFORE model resolution in handle_chat_completions() (same "malformed/
 * unsupported request is rejected regardless of which model was named"
 * precedent test_chat_missing_required_fields() above already relies
 * on), so all of them are fully exercisable against this file's own
 * empty-registry harness -- no real model needed.
 */
static void	test_chat_tools_rejected(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"tools", json::array({{{"type", "function"},
				{"function", {{"name", "f"}}}}})}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"a request with \"tools\" is rejected with 400, never silently "
		"ignored (Section 15 of the task: MEMBRANE does not execute "
		"tools, and silently dropping the schema would mislead a client "
		"into expecting a tool call back)");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "UNSUPPORTED_TOOL_CALLING",
		"error code is UNSUPPORTED_TOOL_CALLING");
}

static void	test_chat_tool_choice_rejected(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"tool_choice", "auto"}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"\"tool_choice\" alone (no \"tools\") is also rejected -- either "
		"field implies the client expects tool-calling semantics");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "UNSUPPORTED_TOOL_CALLING",
		"error code is UNSUPPORTED_TOOL_CALLING");
}

/* v1.3: json_object/json_schema are now supported (grammar-enforced);
 * what is still rejected before any model work is an unknown type,
 * a schema outside the subset, and structured output while streaming. */
static json	chat_post(const json &req)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");
	json			out = {{"status", res ? res->status : -1}};

	if (res != nullptr && !res->body.empty())
		out["body"] = json::parse(res->body, nullptr, false);
	return (out);
}

static json	hi_request(void)
{
	return (json{{"model", "nonexistent"}, {"messages", json::array({
		{{"role", "user"}, {"content", "hi"}}})}});
}

static void	test_chat_response_format_json_rejected(void)
{
	json	req = hi_request();
	json	r;

	req["response_format"] = {{"type", "xml"}};
	r = chat_post(req);
	TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
		== "UNSUPPORTED_RESPONSE_FORMAT", "unknown response_format type");
	req["response_format"] = {{"type", "json_object"}};
	req["stream"] = true;
	r = chat_post(req);
	TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
		== "UNSUPPORTED_STREAMING_RESPONSE_FORMAT",
		"structured output while streaming is rejected, never unvalidated");
	req.erase("stream");
	req["stop"] = "}";
	r = chat_post(req);
	TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
		== "INVALID_REQUEST", "stop + json_object rejected");
	req.erase("stop");
	req["response_format"] = {{"type", "json_schema"}, {"json_schema",
		{{"name", "x"}, {"schema", {{"type", "object"}, {"properties",
			{{"a", {{"type", "string"}, {"pattern", "^a$"}}}}},
			{"required", {"a"}}}}}}};
	r = chat_post(req);
	TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
		== "UNSUPPORTED_SCHEMA", "schema keyword outside the subset");
}

static void	test_chat_structured_and_sampling_accepted_shape(void)
{
	json	req = hi_request();
	json	r;

	req["response_format"] = {{"type", "json_object"}};
	req["temperature"] = 0.7;
	req["top_p"] = 0.9;
	req["top_k"] = 40;
	req["seed"] = 42;
	r = chat_post(req);
	TEST_ASSERT(r["status"] == 404 && r["body"]["error"]["code"]
		== "MODEL_NOT_FOUND", "a valid json_object + sampling request "
		"passes validation and reaches model resolution");
}

static void	test_chat_sampling_ranges_rejected(void)
{
	const json	bad[] = {
		{{"temperature", 2.5}}, {{"temperature", -0.1}},
		{{"temperature", "hot"}}, {{"top_p", 0}}, {{"top_p", 1.5}},
		{{"top_k", -1}}, {{"top_k", 1.5}}, {{"seed", -1}},
		{{"seed", 4294967295LL}}, {{"n", 2}},
	};

	for (const auto &field : bad)
	{
		json	req = hi_request();

		req.update(field);
		json	r = chat_post(req);

		TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
			== "INVALID_REQUEST", "out-of-range sampling field rejected");
	}
}

static void	test_chat_response_format_text_not_rejected(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "nonexistent"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"response_format", {{"type", "text"}}}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 404,
		"response_format type \"text\" (the real default) is never "
		"rejected -- the request proceeds to the normal 404 MODEL_NOT_"
		"FOUND path, not UNSUPPORTED_RESPONSE_FORMAT");
}

static void	test_chat_stop_too_many_entries_rejected(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"stop", json::array({"a", "b", "c", "d", "e"})}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"\"stop\" with more than 4 strings is rejected (OpenAI's own "
		"real limit), never silently truncated to 4");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "INVALID_REQUEST",
		"error code is INVALID_REQUEST");
}

static void	test_chat_stop_non_string_entry_rejected(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"stop", json::array({"a", 5})}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"a non-string \"stop\" array entry is rejected with 400");
}

static void	test_chat_stop_wrong_type_rejected(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "smol"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"stop", 5}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 400,
		"a \"stop\" that is neither a string nor an array is rejected "
		"with 400");
}

static void	test_chat_stop_valid_shape_reaches_model_resolution(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	json			req = {{"model", "nonexistent"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
			{"stop", json::array({"a", "b", "c", "d"})}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 404,
		"a well-formed \"stop\" (a single string, or up to 4 strings) "
		"is accepted and the request proceeds to the normal 404 MODEL_"
		"NOT_FOUND path -- valid stop requests are never wrongly "
		"rejected");
}

/* Section 29 of the D7 task: a real Authorization header (the shape
 * every OpenAI-client library sends by default, "Bearer sk-...") must
 * never cause a normal request to be rejected -- this server has no
 * authentication of its own (loopback-only is its real security
 * boundary, docs/server.md), so the header is fully ignored, never
 * inspected at all. Proven here by an otherwise-normal request (an
 * unregistered model name) still failing with the SAME 404 MODEL_NOT_
 * FOUND it would without the header -- never a 401/403. */
static void	test_auth_header_is_tolerated(void)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);

	cli.set_bearer_token_auth("sk-local-dummy-not-checked");
	json	req = {{"model", "nonexistent"},
			{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
	auto	res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr && res->status == 404,
		"a request carrying a real \"Authorization: Bearer ...\" header "
		"is processed normally (404 MODEL_NOT_FOUND, not 401/403) -- "
		"the header is tolerated, never treated as authentication this "
		"server does not implement");
}

/* Mega Phase B, PR B3, Section 30 of the task: real concurrent HTTP
 * requests against the SAME running server instance -- proves the new
 * admission gate/model-state machine/registry snapshot machinery (all
 * touched by every request) is genuinely thread-safe under real
 * concurrency, not just single-threaded call sequences. Every request
 * here targets an unregistered model (empty registry), so each one
 * fails fast with 404 -- deliberately never a real generation (this
 * suite has no real model), but the admission gate, the mutex, and the
 * registry snapshot are all still genuinely exercised by every one of
 * these real, concurrent connections. */
static void	test_concurrent_requests_are_thread_safe(void)
{
	const int			n_threads = 16;
	std::atomic<int>	ok_count{0};
	std::vector<std::thread>	threads;

	for (int i = 0; i < n_threads; ++i)
	{
		threads.emplace_back([&]()
			{
				httplib::Client	cli("127.0.0.1", TEST_PORT);
				json			req = {{"model", "concurrent-nonexistent"},
						{"messages", json::array({{{"role", "user"},
							{"content", "hi"}}})}};
				auto			res = cli.Post("/v1/chat/completions",
						req.dump(), "application/json");

				if (res != nullptr && res->status == 404)
					ok_count.fetch_add(1);
			});
	}
	for (auto &t : threads)
		t.join();
	TEST_ASSERT(ok_count.load() == n_threads,
		"every one of 16 real, simultaneous concurrent requests received "
		"a correct 404 response -- no crash, no corrupted shared state, "
		"under real thread contention on the admission gate/mutex/"
		"registry snapshot");
}

/* Section 32: the registry is hot-reloaded (mtime-based) without a
 * server restart -- a model added to the registry file WHILE the
 * server is already running becomes visible to /v1/models on the very
 * next request. Writes the registry file directly via registry_core.h's
 * own real API (never a hand-crafted JSON string) with a fabricated
 * (non-GGUF) path -- registry_core.h itself never validates GGUF-ness
 * (that is model_cmd.cpp's job, Section 13 of registry_core.h's own
 * top comment), and this test only exercises /v1/models (never a real
 * chat completion, so no real model file is ever needed). */
static void	test_registry_hot_reload_without_restart(const std::string &dir)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			before = cli.Get("/v1/models");

	TEST_ASSERT(before != nullptr && before->status == 200, "got a "
		"response before the registry changed");
	json	before_body = json::parse(before->body);

	TEST_ASSERT(before_body["data"].empty(),
		"the registry is still empty before this test writes to it");

	std::string					registry_path = dir + "/models.json";
	membrane_registry_t			reg;
	membrane_registry_error_t	err;

	TEST_ASSERT(membrane_registry_load(registry_path, &reg, &err) == true,
		"loading the existing (empty) registry file succeeds");

	membrane_registry_entry_t	entry;

	entry.name = "hot-reloaded-model";
	entry.path = "/nonexistent/fake.gguf";
	entry.basename = "fake.gguf";
	entry.arch_name = "llama";
	entry.model_max_context = 2048;
	entry.file_size_bytes = 1000;
	entry.file_mtime_ns = 12345;
	entry.added_at_unix = 1700000000;
	TEST_ASSERT(membrane_registry_add(&reg, entry, &err) == true,
		"adding the new entry to the in-memory registry succeeds");
	TEST_ASSERT(membrane_registry_save(registry_path, reg, &err) == true,
		"saving the updated registry file succeeds");

	/* mtime resolution on some filesystems is coarser than this write-
	 * then-immediately-poll gap -- poll with a bounded retry budget
	 * rather than a single immediate check, same "no fixed sleep guess"
	 * discipline as start_test_server()'s own readiness poll above. */
	int	attempts = 0;
	bool	seen = false;

	while (attempts < 100 && !seen)
	{
		auto	after = cli.Get("/v1/models");

		if (after != nullptr && after->status == 200)
		{
			json	after_body = json::parse(after->body);

			for (const auto &m : after_body["data"])
				if (m["id"] == "hot-reloaded-model")
				{
					seen = true;
					/* Mega Phase D, PR D7, Section 17/18: the id is
					 * exactly the registry name (no filesystem path, no
					 * second alias) -- and "created" is present and
					 * matches the real added_at_unix this test itself
					 * set (openai-python's own Model type declares
					 * created:int REQUIRED -- a real, confirmed
					 * compatibility bug before this field existed at
					 * all). */
					TEST_ASSERT(m.contains("created")
						&& m["created"] == 1700000000,
						"the model entry carries a real \"created\" "
						"timestamp matching the registry's own "
						"added_at_unix");
					TEST_ASSERT(m["object"] == "model",
						"object is \"model\"");
					TEST_ASSERT(m["owned_by"] == "membrane",
						"owned_by is \"membrane\"");
				}
		}
		if (!seen)
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			attempts++;
		}
	}
	TEST_ASSERT(seen, "the server picked up the registry change without "
		"a restart within 5s (mtime-based hot reload, Section 32)");
}

/* Section 29: with the admission gate's own capacity forced to 0 via
 * its test-only environment override, the very FIRST chat completion
 * request against a SEPARATE server instance is guaranteed (never
 * timing-dependent) to be rejected -- a real, deterministic proof of
 * the 503 SERVICE_UNAVAILABLE + Retry-After wiring, not just the
 * underlying request_admission_gate_t primitive's own already-covered
 * unit tests (test_request_admission.cpp). A second server instance is
 * used (not the shared TEST_PORT one above) so this test's env-var
 * override never affects any other test in this file. */
# define ADMISSION_TEST_PORT	18943

static void	test_admission_gate_rejects_at_capacity_zero(void)
{
	setenv("MEMBRANE_MAX_PENDING_CHAT_REQUESTS", "0", 1);

	std::string					dir = make_temp_registry_dir();
	membrane_server_options_t	opts;

	opts.bind_address = "127.0.0.1";
	opts.port = ADMISSION_TEST_PORT;
	opts.allow_non_loopback = false;
	opts.registry_path = dir + "/models.json";

	std::thread	server_thread([opts]() { membrane_server_run(opts); });
	httplib::Client	probe("127.0.0.1", ADMISSION_TEST_PORT);
	int				attempts = 0;
	bool			ready = false;

	probe.set_connection_timeout(0, 50000);
	while (attempts < 100 && !ready)
	{
		auto	res = probe.Get("/health");

		if (res && res->status == 200)
			ready = true;
		else
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			attempts++;
		}
	}
	TEST_ASSERT(ready, "the second (capacity-0) server instance became "
		"ready within 5s");

	httplib::Client	cli("127.0.0.1", ADMISSION_TEST_PORT);
	json			req = {{"model", "irrelevant-never-reached"},
			{"messages", json::array({{{"role", "user"},
				{"content", "hi"}}})}};
	auto			res = cli.Post("/v1/chat/completions", req.dump(),
			"application/json");

	TEST_ASSERT(res != nullptr, "got an HTTP response");
	TEST_ASSERT(res->status == 503,
		"with capacity forced to 0, the very first request is "
		"deterministically rejected -- 503, never a timing-dependent "
		"maybe");
	TEST_ASSERT(res->get_header_value("Retry-After") != "",
		"a Retry-After header is present, Section 29 of the task");
	json	body = json::parse(res->body);

	TEST_ASSERT(body["error"]["code"] == "SERVER_BUSY",
		"error code is SERVER_BUSY");

	membrane_server_request_stop();
	server_thread.join();
	unsetenv("MEMBRANE_MAX_PENDING_CHAT_REQUESTS");
	{
		std::string	cmd = "rm -rf '" + dir + "'";
		int			rc = system(cmd.c_str());

		if (rc != 0)
			fprintf(stderr, "warning: cleanup of %s may have failed "
				"(rc=%d)\n", dir.c_str(), rc);
	}
}

/* Mega Phase B, PR B4, Section 47 of the task ("startup robustness: port
 * already in use"): a real bug found and fixed during this phase --
 * cpp-httplib's own default socket options set SO_REUSEPORT (Linux),
 * which let a second, independent membrane_server_run() call bind the
 * SAME port successfully while the first was still actively listening,
 * silently splitting traffic across two processes' own separate model
 * state. server.cpp now overrides this to SO_REUSEADDR only. Called
 * SYNCHRONOUSLY (not backgrounded) against the SAME TEST_PORT the
 * shared server above is already listening on -- membrane_server_run()
 * must return quickly with a real nonzero exit code, proving the bind
 * failure, without ever disturbing the already-running shared
 * instance (still answering requests immediately afterward). */
static void	test_second_instance_same_port_fails_to_bind(
				const std::string &dir)
{
	membrane_server_options_t	opts;

	opts.bind_address = "127.0.0.1";
	opts.port = TEST_PORT;
	opts.allow_non_loopback = false;
	opts.registry_path = dir + "/second-instance-models.json";

	int	rc = membrane_server_run(opts);

	TEST_ASSERT(rc != 0, "a second membrane_server_run() call against a "
		"port another instance is already listening on returns a "
		"nonzero exit code -- it must never silently succeed (Section "
		"47 of the task: fail clearly on 'port already in use')");

	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Get("/health");

	TEST_ASSERT(res != nullptr && res->status == 200,
		"the ORIGINAL, still-running server instance is completely "
		"unaffected -- still answers /health normally");
}

/* v1.3 (Milestones O/P): identity, profiles, deadlines and the workload
 * config files over real HTTP. Identity is resolved before the model is
 * looked up, so these run without a model. */
static json	chat_with_headers(const httplib::Headers &h)
{
	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Post("/v1/chat/completions", h,
			hi_request().dump(), "application/json");
	json			out = {{"status", res ? res->status : -1}};

	if (res != nullptr && !res->body.empty())
		out["body"] = json::parse(res->body, nullptr, false);
	if (res != nullptr)
		out["profile"] = res->get_header_value("X-Membrane-Profile");
	return (out);
}

static void	write_file(const std::string &path, const std::string &text)
{
	FILE	*f = fopen(path.c_str(), "w");

	TEST_ASSERT(f != NULL, "open for write");
	fputs(text.c_str(), f);
	fclose(f);
}

static void	test_workload_identity_and_headers(const std::string &dir)
{
	json	r;

	r = chat_with_headers({{"X-Membrane-Profile", "interactive"}});
	TEST_ASSERT(r["status"] == 403 && r["body"]["error"]["code"]
		== "PROFILE_NOT_ALLOWED", "anonymous caller cannot raise priority");
	r = chat_with_headers({{"X-Membrane-Profile", "no-such-profile"}});
	TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
		== "UNKNOWN_PROFILE", "unknown profile");
	r = chat_with_headers({{"X-Membrane-Profile", "background"}});
	TEST_ASSERT(r["status"] == 404 && r["profile"] == "background",
		"anonymous caller may lower priority; reaches model lookup");
	r = chat_with_headers({{"Authorization", "Bearer sk-not-configured"}});
	TEST_ASSERT(r["status"] == 404 && r["profile"] == "default",
		"an unknown key is anonymous, as in v1.2");
	r = chat_with_headers({{"X-Membrane-Deadline-Ms", "soon"}});
	TEST_ASSERT(r["status"] == 400 && r["body"]["error"]["code"]
		== "INVALID_REQUEST", "invalid deadline header");
	r = chat_with_headers({{"X-Membrane-Deadline-Ms", "0"}});
	TEST_ASSERT(r["status"] == 400, "deadline must be >= 1");

	/* A configured client key (its SHA-256 of "test-key-123") selects its
	 * profile and may then be raised to it; the raw key is never stored. */
	write_file(dir + "/workloads.json", "{\"clients\": [{\"name\": \"t\", "
		"\"key_sha256\": \"" + membrane_sha256_hex("test-key-123", 12)
		+ "\", \"profile\": \"interactive\"}]}");
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
	r = chat_with_headers({{"Authorization", "Bearer test-key-123"}});
	TEST_ASSERT(r["status"] == 404 && r["profile"] == "interactive",
		"configured key selects its profile");

	/* Milestone R: "model": "auto" without candidates, an output contract,
	 * and candidates that are not installed. Routing happens before any
	 * model load, so no model is needed. */
	{
		httplib::Client	cli("127.0.0.1", TEST_PORT);
		json			auto_req = hi_request();

		auto_req["model"] = "auto";
		auto	r1 = cli.Post("/v1/chat/completions", auto_req.dump(),
				"application/json");

		TEST_ASSERT(r1 && r1->status == 400 && json::parse(r1->body)["error"]
			["code"] == "NO_MODEL_CANDIDATES", "auto needs candidates");
		write_file(dir + "/workloads.json", "{\"profiles\": [{\"name\": "
			"\"routed\", \"priority\": 20, \"models\": [\"not-a-model\", "
			"\"also-missing\"], \"max_fallbacks\": 1, "
			"\"require_structured_output\": true}], \"clients\": [{\"name\": "
			"\"t\", \"key_sha256\": \"" + membrane_sha256_hex("test-key-123", 12)
			+ "\", \"profile\": \"interactive\"}]}");
		std::this_thread::sleep_for(std::chrono::milliseconds(1100));
		httplib::Headers	h = {{"X-Membrane-Profile", "routed"}};
		auto	r2 = cli.Post("/v1/chat/completions", h, auto_req.dump(),
				"application/json");

		TEST_ASSERT(r2 && r2->status == 400 && json::parse(r2->body)["error"]
			["code"] == "OUTPUT_CONTRACT_REQUIRED", "contract enforced");
		auto_req["response_format"] = {{"type", "json_object"}};
		auto	r3 = cli.Post("/v1/chat/completions", h, auto_req.dump(),
				"application/json");
		json	e3 = r3 ? json::parse(r3->body)["error"] : json();

		TEST_ASSERT(r3 && r3->status == 503 && e3["code"] == "NO_ELIGIBLE_MODEL"
			&& e3["routing"]["candidates"].size() == 2
			&& e3["routing"]["candidates"][0]["reason"] == "not installed",
			"no eligible candidate is explained, nothing is loaded");
	}

	/* An invalid budget file refuses requests rather than running without
	 * the intended limits. */
	write_file(dir + "/budget.json", "{ not json");
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
	r = chat_with_headers({});
	TEST_ASSERT(r["status"] == 503 && r["body"]["error"]["code"]
		== "WORKLOAD_CONFIG_INVALID", "invalid budget.json fails closed");
	write_file(dir + "/budget.json", "{\"max_host_ram\": \"8GB\"}");
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
	r = chat_with_headers({});
	TEST_ASSERT(r["status"] == 404, "valid budget: requests flow again");

	httplib::Client	cli("127.0.0.1", TEST_PORT);
	auto			res = cli.Get("/membrane/v1/workloads");

	TEST_ASSERT(res && res->status == 200, "GET /membrane/v1/workloads");
	json	w = json::parse(res->body);

	TEST_ASSERT(w["budget_configured"] == true
		&& w["budget"]["max_host_ram_bytes"] == 8000000000ULL,
		"workloads reports the budget");
	TEST_ASSERT(w["scheduler"]["capacity"].get<int>() >= 1
		&& w["scheduler"]["running"] == 0, "scheduler snapshot");
	TEST_ASSERT(w["clients"].size() == 1 && !w["clients"][0].contains(
		"key_sha256"), "client names only, never hashes");
	TEST_ASSERT(w["profiles"].size() >= 6, "built-in profiles listed");
	TEST_ASSERT(res->body.find("test-key-123") == std::string::npos,
		"the key never appears");
	remove((dir + "/budget.json").c_str());
	remove((dir + "/workloads.json").c_str());
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
}

int	main(void)
{
	std::string	dir = make_temp_registry_dir();

	setenv("MEMBRANE_BUDGET_PATH", (dir + "/budget.json").c_str(), 1);
	setenv("MEMBRANE_WORKLOADS_PATH", (dir + "/workloads.json").c_str(), 1);
	start_test_server(dir);
	test_health();
	test_capabilities();
	test_models_empty_registry();
	test_status_no_model_loaded();
	test_chat_unknown_model();
	test_chat_invalid_json();
	test_chat_missing_required_fields();
	test_chat_stream_unknown_model_still_404();
	test_chat_stream_missing_messages_still_400();
	test_chat_stream_malformed_message_still_400();
	test_chat_malformed_message_shape();
	test_browser_guard_pure();
	test_browser_guard_http();
	test_chat_tools_rejected();
	test_chat_tool_choice_rejected();
	test_chat_response_format_json_rejected();
	test_chat_structured_and_sampling_accepted_shape();
	test_chat_sampling_ranges_rejected();
	test_workload_identity_and_headers(dir);
	test_chat_response_format_text_not_rejected();
	test_chat_stop_too_many_entries_rejected();
	test_chat_stop_non_string_entry_rejected();
	test_chat_stop_wrong_type_rejected();
	test_chat_stop_valid_shape_reaches_model_resolution();
	test_auth_header_is_tolerated();
	test_concurrent_requests_are_thread_safe();
	test_pin_unpin_not_resident_returns_409();
	test_unload_not_resident_and_bad_shape();
	test_pin_invalid_request_shape();
	test_second_instance_same_port_fails_to_bind(dir);
	/* Mutates the shared registry permanently for the rest of this
	 * process's run -- kept LAST among the TEST_PORT-based tests so no
	 * earlier test's "empty registry" assumption breaks. */
	test_registry_hot_reload_without_restart(dir);
	stop_test_server();
	{
		std::string	cmd = "rm -rf '" + dir + "'";
		int			rc = system(cmd.c_str());

		if (rc != 0)
			fprintf(stderr, "warning: cleanup of %s may have failed "
				"(rc=%d)\n", dir.c_str(), rc);
	}
	/* A separate server instance (its own port, its own temp registry,
	 * its own env-var override) -- safe to run after the shared TEST_
	 * PORT server has already been stopped above. */
	test_admission_gate_rejects_at_capacity_zero();
	printf("test_server: all tests passed\n");
	return (0);
}
