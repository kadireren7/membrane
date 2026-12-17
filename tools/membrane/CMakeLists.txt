# Mega Phase A, PR A2: the local model registry + the new `membrane`
# control CLI. Only evaluated when MEMBRANE_ENABLE_LLAMA=ON (see the
# top-level CMakeLists.txt's if(MEMBRANE_ENABLE_LLAMA) block) -- like
# membrane_gpu_device/membrane_decode_loop, this needs real GGUF
# validation (gpu_device.h's membrane_gpu_estimate_model()) and its one
# real dependency, nlohmann::json, is vendored inside the llama.cpp
# submodule (third_party/llama.cpp/vendor/nlohmann) -- see registry_core.h's
# own top comment for why this module is llama-free in spirit even though
# it is built here.
set(MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor)
# Mega Phase A, PR A3: cpp-httplib -- also vendored inside the llama.cpp
# submodule (same directory as nlohmann/json above), so `membrane serve`
# adds zero new external dependencies (Section 17 of the task: "do not
# import a huge web framework... casually"). Header-only, HTTP only (no
# CPPHTTPLIB_OPENSSL_SUPPORT defined -- this server is loopback-only by
# default and never needs TLS), so no extra system library beyond
# pthread (already required by std::thread, used for the listener
# thread).
set(MEMBRANE_CPP_HTTPLIB_INCLUDE_DIR
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor/cpp-httplib)
find_package(Threads REQUIRED)

# This vendored copy is split header+impl (httplib.h declares, httplib.cpp
# defines -- confirmed directly: linking against the header alone produced
# undefined references to every httplib::Server/Response member function),
# not the classic single-header drop-in -- compiled once here as its own
# static library, upstream's own -w (this is third-party code, not ours)
# carried over from its own vendor/cpp-httplib/CMakeLists.txt.
add_library(membrane_cpp_httplib STATIC
  ${MEMBRANE_CPP_HTTPLIB_INCLUDE_DIR}/httplib.cpp)
set_target_properties(membrane_cpp_httplib PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(membrane_cpp_httplib PRIVATE -w)
target_include_directories(membrane_cpp_httplib PUBLIC
  ${MEMBRANE_CPP_HTTPLIB_INCLUDE_DIR})
target_link_libraries(membrane_cpp_httplib PUBLIC Threads::Threads)

# Mega Phase B, PR B1: the shared "mkdir -p + atomic write" helper (fs_util.h's
# own top comment) -- registry_core.cpp, server_config.cpp, and
# service_cmd.cpp's unit-file write all link this instead of each carrying
# their own copy.
add_library(membrane_fs_util STATIC fs_util.cpp platform_paths.cpp)
set_target_properties(membrane_fs_util PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_fs_util PUBLIC membrane_sanitizers)
target_include_directories(membrane_fs_util PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane ${CMAKE_SOURCE_DIR}/include)

# Mega Phase B, PR B1: minimal safe subprocess runner (subprocess.h's own
# top comment) -- fork()+execvp(), never system()/popen().
add_library(membrane_subprocess STATIC subprocess.cpp)
set_target_properties(membrane_subprocess PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_subprocess PUBLIC membrane_sanitizers)
target_include_directories(membrane_subprocess PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane ${CMAKE_SOURCE_DIR}/include)

# Mega Phase B, PR B1: pure systemd --user unit-file generation (systemd_
# unit.h's own top comment) -- no filesystem/systemctl access here.
add_library(membrane_systemd_unit STATIC systemd_unit.cpp)
set_target_properties(membrane_systemd_unit PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_systemd_unit PUBLIC membrane_sanitizers)
target_include_directories(membrane_systemd_unit PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

# Mega Phase D, PR D4: pure launchd LaunchAgent plist generation
# (launchd_unit.h's own top comment) -- the macOS analog of
# membrane_systemd_unit above, same pure-generation/no-filesystem split.
# Built unconditionally (not #ifdef __APPLE__-guarded at the CMake
# level) so its own unit tests run on every platform, including this
# project's normal Linux CI -- pure string generation needs no real
# launchd to test, exactly like membrane_systemd_unit's own tests need
# no real systemd.
add_library(membrane_launchd_unit STATIC launchd_unit.cpp)
set_target_properties(membrane_launchd_unit PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_launchd_unit PUBLIC membrane_sanitizers)
target_include_directories(membrane_launchd_unit PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

# Mega Phase D, PR D5: pure Windows Task Scheduler XML generation
# (windows_task.h's own top comment) -- the Windows analog of
# membrane_systemd_unit/membrane_launchd_unit above, same pure-
# generation/no-filesystem split, built unconditionally (not #ifdef
# _WIN32-guarded) so its own unit tests run on every platform too.
add_library(membrane_windows_task STATIC windows_task.cpp)
set_target_properties(membrane_windows_task PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_windows_task PUBLIC membrane_sanitizers)
target_include_directories(membrane_windows_task PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane ${CMAKE_SOURCE_DIR}/include)

# Mega Phase B, PR B1: the persistent `membrane serve` config (server_
# config.h's own top comment) -- listen_address/port/default_model/
# log_level, atomically written via membrane_fs_util.
add_library(membrane_server_config STATIC server_config.cpp)
set_target_properties(membrane_server_config PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_server_config PUBLIC membrane_sanitizers
  membrane_fs_util)
target_include_directories(membrane_server_config PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_server_config PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

add_library(membrane_registry_core STATIC registry_core.cpp)
set_target_properties(membrane_registry_core PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
# Real bug found and fixed (Mega Phase A, PR A3): this library previously
# linked nothing at all, so it was NEVER actually compiled with ASan/
# UBSan/TSan instrumentation under a sanitizer configure -- confirmed
# directly (`nm` on the built .a/test binary showed zero __asan_*
# symbols) -- meaning PR A2's own "ASan/UBSan clean" claim for
# test_registry_core was not actually testing anything. membrane_
# sanitizers is the project's own INTERFACE library carrying the real
# -fsanitize flags (see the root CMakeLists.txt's own top-of-file
# comment) -- every other pure module links it PUBLIC; this one now
# does too.
target_link_libraries(membrane_registry_core PUBLIC membrane_sanitizers
  membrane_fs_util)
target_include_directories(membrane_registry_core PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_registry_core PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Mega Phase B, PR B2: the streaming token callback's UTF-8-boundary
# helper (utf8_stream.h's own top comment) -- pure, no httplib/llama
# dependency, so multilingual/emoji fragment boundaries are unit-tested
# directly rather than only through a real model's own real byte output.
add_library(membrane_utf8_stream STATIC utf8_stream.cpp)
set_target_properties(membrane_utf8_stream PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_utf8_stream PUBLIC membrane_sanitizers)
target_include_directories(membrane_utf8_stream PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

# Mega Phase A, PR A3: the local OpenAI-compatible HTTP server (server.h's
# own top comment has the full contract) -- its own library, not compiled
# directly into the `membrane` executable, so test_server.cpp (below) can
# link and drive a REAL membrane_server_run() instance without duplicating
# any of its code.
## Post-v1 product-polish: the ONE authoritative chat-completion
## finish_reason decision (chat_finish_reason.h's own top comment) --
## its own tiny, pure, llama-free/httplib-free library so its unit test
## links nothing heavier than this one function.
add_library(membrane_chat_finish_reason STATIC chat_finish_reason.cpp)
set_target_properties(membrane_chat_finish_reason PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_chat_finish_reason PUBLIC membrane_sanitizers)
target_include_directories(membrane_chat_finish_reason PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

# Milestone K: the adaptive controller (adaptive_controller.h) -- one thread
# inside `membrane serve`, driving the pure membrane_adaptive layer and the
# J apply pipeline.
add_library(membrane_adaptive_controller STATIC adaptive_controller.cpp)
set_target_properties(membrane_adaptive_controller PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_adaptive_controller PUBLIC membrane_sanitizers
  membrane_adaptive membrane_apply_cmd membrane_advise_cmd
  membrane_server_config Threads::Threads)
target_include_directories(membrane_adaptive_controller PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_adaptive_controller PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# v1.3 (Milestone N1): response_format -> GBNF grammar + independent
# post-generation validation (structured_output.h's own top comment).
add_library(membrane_structured_output STATIC structured_output.cpp)
set_target_properties(membrane_structured_output PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_structured_output PUBLIC membrane_sanitizers)
target_include_directories(membrane_structured_output PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# v1.3 (Milestones O and P): resource budgets, reservation ledger,
# workload profiles/identity and the priority scheduler.
add_library(membrane_workload_engine STATIC workload_engine.cpp)
set_target_properties(membrane_workload_engine PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
target_link_libraries(membrane_workload_engine PUBLIC membrane_sanitizers
  membrane_fs_util Threads::Threads)
target_include_directories(membrane_workload_engine PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# v1.3 (Milestone Q): local calibration store, fit and evaluation (pure).
add_library(membrane_calibration STATIC calibration.cpp)
set_target_properties(membrane_calibration PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_calibration PUBLIC membrane_sanitizers
  membrane_fs_util)
target_include_directories(membrane_calibration PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

add_library(membrane_server STATIC server.cpp)
set_target_properties(membrane_server PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_server PUBLIC membrane_registry_core
  membrane_runtime_session membrane_cpp_httplib membrane_product_cli
  membrane_utf8_stream membrane_chat_finish_reason membrane_server_config
  membrane_adaptive_controller membrane_structured_output
  membrane_workload_engine membrane_sha256 membrane_calibration llama)
target_include_directories(membrane_server PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_server PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${CMAKE_SOURCE_DIR}/tools/membrane-llama-runtime
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Mega Phase B, PR B1: a thin HTTP client against a running `membrane
# serve`/service instance's own GET /v1/status (status_client.h's own top
# comment) -- shared by `membrane status` (existing, A4) and `membrane
# service status` (new, this PR).
add_library(membrane_status_client STATIC status_client.cpp)
set_target_properties(membrane_status_client PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_status_client PUBLIC membrane_sanitizers
  membrane_cpp_httplib)
target_include_directories(membrane_status_client PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_status_client PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Post-v1 product-polish, PR 1: the one real per-platform "is MEMBRANE's
# own background service installed/active right now" probe (service_
# state.h's own top comment) -- extracted out of doctor_cmd.cpp's
# pre-existing check_service() so `membrane doctor`, `membrane use`,
# `membrane model pin/unpin`, and `membrane service start`'s own new
# not-installed guard (below) all read the exact same real state instead
# of five independently-drifting subprocess calls.
add_library(membrane_service_state STATIC service_state.cpp)
set_target_properties(membrane_service_state PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_service_state PUBLIC membrane_sanitizers
  membrane_subprocess membrane_systemd_unit membrane_launchd_unit
  membrane_windows_task)
target_include_directories(membrane_service_state PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

# Mega Phase B, PR B1: `membrane service ...` itself (service_cmd.h's own
# top comment) -- installs/manages membrane.service as a systemd --user
# unit; never a second daemon-supervision implementation.
# Mega Phase D, PR D4: also links membrane_launchd_unit -- service_cmd.cpp
# dispatches between the two backends via #ifdef __APPLE__ internally
# (server.h's own foreground membrane_server_run() stays the one, shared
# runtime either platform supervises -- Section 4's "never duplicate
# server/runtime logic" satisfied by construction, not by convention).
# Mega Phase D, PR D5: also links membrane_windows_task -- a third real
# backend (Windows Task Scheduler), same #ifdef-dispatched pattern,
# now #ifdef _WIN32 alongside the existing #ifdef __APPLE__ branch.
add_library(membrane_service_cmd STATIC service_cmd.cpp)
set_target_properties(membrane_service_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_service_cmd PUBLIC membrane_sanitizers
  membrane_systemd_unit membrane_launchd_unit membrane_windows_task
  membrane_server_config membrane_subprocess membrane_status_client
  membrane_service_state membrane_fs_util membrane_product_cli)
target_include_directories(membrane_service_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_service_cmd PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Mega Phase C, PR C1: `membrane doctor` -- the unified product-facing
# diagnostic surface (doctor_cmd.h's own top comment). Orchestrates the
# same registry/config/service/status primitives service_cmd already
# uses, plus a real subprocess call into membrane-run --doctor --json
# for hardware/RAM (never a second hardware-detection implementation).
add_library(membrane_doctor_cmd STATIC doctor_cmd.cpp)
set_target_properties(membrane_doctor_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_doctor_cmd PUBLIC membrane_sanitizers
  membrane_registry_core membrane_server_config membrane_subprocess
  membrane_status_client membrane_service_state membrane_product_cli
  membrane_ui membrane_adaptive membrane_adaptive_controller
  membrane_runtime_adapters)
target_include_directories(membrane_doctor_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_doctor_cmd PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Mega Phase D, PR D6: small CLI-composition helpers (cli_shared.h's own
# top comment) -- extracted out of setup_cmd.cpp, which now links this
# instead of carrying its own copy; use_cmd.cpp (below) reuses the same
# library rather than a second copy.
add_library(membrane_cli_shared STATIC cli_shared.cpp)
set_target_properties(membrane_cli_shared PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_cli_shared PUBLIC membrane_sanitizers)
target_include_directories(membrane_cli_shared PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane ${CMAKE_SOURCE_DIR}/include)

# Mega Phase C, PR C1: `membrane setup` -- the guided onboarding flow
# (setup_cmd.h's own top comment). Orchestrates membrane_doctor_collect(),
# membrane_model_cmd_dispatch(), and membrane_service_cmd_dispatch()
# in-process (real function calls, never a subprocess of itself) --
# model_cmd.cpp is compiled directly into the `membrane` executable
# (not its own library, matching its pre-existing A2 shape), so this
# library depends on it via the executable's own link step instead of a
# library-to-library dependency (see the `membrane` target's own
# sources/link libraries below).
add_library(membrane_setup_cmd STATIC setup_cmd.cpp)
set_target_properties(membrane_setup_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_setup_cmd PUBLIC membrane_sanitizers
  membrane_registry_core membrane_server_config membrane_doctor_cmd
  membrane_service_cmd membrane_cpp_httplib membrane_product_cli
  membrane_cli_shared)
target_include_directories(membrane_setup_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/include)
target_include_directories(membrane_setup_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_setup_cmd PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Mega Phase D, PR D1: the built-in model catalog (model_catalog.h's own
# top comment) -- pure, no filesystem/network access, parses the
# compiled-in catalog JSON once per call. nlohmann::json is its one real
# dependency (same vendored copy every other *_core module already
# uses).
add_library(membrane_model_catalog STATIC model_catalog.cpp)
set_target_properties(membrane_model_catalog PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_model_catalog PUBLIC membrane_sanitizers)
target_include_directories(membrane_model_catalog PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Mega Phase D, PR D1: real HTTPS downloads (download_manager.h's own
# top comment) -- libcurl, not cpp-httplib+OpenSSL (this dev host had no
# root access to install libssl-dev, but libcurl4-openssl-dev was
# already present; libcurl is also the de facto standard C library for
# exactly this use case). find_package(CURL) uses CMake's own bundled
# FindCURL module -- no new vendored dependency, a real system library
# already linked by countless other Debian packages.
find_package(CURL REQUIRED)
add_library(membrane_sha256 STATIC sha256.cpp)
set_target_properties(membrane_sha256 PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_sha256 PUBLIC membrane_sanitizers)
target_include_directories(membrane_sha256 PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

add_library(membrane_download_manager STATIC download_manager.cpp)
set_target_properties(membrane_download_manager PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_download_manager PUBLIC membrane_sanitizers
  membrane_sha256 membrane_fs_util membrane_subprocess CURL::libcurl)

# Mega Phase D, PR D2: hardware-aware variant selection (variant_
# selector.h's own top comment) -- pure, reuses the existing, already-
# documented membrane_host_memory_guard_resolve() (host_memory_guard.h,
# a top-level llama-free library, Phase 34) rather than a second,
# independently-drifting "does this fit" implementation.
add_library(membrane_variant_selector STATIC variant_selector.cpp)
set_target_properties(membrane_variant_selector PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_variant_selector PUBLIC membrane_sanitizers
  membrane_model_catalog membrane_host_memory_guard)
target_include_directories(membrane_variant_selector PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane-run)

# Mega Phase D, PR D6: `membrane use MODEL` -- orchestrates catalog
# resolution/variant selection/the real install transaction/the registry/
# server_config/the new live-switch admin endpoint (use_cmd.h's own top
# comment has the full contract). Like membrane_setup_cmd, it calls
# membrane_model_cmd_dispatch() (model_cmd.h), which is compiled directly
# into the `membrane` EXECUTABLE, not its own library -- this library
# depends on that symbol via the executable's own final link step.
add_library(membrane_use_cmd STATIC use_cmd.cpp)
set_target_properties(membrane_use_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_use_cmd PUBLIC membrane_sanitizers
  membrane_registry_core membrane_server_config membrane_model_catalog
  membrane_variant_selector membrane_status_client membrane_doctor_cmd
  membrane_service_state membrane_cli_shared membrane_product_cli
  membrane_models_cmd llama)
target_include_directories(membrane_use_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_use_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Milestone G1 (Planner v2 foundation): `membrane plan MODEL` -- a
# READ-ONLY orchestrator over registry_core.h/model_catalog.h (identity),
# variant_selector.h (catalog-only quant estimate), gpu_device.h/
# runtime_session.h (one real hardware snapshot), and
# membrane_context_recommender (the actual context/GPU-layers/KV-
# precision/KV-placement decision, real ggml_row_size()-based KV bytes),
# assembled into the common membrane_plan_t representation
# (membrane_plan.h). See plan_cmd.h's own top comment for the read-only
# contract.
# Milestone H3: runtime_plan_cmd.cpp adds `membrane plan MODEL --runtime
# ID` (read-only runtime applicability assessment) on top of the
# unchanged Planner v2 path.
add_library(membrane_plan_cmd STATIC plan_cmd.cpp runtime_plan_cmd.cpp)
set_target_properties(membrane_plan_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_plan_cmd PUBLIC membrane_sanitizers
  membrane_registry_core membrane_model_catalog membrane_variant_selector
  membrane_gpu_device membrane_runtime_session membrane_kv_store_telemetry
  membrane_plan membrane_plan_v2_resolver membrane_product_cli
  membrane_runtime_plan_assessment membrane_runtime_adapters
  membrane_workload_engine
  membrane_runtime_cmd membrane_ui llama)
target_include_directories(membrane_plan_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_plan_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone H1 (runtime abstraction foundation): `membrane runtime
# list|inspect` -- a thin CLI wrapper over runtime_capabilities.h's own
# static, llama-free runtime table (tools/membrane-run/runtime_
# capabilities.h/.c, the membrane_runtime_capabilities library defined
# in the root CMakeLists.txt). No registry/config/service dependency
# at all -- see runtime_cmd.h's own top comment on the read-only
# guarantee this command makes.
# Milestone H2: the static runtime adapter table (runtime_adapter.h) and
# the first external adapter, Ollama -- READ-ONLY (runtime_ollama.h's own
# top comment: an enforced 3-call allowlist, no inference, no mutation).
# Reuses the already-vendored cpp-httplib + nlohmann/json; no new
# dependency. Kept out of membrane_runtime_capabilities so the generic,
# pure capability module stays HTTP-free.
add_library(membrane_runtime_adapters STATIC runtime_registry.cpp
  runtime_ollama.cpp runtime_vllm.cpp)
set_target_properties(membrane_runtime_adapters PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_runtime_adapters PUBLIC membrane_sanitizers
  membrane_runtime_capabilities membrane_cpp_httplib)
target_include_directories(membrane_runtime_adapters PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

add_library(membrane_runtime_cmd STATIC runtime_cmd.cpp)
set_target_properties(membrane_runtime_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_runtime_cmd PUBLIC membrane_sanitizers
  membrane_runtime_capabilities membrane_runtime_adapters
  membrane_product_cli)
target_include_directories(membrane_runtime_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_runtime_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Post-v1 product-polish, prompt 3: the pure, llama-free/httplib-free
# SSE incremental parser `membrane chat` uses to turn the server's own
# real streamed wire format into plain text -- its own tiny library so
# its unit test links nothing heavier than this one module (chat_stream_
# parser.h's own top comment).
add_library(membrane_chat_stream_parser STATIC chat_stream_parser.cpp)
set_target_properties(membrane_chat_stream_parser PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_chat_stream_parser PUBLIC membrane_sanitizers)
target_include_directories(membrane_chat_stream_parser PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_chat_stream_parser PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Post-v1 product-polish, prompt 3: `membrane chat` -- a thin, human-
# facing terminal client of the EXISTING OpenAI-compatible server
# (chat_cmd.h's own top comment has the full architectural contract).
# Reuses membrane_use_cmd for model resolution and membrane_doctor_cmd
# for server-reachability guidance -- never a second model-lifecycle or
# service-state implementation.
add_library(membrane_chat_cmd STATIC chat_cmd.cpp)
set_target_properties(membrane_chat_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_chat_cmd PUBLIC membrane_sanitizers
  membrane_chat_stream_parser membrane_server_config membrane_status_client
  membrane_doctor_cmd membrane_use_cmd membrane_cpp_httplib
  membrane_product_cli)
target_include_directories(membrane_chat_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)
target_include_directories(membrane_chat_cmd PRIVATE
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# Milestone I2: the runtime-agnostic half of the observation provider --
# host/GPU mapping and snapshot rendering (observe_shared.h's own top
# comment) -- pulled out of observe_cmd.cpp so BOTH the native provider
# (membrane_observe_cmd, below) and the Ollama provider
# (membrane_observe_ollama, below) can depend on it without depending on
# each other (avoids the circular dependency a shared function inside
# either provider's own library would create).
add_library(membrane_observe_shared STATIC observe_shared.cpp)
set_target_properties(membrane_observe_shared PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_observe_shared PUBLIC membrane_sanitizers
  membrane_observation membrane_gpu_device membrane_runtime_session
  membrane_ui llama)
target_include_directories(membrane_observe_shared PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_observe_shared PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone I2: `membrane observe --runtime ollama` -- the Ollama
# observation provider (observe_ollama.h's own top comment: READ-ONLY,
# GET /api/version + GET /api/ps only, via membrane_runtime_adapters'
# existing Ollama adapter) over the SAME membrane_observe_shared mapping/
# rendering and membrane_observation snapshot model the native provider
# uses -- no second telemetry model.
add_library(membrane_observe_ollama STATIC observe_ollama.cpp)
set_target_properties(membrane_observe_ollama PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_observe_ollama PUBLIC membrane_sanitizers
  membrane_observe_shared membrane_runtime_adapters membrane_gpu_device
  membrane_runtime_session membrane_runtime_capabilities llama)
target_include_directories(membrane_observe_ollama PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_observe_ollama PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone I1 (observation foundation): `membrane observe` -- the
# membrane-native observation provider (observe_cmd.h's own top comment:
# READ-ONLY, reuses the existing host/GPU/service/config/status/registry/
# GGUF probes and Planner v2 via membrane_plan_cmd) over the pure
# membrane_observation snapshot model. Milestone I2: also dispatches
# `--runtime ollama` to membrane_observe_ollama (observe_cmd.h's dispatch
# doc comment).
add_library(membrane_observe_cmd STATIC observe_cmd.cpp)
set_target_properties(membrane_observe_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_observe_cmd PUBLIC membrane_sanitizers
  membrane_observation membrane_observe_shared membrane_observe_ollama
  membrane_plan_cmd membrane_registry_core
  membrane_server_config membrane_status_client membrane_service_state
  membrane_gpu_device membrane_runtime_session membrane_runtime_capabilities
  membrane_kv_residency_policy membrane_product_cli llama)
target_include_directories(membrane_observe_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_observe_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone I3 (memory intelligence): `membrane advise` -- the CLI for
# the pure membrane_memory_intelligence_assemble() (tools/membrane-run/
# memory_intelligence.h). READ-ONLY: reuses membrane_observe_cmd/
# membrane_observe_ollama's own existing collection functions (advise_
# cmd.h's own top comment) -- no new probe, no new Ollama route.
add_library(membrane_advise_cmd STATIC advise_cmd.cpp)
set_target_properties(membrane_advise_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_advise_cmd PUBLIC membrane_sanitizers
  membrane_memory_intelligence membrane_observation membrane_observe_cmd
  membrane_observe_ollama membrane_runtime_capabilities membrane_product_cli
  membrane_ui llama)
target_include_directories(membrane_advise_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_advise_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone J (active control): `membrane apply` -- the one mutating step
# of plan -> observe -> advise -> apply. Reuses advise's collection and the
# pure action compiler/engine (tools/membrane-run/action.h); talks only to
# MEMBRANE's own loopback admin routes, server.json, and (for ollama) the
# single allowlisted unload request. See docs/active-control.md.
add_library(membrane_apply_cmd STATIC apply_cmd.cpp)
set_target_properties(membrane_apply_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_apply_cmd PUBLIC membrane_sanitizers
  membrane_action membrane_advise_cmd membrane_plan_cmd
  membrane_runtime_adapters membrane_status_client membrane_server_config
  membrane_cli_shared membrane_observation membrane_runtime_capabilities
  membrane_product_cli membrane_ui llama)
target_include_directories(membrane_apply_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_apply_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone L: `membrane run MODEL` -- gathers per-runtime facts through the
# adapter table and asks the pure orchestrator which runtime fits, and why.
add_library(membrane_orchestrate_cmd STATIC orchestrate_cmd.cpp)
set_target_properties(membrane_orchestrate_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_orchestrate_cmd PUBLIC membrane_sanitizers
  membrane_orchestrator membrane_plan_cmd membrane_runtime_adapters
  membrane_use_cmd membrane_status_client membrane_cli_shared membrane_ui
  membrane_gpu_device membrane_runtime_session membrane_registry_core
  membrane_server_config membrane_product_cli llama)
target_include_directories(membrane_orchestrate_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_orchestrate_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Final productization: the one place human-output styling (color, symbols,
# NO_COLOR / --no-color / TTY detection) is decided -- see ui.h.
add_library(membrane_ui STATIC ui.cpp)
set_target_properties(membrane_ui PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_ui PUBLIC membrane_sanitizers)
target_include_directories(membrane_ui PUBLIC ${CMAKE_SOURCE_DIR}/tools/membrane)

# Final productization: pure model-name matcher (exact -> prefix -> substring
# -> fuzzy) and the numbered picker, both dependency-free.
add_library(membrane_model_match STATIC model_match.cpp picker.cpp)
set_target_properties(membrane_model_match PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_model_match PUBLIC membrane_sanitizers membrane_ui)
target_include_directories(membrane_model_match PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane)

# Final productization: model rows (registry + catalog + live service), the
# safe resolver (exact / suggest / pick), and `membrane models`.
add_library(membrane_models_cmd STATIC model_views.cpp model_resolve.cpp
  models_cmd.cpp)
set_target_properties(membrane_models_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_models_cmd PUBLIC membrane_sanitizers
  membrane_model_match membrane_ui membrane_model_catalog
  membrane_variant_selector membrane_registry_core membrane_server_config
  membrane_status_client membrane_cli_shared membrane_runtime_session
  membrane_product_cli llama)
target_include_directories(membrane_models_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_models_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Final productization: bare `membrane` status screen (dashboard_cmd.h).
add_library(membrane_dashboard_cmd STATIC dashboard_cmd.cpp)
set_target_properties(membrane_dashboard_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_dashboard_cmd PUBLIC membrane_sanitizers
  membrane_models_cmd membrane_advise_cmd membrane_adaptive_controller
  membrane_adaptive membrane_gpu_device membrane_service_state
  membrane_status_client membrane_server_config membrane_ui
  membrane_product_cli llama)
target_include_directories(membrane_dashboard_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
target_include_directories(membrane_dashboard_cmd PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Milestone K: `membrane adaptive status|enable|disable`.
add_library(membrane_adaptive_cmd STATIC adaptive_cmd.cpp)
set_target_properties(membrane_adaptive_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_adaptive_cmd PUBLIC membrane_sanitizers
  membrane_adaptive_controller membrane_adaptive membrane_server_config
  membrane_cli_shared membrane_cpp_httplib membrane_product_cli)
target_include_directories(membrane_adaptive_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

# v1.3: `membrane budget|profile|workloads` (workload_cmd.cpp).
add_library(membrane_workload_cmd STATIC workload_cmd.cpp)
set_target_properties(membrane_workload_cmd PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane_workload_cmd PUBLIC membrane_sanitizers
  membrane_workload_engine membrane_sha256 membrane_fs_util
  membrane_server_config membrane_cpp_httplib membrane_ui)
if(WIN32)
  target_link_libraries(membrane_workload_cmd PUBLIC bcrypt)
endif()
target_include_directories(membrane_workload_cmd PUBLIC
  ${CMAKE_SOURCE_DIR}/tools/membrane
  ${CMAKE_SOURCE_DIR}/include
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})

add_executable(membrane main.cpp model_cmd.cpp calibrate_cmd.cpp)
set_target_properties(membrane PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(membrane PRIVATE membrane_registry_core
  membrane_gpu_device membrane_runtime_core membrane_product_cli
  membrane_runtime_session membrane_server membrane_service_cmd
  membrane_status_client membrane_server_config membrane_doctor_cmd
  membrane_setup_cmd membrane_model_catalog membrane_download_manager
  membrane_variant_selector membrane_use_cmd membrane_chat_cmd
  membrane_plan_cmd membrane_runtime_cmd membrane_observe_cmd
  membrane_advise_cmd membrane_apply_cmd membrane_adaptive_cmd membrane_ui
  membrane_orchestrate_cmd membrane_models_cmd membrane_dashboard_cmd
  membrane_service_state membrane_cli_shared membrane_workload_cmd llama)
target_include_directories(membrane PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/membrane-run
  ${CMAKE_SOURCE_DIR}/tools/membrane-llama-runtime
  ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
  ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)

# Same install treatment as membrane-run (docs/install.md, packaging.md):
# a second product binary in the same package, same RPATH-to-libdir
# convention so it works outside the build tree without LD_LIBRARY_PATH.
file(RELATIVE_PATH MEMBRANE_RPATH_TO_LIBDIR
  "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
# Milestone M: "$ORIGIN" is ELF-only. On macOS dyld ignores it, so the
# installed (and packaged) binary could not find its sibling dylibs -- found
# by running the extracted portable archive, which no earlier job did.
if(APPLE)
  set(MEMBRANE_CLI_RPATH_ORIGIN "@loader_path")
else()
  set(MEMBRANE_CLI_RPATH_ORIGIN "$ORIGIN")
endif()
set_target_properties(membrane PROPERTIES
  INSTALL_RPATH "${MEMBRANE_CLI_RPATH_ORIGIN}/${MEMBRANE_RPATH_TO_LIBDIR}"
  BUILD_WITH_INSTALL_RPATH FALSE
  SKIP_BUILD_RPATH FALSE)
install(TARGETS membrane RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(MEMBRANE_BUILD_TESTS)
  # CI-safe: exercises registry_core.h's pure add/remove/list/find/
  # identity-check logic against a temp directory this test creates and
  # removes itself -- never the user's real registry, no real GGUF model
  # needed (registry_core itself never validates GGUF-ness; that is
  # model_cmd.cpp's job, covered separately below).
  add_executable(test_registry_core test_registry_core.cpp)
  set_target_properties(test_registry_core PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_registry_core PRIVATE membrane_registry_core)
  target_include_directories(test_registry_core PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_registry_core COMMAND test_registry_core)

  # Mega Phase D, PR D1: pure, no-network, no-filesystem unit tests for
  # the built-in model catalog.
  add_executable(test_model_catalog test_model_catalog.cpp)
  set_target_properties(test_model_catalog PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_model_catalog PRIVATE membrane_model_catalog)
  target_include_directories(test_model_catalog PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_model_catalog COMMAND test_model_catalog)

  # Mega Phase D, PR D1: CI-safe (no real network) unit tests for the
  # download manager -- disk-space checking, sha256 computation against
  # a real local file, and the HTTPS-only URL guard. See
  # test_download_manager.cpp's own top comment for why the real,
  # network-dependent transfer path is verified manually, not here.
  add_executable(test_download_manager test_download_manager.cpp)
  set_target_properties(test_download_manager PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_download_manager PRIVATE
    membrane_download_manager)
  target_include_directories(test_download_manager PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_download_manager COMMAND test_download_manager)

  # Mega Phase D, PR D2: pure unit tests for hardware-aware variant
  # selection -- synthetic hardware facts, no real /proc read.
  add_executable(test_variant_selector test_variant_selector.cpp)
  set_target_properties(test_variant_selector PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_variant_selector PRIVATE
    membrane_variant_selector)
  target_include_directories(test_variant_selector PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_variant_selector COMMAND test_variant_selector)

  # Mega Phase A, PR A3: black-box HTTP tests (test_server.cpp's own top
  # comment) against a real membrane_server_run() instance -- CI-safe, no
  # real GGUF model (an isolated, empty temp-directory registry).
  add_executable(test_server test_server.cpp)
  set_target_properties(test_server PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_server PRIVATE membrane_server llama)
  target_include_directories(test_server PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  add_test(NAME test_server COMMAND test_server)

  # Mega Phase C, PR C1: unit tests for the new `membrane doctor`/
  # `membrane setup` commands (test_doctor_cmd.cpp/test_setup_cmd.cpp's
  # own top comments) -- both llama-linked (membrane_doctor_cmd itself
  # is llama-free, but this project's existing convention keeps every
  # membrane-tool test alongside test_server/test_registry_core here
  # rather than splitting further).
  add_executable(test_doctor_cmd test_doctor_cmd.cpp)
  set_target_properties(test_doctor_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_doctor_cmd PRIVATE membrane_doctor_cmd
    membrane_registry_core membrane_server_config)
  target_include_directories(test_doctor_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  add_test(NAME test_doctor_cmd COMMAND test_doctor_cmd)

  # membrane_setup_cmd calls membrane_model_cmd_dispatch() (model_cmd.h),
  # which is compiled directly into the `membrane` EXECUTABLE (model_cmd.cpp
  # is not its own library, matching its pre-existing Mega Phase A shape --
  # see the `membrane` target above) -- this test executable needs the
  # same source + the same real GGUF-validation dependencies
  # (membrane_gpu_device/membrane_runtime_core/llama) model_cmd.cpp itself
  # needs, or the link would fail with an undefined reference.
  add_executable(test_setup_cmd test_setup_cmd.cpp model_cmd.cpp)
  set_target_properties(test_setup_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_setup_cmd PRIVATE membrane_setup_cmd
    membrane_registry_core membrane_server_config membrane_product_cli
    membrane_gpu_device membrane_runtime_core membrane_runtime_session
    membrane_model_catalog membrane_download_manager
    membrane_variant_selector membrane_status_client llama)
  target_include_directories(test_setup_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${CMAKE_SOURCE_DIR}/tools/membrane-llama-runtime
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_setup_cmd COMMAND test_setup_cmd)

  # Mega Phase D, PR D6: unit/integration tests for `membrane use`
  # (test_use_cmd.cpp's own top comment) -- same real-model_cmd.cpp-
  # linked-directly-into-the-test-binary shape as test_setup_cmd above
  # (membrane_use_cmd itself calls membrane_model_cmd_dispatch(), which
  # is only ever compiled into the real `membrane` executable or, here,
  # directly into this test binary).
  add_executable(test_use_cmd test_use_cmd.cpp model_cmd.cpp)
  set_target_properties(test_use_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_use_cmd PRIVATE membrane_use_cmd
    membrane_server membrane_registry_core membrane_server_config
    membrane_product_cli membrane_gpu_device membrane_runtime_core
    membrane_runtime_session membrane_model_catalog
    membrane_download_manager membrane_variant_selector
    membrane_status_client membrane_doctor_cmd membrane_cli_shared llama)
  target_include_directories(test_use_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${CMAKE_SOURCE_DIR}/tools/membrane-llama-runtime
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_use_cmd COMMAND test_use_cmd)

  # Milestone G1 (Planner v2 foundation): unit/integration tests for
  # `membrane plan` (test_plan_cmd.cpp's own top comment) -- driven
  # in-process against the real repository fixture models/stories15M.gguf
  # (GGUF-metadata-only reads, never a full model load), same isolated-
  # temp-registry convention as test_use_cmd above. plan_cmd.cpp never
  # calls membrane_model_cmd_dispatch(), so (unlike test_use_cmd/test_
  # setup_cmd above) this test binary does not need model_cmd.cpp.
  add_executable(test_plan_cmd test_plan_cmd.cpp)
  set_target_properties(test_plan_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_plan_cmd PRIVATE membrane_plan_cmd
    membrane_registry_core membrane_product_cli membrane_plan_v2_resolver)
  target_include_directories(test_plan_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  target_compile_definitions(test_plan_cmd PRIVATE
    MEMBRANE_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME test_plan_cmd COMMAND test_plan_cmd)

  # Milestone H1: unit tests for `membrane runtime list|inspect`
  # (test_runtime_cmd.cpp's own top comment) -- driven in-process, no
  # registry/config/service isolation needed at all (unlike test_plan_
  # cmd/test_doctor_cmd above): runtime_cmd.cpp touches none of them.
  add_executable(test_runtime_cmd test_runtime_cmd.cpp)
  set_target_properties(test_runtime_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_runtime_cmd PRIVATE membrane_runtime_cmd
    membrane_runtime_capabilities membrane_product_cli)
  target_include_directories(test_runtime_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  add_test(NAME test_runtime_cmd COMMAND test_runtime_cmd)

  # Milestone H2: the read-only Ollama adapter's own tests -- a real
  # in-process httplib::Server on an ephemeral loopback port serves
  # deterministic Ollama-shaped fixtures, so no Ollama install is needed
  # (and a real Ollama on this host is never contacted: every test pins
  # MEMBRANE_OLLAMA_ENDPOINT to the mock or to a closed port).
  add_executable(test_runtime_ollama test_runtime_ollama.cpp)
  set_target_properties(test_runtime_ollama PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_runtime_ollama PRIVATE membrane_runtime_cmd
    membrane_runtime_adapters membrane_runtime_capabilities
    membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_runtime_ollama PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  add_test(NAME test_runtime_ollama COMMAND test_runtime_ollama)

  # Milestone H3: runtime-aware plan assessment -- pure classification
  # tests against the real native/Ollama capability matrices, plus
  # `membrane plan --runtime` end to end (real SmolLM2 GGUF fixture for
  # the native path, GGUF metadata only; in-process mock server for
  # Ollama, which is never really contacted).
  add_executable(test_runtime_plan test_runtime_plan.cpp)
  set_target_properties(test_runtime_plan PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_runtime_plan PRIVATE membrane_plan_cmd
    membrane_runtime_plan_assessment membrane_runtime_adapters
    membrane_registry_core membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_runtime_plan PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  target_compile_definitions(test_runtime_plan PRIVATE
    MEMBRANE_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME test_runtime_plan COMMAND test_runtime_plan)

  # Milestone I1: `membrane observe` -- pure snapshot assembly from
  # synthetic inputs, plus the real read-only provider end to end in an
  # isolated env (registry/config/service probe overridden; the server
  # endpoint points at a closed loopback port or an in-process mock).
  add_executable(test_observe_cmd test_observe_cmd.cpp)
  set_target_properties(test_observe_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_observe_cmd PRIVATE membrane_observe_cmd
    membrane_registry_core membrane_server_config membrane_product_cli
    membrane_cpp_httplib)
  target_include_directories(test_observe_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  target_compile_definitions(test_observe_cmd PRIVATE
    MEMBRANE_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME test_observe_cmd COMMAND test_observe_cmd)

  # Milestone I2: `membrane observe --runtime ollama` -- same in-process
  # mock-httplib-server pattern as test_runtime_ollama.cpp (a real Ollama
  # daemon is never contacted), plus route-trap coverage proving only
  # GET /api/version + GET /api/ps are ever requested.
  add_executable(test_observe_ollama test_observe_ollama.cpp)
  set_target_properties(test_observe_ollama PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_observe_ollama PRIVATE membrane_observe_cmd
    membrane_runtime_adapters membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_observe_ollama PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_observe_ollama COMMAND test_observe_ollama)

  # Milestone I3: `membrane advise` -- CLI-level routing/shape/
  # determinism/read-only tests. The pure assembly logic is already
  # covered, host-independent, by tools/membrane-run/test_memory_
  # intelligence.c; this only proves the CLI wiring, same isolated-env/
  # in-process-mock-server pattern as test_observe_cmd/test_observe_
  # ollama above (never a real service, never a real Ollama daemon).
  add_executable(test_advise_cmd test_advise_cmd.cpp)
  set_target_properties(test_advise_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_advise_cmd PRIVATE membrane_advise_cmd
    membrane_runtime_adapters membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_advise_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_advise_cmd COMMAND test_advise_cmd)

  add_executable(test_model_match test_model_match.cpp)
  set_target_properties(test_model_match PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_model_match PRIVATE membrane_model_match)
  target_include_directories(test_model_match PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_model_match COMMAND test_model_match)

  add_executable(test_model_resolve test_model_resolve.cpp)
  set_target_properties(test_model_resolve PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_model_resolve PRIVATE membrane_models_cmd)
  target_include_directories(test_model_resolve PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_model_resolve COMMAND test_model_resolve)

  add_executable(test_dashboard_cmd test_dashboard_cmd.cpp)
  set_target_properties(test_dashboard_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_dashboard_cmd PRIVATE membrane_dashboard_cmd)
  target_include_directories(test_dashboard_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  add_test(NAME test_dashboard_cmd COMMAND test_dashboard_cmd)

  add_executable(test_models_cmd test_models_cmd.cpp)
  set_target_properties(test_models_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_models_cmd PRIVATE membrane_models_cmd)
  target_include_directories(test_models_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  target_compile_definitions(test_models_cmd PRIVATE
    MEMBRANE_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME test_models_cmd COMMAND test_models_cmd)

  add_executable(test_platform_paths test_platform_paths.cpp)
  set_target_properties(test_platform_paths PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_platform_paths PRIVATE membrane_fs_util)
  target_include_directories(test_platform_paths PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_platform_paths COMMAND test_platform_paths)

  add_executable(test_sha256 test_sha256.cpp)
  set_target_properties(test_sha256 PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_sha256 PRIVATE membrane_sha256)
  target_include_directories(test_sha256 PRIVATE ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_sha256 COMMAND test_sha256)

  add_executable(test_ui test_ui.cpp)
  set_target_properties(test_ui PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_ui PRIVATE membrane_ui)
  target_include_directories(test_ui PRIVATE ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_ui COMMAND test_ui)

  # (orchestrate_cmd -> use_cmd -> membrane_model_cmd_dispatch(), which is
  # compiled directly into the test binary, same shape as test_use_cmd)
  add_executable(test_orchestrate_cmd test_orchestrate_cmd.cpp model_cmd.cpp)
  set_target_properties(test_orchestrate_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_orchestrate_cmd PRIVATE membrane_orchestrate_cmd
    membrane_runtime_adapters membrane_product_cli membrane_cpp_httplib
    membrane_server membrane_registry_core membrane_server_config
    membrane_gpu_device membrane_runtime_core membrane_runtime_session
    membrane_model_catalog membrane_download_manager
    membrane_variant_selector membrane_status_client membrane_doctor_cmd
    membrane_cli_shared llama)
  target_include_directories(test_orchestrate_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tools/membrane-llama-runtime)
  target_include_directories(test_orchestrate_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_orchestrate_cmd COMMAND test_orchestrate_cmd)

  # Milestone L: the read-only vLLM adapter -- parsers, allowlist, capability
  # contract and an in-process mock server with trap routes.
  add_executable(test_runtime_vllm test_runtime_vllm.cpp)
  set_target_properties(test_runtime_vllm PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_runtime_vllm PRIVATE membrane_runtime_adapters
    membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_runtime_vllm PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR})
  add_test(NAME test_runtime_vllm COMMAND test_runtime_vllm)

  # Milestone K: the adaptive controller tick (fake clock, fake
  # observations, fake executor) and the `membrane adaptive` CLI.
  add_executable(test_adaptive_controller test_adaptive_controller.cpp)
  set_target_properties(test_adaptive_controller PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_adaptive_controller PRIVATE
    membrane_adaptive_controller membrane_runtime_adapters
    membrane_product_cli)
  target_include_directories(test_adaptive_controller PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_adaptive_controller COMMAND test_adaptive_controller)

  add_executable(test_adaptive_cmd test_adaptive_cmd.cpp)
  set_target_properties(test_adaptive_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_adaptive_cmd PRIVATE membrane_adaptive_cmd
    membrane_runtime_adapters membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_adaptive_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_adaptive_cmd COMMAND test_adaptive_cmd)

  # Milestone J: `membrane apply` -- dry-run/consent/stale/rollback/audit
  # behavior against in-process mock native and Ollama servers (no real
  # service, no model, no inference; intelligence and the Planner v2 check
  # are injected).
  add_executable(test_apply_cmd test_apply_cmd.cpp)
  set_target_properties(test_apply_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_apply_cmd PRIVATE membrane_apply_cmd
    membrane_runtime_adapters membrane_product_cli membrane_cpp_httplib)
  target_include_directories(test_apply_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_apply_cmd COMMAND test_apply_cmd)

  # Post-v1 product-polish, prompt 3: pure, no-network unit tests for
  # the SSE incremental parser `membrane chat` uses.
  add_executable(test_chat_stream_parser test_chat_stream_parser.cpp)
  set_target_properties(test_chat_stream_parser PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_chat_stream_parser PRIVATE
    membrane_chat_stream_parser)
  target_include_directories(test_chat_stream_parser PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_chat_stream_parser COMMAND test_chat_stream_parser)

  # Post-v1 product-polish, prompt 3: `membrane chat` -- argument
  # parsing and slash commands need no network at all; the HTTP-round-
  # trip cases run against a real, local httplib::Server test fixture
  # (test_chat_cmd.cpp's own top comment) that scripts exactly the
  # responses a real MEMBRANE server would send -- never a real model,
  # never a real MEMBRANE server process. Needs model_cmd.cpp compiled
  # directly in, and therefore llama/gpu_device/runtime_session/etc.,
  # for the exact same reason test_use_cmd above does (chat_cmd.cpp
  # calls membrane_use_cmd_dispatch(), which calls membrane_model_cmd_
  # dispatch() -- Section 2 of the task: reuse `membrane use`, never a
  # second model-lifecycle implementation, and this is the honest link-
  # time cost of that reuse).
  add_executable(test_chat_cmd test_chat_cmd.cpp model_cmd.cpp)
  set_target_properties(test_chat_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_chat_cmd PRIVATE membrane_chat_cmd
    membrane_use_cmd membrane_server membrane_registry_core
    membrane_server_config membrane_product_cli membrane_gpu_device
    membrane_runtime_core membrane_runtime_session membrane_model_catalog
    membrane_download_manager membrane_variant_selector
    membrane_status_client membrane_doctor_cmd membrane_cli_shared llama)
  target_include_directories(test_chat_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run
    ${CMAKE_SOURCE_DIR}/tools/membrane-llama-runtime
    ${MEMBRANE_NLOHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  add_test(NAME test_chat_cmd COMMAND test_chat_cmd)

  # Mega Phase B, PR B1, Section 13: pure tests for the new service-
  # lifecycle modules -- unit generation/path handling, config
  # serialization, atomic write, and subprocess injection safety. None of
  # these touch a real systemd/journalctl (that is the real local smoke
  # test's job, run manually -- see docs/service.md), so they are CI-safe
  # and hermetic like every other test in this file.
  # Post-v1 product-polish, PR 1: pure/hermetic tests for the shared
  # service-lifecycle probe (service_state.h) and the `membrane service
  # start` not-installed guard built on top of it -- see both test
  # files' own top comments for the real v1.0.0 user-session bug this
  # closes. Driven entirely through MEMBRANE_SERVICE_PROBE_OVERRIDE, so
  # neither test ever touches a real systemctl/launchctl/schtasks call.
  add_executable(test_service_state test_service_state.cpp)
  set_target_properties(test_service_state PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_service_state PRIVATE membrane_service_state)
  target_include_directories(test_service_state PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_service_state COMMAND test_service_state)

  add_executable(test_service_cmd test_service_cmd.cpp)
  set_target_properties(test_service_cmd PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_service_cmd PRIVATE membrane_service_cmd
    membrane_product_cli)
  target_include_directories(test_service_cmd PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit
    ${CMAKE_SOURCE_DIR}/tools/membrane-run)
  add_test(NAME test_service_cmd COMMAND test_service_cmd)

  # Post-v1 product-polish: pure unit tests for the shared chat-
  # completion finish_reason decision -- no llama/httplib needed at all.
  add_executable(test_chat_finish_reason test_chat_finish_reason.cpp)
  set_target_properties(test_chat_finish_reason PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_chat_finish_reason PRIVATE
    membrane_chat_finish_reason)
  target_include_directories(test_chat_finish_reason PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_chat_finish_reason COMMAND test_chat_finish_reason)

  add_executable(test_structured_output test_structured_output.cpp)
  set_target_properties(test_structured_output PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_structured_output PRIVATE
    membrane_structured_output llama)
  target_include_directories(test_structured_output PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_structured_output COMMAND test_structured_output)

  add_executable(test_workload_engine test_workload_engine.cpp)
  set_target_properties(test_workload_engine PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_workload_engine PRIVATE membrane_workload_engine)
  target_include_directories(test_workload_engine PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_workload_engine COMMAND test_workload_engine)

  add_executable(test_calibration test_calibration.cpp)
  set_target_properties(test_calibration PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_calibration PRIVATE membrane_calibration)
  target_include_directories(test_calibration PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_calibration COMMAND test_calibration)

  add_executable(test_systemd_unit test_systemd_unit.cpp)
  set_target_properties(test_systemd_unit PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_systemd_unit PRIVATE membrane_systemd_unit)
  target_include_directories(test_systemd_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit ${CMAKE_SOURCE_DIR}/include)
  add_test(NAME test_systemd_unit COMMAND test_systemd_unit)

  # Mega Phase D, PR D4: the launchd analog of test_systemd_unit above --
  # same pure generation/path-handling coverage, no real launchctl. Runs
  # here (normal Linux CI) too, not only on the macOS runner -- pure
  # string logic needs no real launchd to test.
  add_executable(test_launchd_unit test_launchd_unit.cpp)
  set_target_properties(test_launchd_unit PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_launchd_unit PRIVATE membrane_launchd_unit)
  target_include_directories(test_launchd_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit ${CMAKE_SOURCE_DIR}/include)
  add_test(NAME test_launchd_unit COMMAND test_launchd_unit)

  # Mega Phase D, PR D5: the Windows Task Scheduler analog of
  # test_systemd_unit/test_launchd_unit above -- same pure generation/
  # path-handling coverage, no real schtasks.exe. Runs here (normal
  # Linux CI) too, not only on a Windows runner -- pure string logic
  # needs no real Task Scheduler to test.
  add_executable(test_windows_task test_windows_task.cpp)
  set_target_properties(test_windows_task PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_windows_task PRIVATE membrane_windows_task)
  target_include_directories(test_windows_task PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit ${CMAKE_SOURCE_DIR}/include)
  add_test(NAME test_windows_task COMMAND test_windows_task)

  add_executable(test_server_config test_server_config.cpp)
  set_target_properties(test_server_config PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_server_config PRIVATE membrane_server_config)
  target_include_directories(test_server_config PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_server_config COMMAND test_server_config)

  add_executable(test_fs_util test_fs_util.cpp)
  set_target_properties(test_fs_util PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_fs_util PRIVATE membrane_fs_util)
  target_include_directories(test_fs_util PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_fs_util COMMAND test_fs_util)

  add_executable(test_subprocess test_subprocess.cpp)
  set_target_properties(test_subprocess PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_subprocess PRIVATE membrane_subprocess)
  target_include_directories(test_subprocess PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_subprocess COMMAND test_subprocess)

  add_executable(test_utf8_stream test_utf8_stream.cpp)
  set_target_properties(test_utf8_stream PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_utf8_stream PRIVATE membrane_utf8_stream)
  target_include_directories(test_utf8_stream PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_utf8_stream COMMAND test_utf8_stream)

  # Mega Phase B, PR B2: real multi-threaded tests for stream_queue.h's
  # bounded blocking queue (test_stream_queue.cpp's own top comment) --
  # header-only, no llama/httplib dependency, so this links only
  # Threads::Threads (std::thread) directly, matching membrane_cpp_
  # httplib's own precedent for that dependency.
  add_executable(test_stream_queue test_stream_queue.cpp)
  set_target_properties(test_stream_queue PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_stream_queue PRIVATE membrane_sanitizers
    Threads::Threads)
  target_include_directories(test_stream_queue PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_stream_queue COMMAND test_stream_queue)

  # Mega Phase B, PR B3: real multi-threaded tests for request_
  # admission.h's bounded pending-request gate (test_request_admission.cpp's
  # own top comment) -- header-only, no llama/httplib dependency, same
  # Threads::Threads-only precedent as test_stream_queue above.
  add_executable(test_request_admission test_request_admission.cpp)
  set_target_properties(test_request_admission PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_request_admission PRIVATE membrane_sanitizers
    Threads::Threads)
  target_include_directories(test_request_admission PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_request_admission COMMAND test_request_admission)

  # Mega Phase E, PR E1: real multi-threaded tests for decode_concurrency.h's
  # bounded, blocking decode-slot gate -- same header-only,
  # Threads::Threads-only precedent as test_request_admission above.
  add_executable(test_decode_concurrency test_decode_concurrency.cpp)
  set_target_properties(test_decode_concurrency PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_decode_concurrency PRIVATE membrane_sanitizers
    Threads::Threads)
  target_include_directories(test_decode_concurrency PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_decode_concurrency COMMAND test_decode_concurrency)

  # Mega Phase E, PR E2: pure unit tests for residency_planner.h's
  # multi-model-residency slot-selection/eviction decision -- synthetic
  # slot states, same header-only/no-real-hardware precedent as
  # test_variant_selector above.
  add_executable(test_residency_planner test_residency_planner.cpp)
  set_target_properties(test_residency_planner PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_residency_planner PRIVATE membrane_sanitizers)
  target_include_directories(test_residency_planner PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/unit)
  add_test(NAME test_residency_planner COMMAND test_residency_planner)
endif()
