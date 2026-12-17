#include <cstdio>
#include <string>

#include "llama.h"
#include "structured_output.h"
#include "test_helpers.h"

/*
 * v1.3 (Milestone N1): deterministic tests for response_format parsing,
 * schema-subset rejection, grammar generation and post-generation
 * validation. Every grammar this module emits is also compiled by
 * llama.cpp's own GBNF parser (llama_sampler_init_grammar with a NULL
 * vocab only parses -- it is never used to sample here), so a grammar
 * llama.cpp would refuse at request time fails this test instead.
 * Token-level enforcement itself needs a real model and is exercised
 * by the bounded real-inference checks in docs/structured-output.md.
 */

using json = nlohmann::json;

static s_membrane_structured_spec	parse_ok(const json &rf)
{
	s_membrane_structured_spec	spec;
	std::string					code;
	std::string					msg;

	if (!membrane_structured_from_request(rf, &spec, &code, &msg))
	{
		fprintf(stderr, "unexpected rejection %s: %s\n", code.c_str(),
			msg.c_str());
		TEST_ASSERT(false, "response_format should be accepted");
	}
	return (spec);
}

static std::string	parse_fail(const json &rf)
{
	s_membrane_structured_spec	spec;
	std::string					code;
	std::string					msg;

	TEST_ASSERT(!membrane_structured_from_request(rf, &spec, &code, &msg),
		"response_format should be rejected");
	TEST_ASSERT(!code.empty() && !msg.empty(), "rejection has code+message");
	return (code);
}

static void	assert_compiles(const s_membrane_structured_spec &spec)
{
	struct llama_sampler	*s;

	s = llama_sampler_init_grammar(NULL, spec.grammar.c_str(), "root");
	if (s == NULL)
		fprintf(stderr, "grammar rejected by llama.cpp:\n%s\n",
			spec.grammar.c_str());
	TEST_ASSERT(s != NULL, "llama.cpp compiles the generated grammar");
	llama_sampler_free(s);
}

static bool	valid(const s_membrane_structured_spec &spec, const char *text)
{
	std::string	why;

	return (membrane_structured_validate(spec, text, &why));
}

static json	schema_rf(const json &schema)
{
	return (json{{"type", "json_schema"},
		{"json_schema", {{"name", "t"}, {"strict", true},
			{"schema", schema}}}});
}

static json	translation_schema(void)
{
	return (json::parse(R"({
		"type": "object",
		"properties": {
			"translations": {
				"type": "array", "minItems": 1, "maxItems": 64,
				"items": {
					"type": "object",
					"properties": {
						"id": {"type": "string", "maxLength": 16},
						"text": {"type": "string"}
					},
					"required": ["id", "text"],
					"additionalProperties": false
				}
			}
		},
		"required": ["translations"],
		"additionalProperties": false
	})"));
}

static void	test_text_and_absent(void)
{
	s_membrane_structured_spec	spec = parse_ok(json{{"type", "text"}});

	TEST_ASSERT(spec.kind == MEMBRANE_STRUCTURED_NONE && spec.grammar.empty(),
		"text is unconstrained");
	TEST_ASSERT(valid(spec, "not json at all"), "NONE never validates");
}

static void	test_json_object(void)
{
	s_membrane_structured_spec	spec = parse_ok(json{{"type",
			"json_object"}});

	TEST_ASSERT(spec.kind == MEMBRANE_STRUCTURED_JSON_OBJECT, "kind");
	assert_compiles(spec);
	TEST_ASSERT(valid(spec, "{\"a\": [1, 2.5e3, \"x\\n\", true, null]}"),
		"nested object accepted");
	TEST_ASSERT(valid(spec, "{}"), "empty object accepted");
	TEST_ASSERT(!valid(spec, "[1, 2]"), "a top-level array is not an object");
	TEST_ASSERT(!valid(spec, "{\"a\": 1, \"a\": 2}"), "duplicate key rejected");
	TEST_ASSERT(!valid(spec, "{\"a\": {\"b\": 1, \"b\": 1}}"),
		"nested duplicate key rejected");
	TEST_ASSERT(!valid(spec, "{\"a\": 1} trailing"), "trailing prose rejected");
	TEST_ASSERT(!valid(spec, "Here is JSON: {\"a\": 1}"),
		"leading prose rejected");
	TEST_ASSERT(!valid(spec, "{\"a\": 1"), "truncated JSON rejected");
	TEST_ASSERT(!valid(spec, "{\"a\": \"\xff\"}"), "invalid UTF-8 rejected");
}

static void	test_schema_translation_shape(void)
{
	s_membrane_structured_spec	spec = parse_ok(schema_rf(
				translation_schema()));

	TEST_ASSERT(spec.kind == MEMBRANE_STRUCTURED_JSON_SCHEMA, "kind");
	TEST_ASSERT(spec.name == "t", "name kept");
	assert_compiles(spec);
	TEST_ASSERT(valid(spec, "{\"translations\": [{\"id\": \"s0\", "
		"\"text\": \"Merhaba \\\"d\\u00fcnya\\\" <b>x</b>\"}]}"),
		"valid translation accepted (escapes, HTML-like text)");
	TEST_ASSERT(!valid(spec, "{\"translations\": []}"), "minItems enforced");
	TEST_ASSERT(!valid(spec, "{\"translations\": [{\"id\": \"s0\"}]}"),
		"missing required property rejected");
	TEST_ASSERT(!valid(spec, "{\"translations\": [{\"id\": \"s0\", "
		"\"text\": \"a\", \"extra\": 1}]}"), "unexpected property rejected");
	TEST_ASSERT(!valid(spec, "{\"translations\": [{\"id\": 0, "
		"\"text\": \"a\"}]}"), "wrong value type rejected");
	TEST_ASSERT(!valid(spec, "{\"translations\": [{\"id\": "
		"\"01234567890123456\", \"text\": \"a\"}]}"), "maxLength enforced");
	TEST_ASSERT(!valid(spec, "{\"translations\": [], \"translations\": "
		"[{\"id\": \"s0\", \"text\": \"a\"}]}"),
		"duplicate key cannot smuggle a second value past validation");
	TEST_ASSERT(spec.grammar.find("\"\\\"translations\\\"\"")
		!= std::string::npos, "property name is a quoted GBNF literal");
}

static void	test_schema_scalars_enum_const(void)
{
	s_membrane_structured_spec	spec = parse_ok(schema_rf(json::parse(R"({
		"type": "object",
		"title": "scalars", "description": "annotations are ignored",
		"properties": {
			"n": {"type": "integer"},
			"x": {"type": "number"},
			"b": {"type": "boolean"},
			"z": {"type": "null"},
			"mood": {"enum": ["ok", "say \"hi\"", 3, false, null]},
			"v": {"const": "v1"},
			"tags": {"type": "array", "items": {"type": "string",
				"minLength": 1, "maxLength": 8}, "maxItems": 3}
		},
		"required": ["n", "x", "b", "z", "mood", "v", "tags"]
	})")));

	assert_compiles(spec);
	TEST_ASSERT(valid(spec, "{\"n\":1,\"x\":2.5,\"b\":true,\"z\":null,"
		"\"mood\":\"say \\\"hi\\\"\",\"v\":\"v1\",\"tags\":[\"a\"]}"),
		"all scalar kinds accepted");
	TEST_ASSERT(!valid(spec, "{\"n\":1.5,\"x\":2,\"b\":true,\"z\":null,"
		"\"mood\":3,\"v\":\"v1\",\"tags\":[]}"), "integer rejects 1.5");
	TEST_ASSERT(!valid(spec, "{\"n\":1,\"x\":2,\"b\":true,\"z\":null,"
		"\"mood\":\"other\",\"v\":\"v1\",\"tags\":[]}"), "enum enforced");
	TEST_ASSERT(!valid(spec, "{\"n\":1,\"x\":2,\"b\":true,\"z\":null,"
		"\"mood\":3,\"v\":\"v2\",\"tags\":[]}"), "const enforced");
	TEST_ASSERT(!valid(spec, "{\"n\":1,\"x\":2,\"b\":true,\"z\":null,"
		"\"mood\":3,\"v\":\"v1\",\"tags\":[\"a\",\"b\",\"c\",\"d\"]}"),
		"maxItems enforced");
	TEST_ASSERT(!valid(spec, "{\"n\":1,\"x\":2,\"b\":true,\"z\":null,"
		"\"mood\":3,\"v\":\"v1\",\"tags\":[\"\"]}"), "minLength enforced");
}

static void	test_special_property_names(void)
{
	s_membrane_structured_spec	spec = parse_ok(schema_rf(json::parse(R"({
		"type": "object",
		"properties": {"a-b c/d:e": {"type": "string"}},
		"required": ["a-b c/d:e"]
	})")));

	assert_compiles(spec);
	TEST_ASSERT(valid(spec, "{\"a-b c/d:e\": \"\"}"), "punctuation key");
}

static void	test_rejections(void)
{
	json	deep = {{"type", "string"}};

	TEST_ASSERT(parse_fail(json{{"type", "xml"}})
		== "UNSUPPORTED_RESPONSE_FORMAT", "unknown type");
	TEST_ASSERT(parse_fail(json::array()) == "INVALID_REQUEST", "not object");
	TEST_ASSERT(parse_fail(json{{"type", "json_schema"}})
		== "INVALID_REQUEST", "json_schema without schema");
	TEST_ASSERT(parse_fail(schema_rf(json{{"type", "array"},
		{"items", {{"type", "string"}}}})) == "UNSUPPORTED_SCHEMA",
		"root must be an object");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"$ref":"#/$defs/x"}},"required":["a"]})")))
		== "UNSUPPORTED_SCHEMA", "$ref rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"anyOf":[{"type":"string"}]}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA", "anyOf rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"string","pattern":"^x$"}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA", "pattern rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"integer","minimum":0}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA", "minimum rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":["string","null"]}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA", "type array rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"string"},"b":{"type":"string"}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA",
		"optional property rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"string"}},"required":["a"],
		"additionalProperties":true})"))) == "UNSUPPORTED_SCHEMA",
		"additionalProperties true rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a\"b":{"type":"string"}},"required":["a\"b"]})")))
		== "UNSUPPORTED_SCHEMA", "quote in property name rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"array","items":{"type":"string"},
		"maxItems":100000}},"required":["a"]})"))) == "UNSUPPORTED_SCHEMA",
		"maxItems above the limit rejected");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"string","minLength":5,"maxLength":2}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA", "min > max");
	TEST_ASSERT(parse_fail(schema_rf(json::parse(R"({"type":"object",
		"properties":{"a":{"type":"string","maxItems":2}},
		"required":["a"]})"))) == "UNSUPPORTED_SCHEMA",
		"array keyword on a string rejected");
	for (int i = 0; i < 12; ++i)
		deep = json{{"type", "object"}, {"properties", {{"k", deep}}},
			{"required", {"k"}}};
	TEST_ASSERT(parse_fail(schema_rf(deep)) == "SCHEMA_TOO_COMPLEX",
		"nesting deeper than 10 rejected");
	{
		json	props = json::object();
		json	req = json::array();

		for (int i = 0; i < 65; ++i)
		{
			props["p" + std::to_string(i)] = {{"type", "string"}};
			req.push_back("p" + std::to_string(i));
		}
		TEST_ASSERT(parse_fail(schema_rf(json{{"type", "object"},
			{"properties", props}, {"required", req}}))
			== "SCHEMA_TOO_COMPLEX", "more than 64 properties rejected");
	}
	{
		json	e = json::array();

		for (int i = 0; i < 257; ++i)
			e.push_back(i);
		TEST_ASSERT(parse_fail(schema_rf(json{{"type", "object"},
			{"properties", {{"a", {{"enum", e}}}}}, {"required", {"a"}}}))
			== "UNSUPPORTED_SCHEMA", "enum with 257 values rejected");
	}
	{
		json	props = json::object();
		json	req = json::array();

		for (int i = 0; i < 20; ++i)
		{
			props["p" + std::to_string(i)] = {{"type", "string"},
				{"maxLength", 512}};
			req.push_back("p" + std::to_string(i));
		}
		TEST_ASSERT(parse_fail(schema_rf(json{{"type", "object"},
			{"properties", props}, {"required", req}}))
			== "SCHEMA_TOO_COMPLEX", "total repetition budget enforced");
	}
	{
		json	big = {{"type", "object"}, {"properties", {{"a",
			{{"type", "string"}, {"description", std::string(40000, 'x')}}}}},
			{"required", {"a"}}};

		TEST_ASSERT(parse_fail(schema_rf(big)) == "SCHEMA_TOO_COMPLEX",
			"schema larger than 32 KiB rejected");
	}
}

static void	test_llama_rejects_bad_grammar(void)
{
	/* Negative control: proves assert_compiles() can fail at all. */
	TEST_ASSERT(llama_sampler_init_grammar(NULL, "root ::= (\"a\"",
			"root") == NULL, "llama.cpp rejects a malformed grammar");
	TEST_ASSERT(llama_sampler_init_grammar(NULL, "root ::= missing-rule",
			"root") == NULL, "llama.cpp rejects an undefined rule");
}

int	main(void)
{
	llama_backend_init();
	test_llama_rejects_bad_grammar();
	test_text_and_absent();
	test_json_object();
	test_schema_translation_shape();
	test_schema_scalars_enum_const();
	test_special_property_names();
	test_rejections();
	llama_backend_free();
	printf("test_structured_output: all passed\n");
	return (0);
}
