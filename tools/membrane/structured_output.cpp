#include "structured_output.h"

#include <set>
#include <vector>

/*
 * See structured_output.h for the supported subset and limits. GBNF
 * here follows llama.cpp's grammar parser (llama-grammar.cpp): rule
 * names are [A-Za-z0-9-]+, literals are "..." with \\ \" \xHH escapes,
 * {m,n} repetitions are expanded by the parser itself (which is why the
 * total repetition budget below is bounded).
 */

using json = nlohmann::json;

namespace
{

const size_t	k_max_schema_bytes = 32 * 1024;
const int		k_max_depth = 10;
const int		k_max_nodes = 256;
const int		k_max_properties = 64;
const size_t	k_max_key_bytes = 128;
const int		k_max_enum = 256;
const int		k_max_items = 256;
const int		k_max_string_len = 512;
const long		k_max_repetition_budget = 4096;
const size_t	k_max_grammar_bytes = 64 * 1024;
const int		k_generic_depth = 12;

/* Rules shared by every grammar this file emits. ws is bounded so the
 * model cannot loop on whitespace; it is never placed next to another
 * ws (adjacent bounded-optional rules multiply grammar stacks). */
const char		*k_common_rules =
	"ws ::= [ \\t\\n]{0,32}\n"
	"char ::= [^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
	"string ::= \"\\\"\" char* \"\\\"\"\n"
	"int-part ::= \"-\"? (\"0\" | [1-9] [0-9]{0,15})\n"
	"integer ::= int-part\n"
	"number ::= int-part (\".\" [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})?\n"
	"boolean ::= \"true\" | \"false\"\n"
	"null ::= \"null\"\n";

/* A GBNF string literal whose content is exactly `raw`. */
std::string	gbnf_literal(const std::string &raw)
{
	std::string	out = "\"";
	char		buf[8];

	for (unsigned char c : raw)
	{
		if (c == '"' || c == '\\')
		{
			out += '\\';
			out += (char)c;
		}
		else if (c < 0x20 || c == 0x7F)
		{
			snprintf(buf, sizeof(buf), "\\x%02X", c);
			out += buf;
		}
		else
			out += (char)c;
	}
	out += "\"";
	return (out);
}

struct	s_builder
{
	std::string	rules;
	int			nodes = 0;
	long		repetition = 0;
	std::string	code;
	std::string	message;

	bool	fail(const std::string &c, const std::string &m)
	{
		code = c;
		message = m;
		return (false);
	}
};

bool	is_allowed_key_name(const std::string &k)
{
	if (k.empty() || k.size() > k_max_key_bytes)
		return (false);
	for (unsigned char c : k)
		if (c < 0x20 || c >= 0x7F || c == '"' || c == '\\')
			return (false);
	return (true);
}

bool	read_bound(const json &node, const char *key, int max_allowed,
			int *out, s_builder *b, const std::string &path)
{
	if (!node.contains(key))
		return (true);
	if (!node[key].is_number_integer() || node[key].get<long long>() < 0
		|| node[key].get<long long>() > max_allowed)
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": \"" + key
				+ "\" must be an integer from 0 to "
				+ std::to_string(max_allowed)));
	*out = node[key].get<int>();
	return (true);
}

/* {lo,hi} suffix; hi < 0 means unbounded. */
std::string	rep(int lo, int hi)
{
	if (hi < 0)
		return ("{" + std::to_string(lo) + ",}");
	return ("{" + std::to_string(lo) + "," + std::to_string(hi) + "}");
}

bool	emit_node(const json &node, int depth, const std::string &path,
			s_builder *b, std::string *rule_name);

bool	emit_literal_alternatives(const json &values, const std::string &name,
			s_builder *b, const std::string &path)
{
	std::string	alt;

	if (!values.is_array() || values.empty()
		|| (int)values.size() > k_max_enum)
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": \"enum\" must be "
				"an array of 1 to " + std::to_string(k_max_enum) + " values"));
	for (const auto &v : values)
	{
		if (v.is_object() || v.is_array())
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": enum/const "
					"values must be strings, numbers, booleans or null"));
		if (!alt.empty())
			alt += " | ";
		alt += gbnf_literal(v.dump());
	}
	b->rules += name + " ::= " + alt + "\n";
	return (true);
}

bool	emit_node(const json &node, int depth, const std::string &path,
			s_builder *b, std::string *rule_name)
{
	static const std::set<std::string>	annotations = {"title",
		"description", "$schema", "$comment"};
	static const std::set<std::string>	known = {"type", "properties",
		"required", "additionalProperties", "items", "minItems", "maxItems",
		"minLength", "maxLength", "enum", "const"};
	std::string	name;
	std::string	type;

	if (!node.is_object())
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": a schema must be "
				"a JSON object"));
	if (depth > k_max_depth)
		return (b->fail("SCHEMA_TOO_COMPLEX", path + ": nesting deeper "
				"than " + std::to_string(k_max_depth) + " levels"));
	if (++b->nodes > k_max_nodes)
		return (b->fail("SCHEMA_TOO_COMPLEX", "more than "
				+ std::to_string(k_max_nodes) + " schema nodes"));
	for (auto it = node.begin(); it != node.end(); ++it)
		if (!known.count(it.key()) && !annotations.count(it.key()))
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": keyword \""
					+ it.key() + "\" is not supported (see "
					"docs/structured-output.md)"));
	name = "n" + std::to_string(b->nodes);
	*rule_name = name;
	if (node.contains("const"))
		return (emit_literal_alternatives(json::array({node["const"]}), name,
				b, path));
	if (node.contains("enum"))
		return (emit_literal_alternatives(node["enum"], name, b, path));
	if (!node.contains("type") || !node["type"].is_string())
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": \"type\" must be "
				"a single string (or use enum/const)"));
	type = node["type"].get<std::string>();
	if (type != "object" && (node.contains("properties")
			|| node.contains("required")
			|| node.contains("additionalProperties")))
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": object keywords "
				"on a non-object type"));
	if (type != "array" && (node.contains("items")
			|| node.contains("minItems") || node.contains("maxItems")))
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": array keywords "
				"on a non-array type"));
	if (type != "string" && (node.contains("minLength")
			|| node.contains("maxLength")))
		return (b->fail("UNSUPPORTED_SCHEMA", path + ": string keywords "
				"on a non-string type"));
	if (type == "integer" || type == "number" || type == "boolean"
		|| type == "null")
	{
		b->rules += name + " ::= " + type + "\n";
		return (true);
	}
	if (type == "string")
	{
		int	lo = 0;
		int	hi = -1;

		if (!read_bound(node, "minLength", k_max_string_len, &lo, b, path)
			|| !read_bound(node, "maxLength", k_max_string_len, &hi, b, path))
			return (false);
		if (hi >= 0 && lo > hi)
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": minLength > "
					"maxLength"));
		if (lo == 0 && hi < 0)
		{
			b->rules += name + " ::= string\n";
			return (true);
		}
		b->repetition += hi >= 0 ? hi : lo;
		if (b->repetition > k_max_repetition_budget)
			return (b->fail("SCHEMA_TOO_COMPLEX", "length/item bounds "
					"exceed the grammar budget"));
		b->rules += name + " ::= \"\\\"\" char" + rep(lo, hi) + " \"\\\"\"\n";
		return (true);
	}
	if (type == "array")
	{
		int			lo = 0;
		int			hi = -1;
		std::string	item;

		if (!node.contains("items"))
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": arrays need "
					"\"items\""));
		if (!read_bound(node, "minItems", k_max_items, &lo, b, path)
			|| !read_bound(node, "maxItems", k_max_items, &hi, b, path))
			return (false);
		if (hi >= 0 && lo > hi)
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": minItems > "
					"maxItems"));
		b->repetition += hi >= 0 ? hi : lo;
		if (b->repetition > k_max_repetition_budget)
			return (b->fail("SCHEMA_TOO_COMPLEX", "length/item bounds "
					"exceed the grammar budget"));
		if (!emit_node(node["items"], depth + 1, path + ".items", b, &item))
			return (false);
		if (hi == 0)
			b->rules += name + " ::= \"[\" ws \"]\"\n";
		else if (lo == 0)
			b->rules += name + " ::= \"[\" ws (" + item + " ws (\",\" ws "
				+ item + " ws)" + rep(0, hi < 0 ? -1 : hi - 1) + ")? \"]\"\n";
		else
			b->rules += name + " ::= \"[\" ws " + item + " ws (\",\" ws "
				+ item + " ws)" + rep(lo - 1, hi < 0 ? -1 : hi - 1)
				+ " \"]\"\n";
		return (true);
	}
	if (type == "object")
	{
		std::set<std::string>		required;
		std::vector<std::string>	parts;
		std::string					body;

		if (node.contains("additionalProperties")
			&& !(node["additionalProperties"].is_boolean()
				&& !node["additionalProperties"].get<bool>()))
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": "
					"additionalProperties must be false or absent"));
		if (node.contains("required"))
		{
			if (!node["required"].is_array())
				return (b->fail("UNSUPPORTED_SCHEMA", path + ": "
						"\"required\" must be an array of names"));
			for (const auto &r : node["required"])
			{
				if (!r.is_string() || !required.insert(r.get<std::string>())
						.second)
					return (b->fail("UNSUPPORTED_SCHEMA", path + ": "
							"\"required\" must list distinct names"));
			}
		}
		if (node.contains("properties") && !node["properties"].is_object())
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": \"properties\" "
					"must be an object"));
		const json	props = node.value("properties", json::object());

		if ((int)props.size() > k_max_properties)
			return (b->fail("SCHEMA_TOO_COMPLEX", path + ": more than "
					+ std::to_string(k_max_properties) + " properties"));
		if (required.size() != props.size())
			return (b->fail("UNSUPPORTED_SCHEMA", path + ": every property "
					"must be listed in \"required\" (optional properties "
					"are not supported)"));
		/* nlohmann::json orders object keys alphabetically, so the
		 * declared order is recovered from "required" when it names
		 * every property; the emitted order is then the required
		 * order, which the response must follow. */
		const json	req_list = node.value("required", json::array());

		for (const auto &r : req_list)
		{
			const std::string	key = r.get<std::string>();
			std::string			child;

			if (!props.contains(key))
				return (b->fail("UNSUPPORTED_SCHEMA", path + ": \"required\" "
						"names \"" + key + "\" which is not in properties"));
			if (!is_allowed_key_name(key))
				return (b->fail("UNSUPPORTED_SCHEMA", path + ": property "
						"names must be 1-128 printable ASCII characters "
						"without '\"' or '\\'"));
			if (!emit_node(props[key], depth + 1, path + "." + key, b,
					&child))
				return (false);
			parts.push_back(gbnf_literal("\"" + key + "\"") + " ws \":\" ws "
				+ child);
		}
		body = "\"{\" ws";
		for (size_t i = 0; i < parts.size(); ++i)
			body += (i == 0 ? " " : " \",\" ws ") + parts[i] + " ws";
		body += " \"}\"";
		b->rules += name + " ::= " + body + "\n";
		return (true);
	}
	return (b->fail("UNSUPPORTED_SCHEMA", path + ": type \"" + type
			+ "\" is not supported"));
}

std::string	generic_object_grammar(void)
{
	std::string	g = "root ::= obj-0\n";

	for (int d = 0; d < k_generic_depth; ++d)
	{
		std::string	n = std::to_string(d);
		std::string	c = std::to_string(d + 1);

		g += "obj-" + n + " ::= \"{\" ws (member-" + n + " ws (\",\" ws "
			"member-" + n + " ws)*)? \"}\"\n";
		g += "member-" + n + " ::= string ws \":\" ws value-" + c + "\n";
		g += "arr-" + n + " ::= \"[\" ws (value-" + c + " ws (\",\" ws "
			"value-" + c + " ws)*)? \"]\"\n";
		g += "value-" + n + " ::= obj-" + n + " | arr-" + n
			+ " | string | number | boolean | null\n";
	}
	g += "value-" + std::to_string(k_generic_depth)
		+ " ::= string | number | boolean | null\n";
	return (g + k_common_rules);
}

/* ---------------- validation ---------------- */

size_t	utf8_code_points(const std::string &s)
{
	size_t	n = 0;

	for (unsigned char c : s)
		if ((c & 0xC0) != 0x80)
			++n;
	return (n);
}

bool	check_value(const json &v, const json &schema, std::string *reason,
			const std::string &path)
{
	if (schema.contains("const"))
	{
		if (v != schema["const"])
			return (*reason = path + ": does not equal const", false);
		return (true);
	}
	if (schema.contains("enum"))
	{
		for (const auto &e : schema["enum"])
			if (v == e)
				return (true);
		return (*reason = path + ": not one of the enum values", false);
	}
	const std::string	type = schema["type"].get<std::string>();

	if (type == "null")
		return (v.is_null() ? true : (*reason = path + ": expected null",
				false));
	if (type == "boolean")
		return (v.is_boolean() ? true : (*reason = path
				+ ": expected a boolean", false));
	if (type == "integer")
		return (v.is_number_integer() ? true : (*reason = path
				+ ": expected an integer", false));
	if (type == "number")
		return (v.is_number() ? true : (*reason = path + ": expected a number",
				false));
	if (type == "string")
	{
		size_t	n;

		if (!v.is_string())
			return (*reason = path + ": expected a string", false);
		n = utf8_code_points(v.get<std::string>());
		if (schema.contains("minLength")
			&& n < schema["minLength"].get<size_t>())
			return (*reason = path + ": string shorter than minLength", false);
		if (schema.contains("maxLength")
			&& n > schema["maxLength"].get<size_t>())
			return (*reason = path + ": string longer than maxLength", false);
		return (true);
	}
	if (type == "array")
	{
		if (!v.is_array())
			return (*reason = path + ": expected an array", false);
		if (schema.contains("minItems")
			&& v.size() < schema["minItems"].get<size_t>())
			return (*reason = path + ": fewer items than minItems", false);
		if (schema.contains("maxItems")
			&& v.size() > schema["maxItems"].get<size_t>())
			return (*reason = path + ": more items than maxItems", false);
		for (size_t i = 0; i < v.size(); ++i)
			if (!check_value(v[i], schema["items"], reason,
					path + "[" + std::to_string(i) + "]"))
				return (false);
		return (true);
	}
	/* object */
	const json	props = schema.value("properties", json::object());

	if (!v.is_object())
		return (*reason = path + ": expected an object", false);
	if (v.size() != props.size())
		return (*reason = path + ": wrong set of properties", false);
	for (auto it = props.begin(); it != props.end(); ++it)
	{
		if (!v.contains(it.key()))
			return (*reason = path + ": missing property \"" + it.key()
				+ "\"", false);
		if (!check_value(v[it.key()], it.value(), reason,
				path + "." + it.key()))
			return (false);
	}
	return (true);
}

}	/* namespace */

bool	membrane_structured_from_request(const json &rf,
			s_membrane_structured_spec *out, std::string *code,
			std::string *message)
{
	std::string	type;

	*out = s_membrane_structured_spec();
	if (!rf.is_object() || !rf.contains("type") || !rf["type"].is_string())
		return (*code = "INVALID_REQUEST", *message = "response_format must "
			"be an object with a string \"type\"", false);
	type = rf["type"].get<std::string>();
	if (type == "text")
		return (true);
	if (type == "json_object")
	{
		out->kind = MEMBRANE_STRUCTURED_JSON_OBJECT;
		out->grammar = generic_object_grammar();
		return (true);
	}
	if (type != "json_schema")
		return (*code = "UNSUPPORTED_RESPONSE_FORMAT", *message = "response_"
			"format type '" + type + "' is not supported (use text, "
			"json_object or json_schema)", false);
	if (!rf.contains("json_schema") || !rf["json_schema"].is_object()
		|| !rf["json_schema"].contains("schema")
		|| !rf["json_schema"]["schema"].is_object())
		return (*code = "INVALID_REQUEST", *message = "json_schema "
			"response_format needs {\"json_schema\": {\"name\": ..., "
			"\"schema\": {...}}}", false);
	const json	&wrap = rf["json_schema"];
	const json	&schema = wrap["schema"];
	s_builder	b;
	std::string	root;

	if (wrap.contains("strict") && !wrap["strict"].is_boolean())
		return (*code = "INVALID_REQUEST", *message = "json_schema.strict "
			"must be a boolean", false);
	if (schema.dump().size() > k_max_schema_bytes)
		return (*code = "SCHEMA_TOO_COMPLEX", *message = "schema is larger "
			"than 32 KiB", false);
	if (!schema.contains("type") || schema["type"] != "object")
		return (*code = "UNSUPPORTED_SCHEMA", *message = "the root schema "
			"must have \"type\": \"object\"", false);
	if (!emit_node(schema, 0, "$", &b, &root))
		return (*code = b.code, *message = b.message, false);
	out->kind = MEMBRANE_STRUCTURED_JSON_SCHEMA;
	out->schema = schema;
	if (wrap.contains("name") && wrap["name"].is_string())
		out->name = wrap["name"].get<std::string>();
	out->grammar = "root ::= " + root + "\n" + b.rules + k_common_rules;
	if (out->grammar.size() > k_max_grammar_bytes)
		return (*code = "SCHEMA_TOO_COMPLEX", *message = "the schema "
			"produces a grammar larger than 64 KiB", false);
	return (true);
}

bool	membrane_structured_validate(const s_membrane_structured_spec &spec,
			const std::string &text, std::string *reason)
{
	std::vector<std::set<std::string>>	keys;
	bool								duplicate = false;
	json								value;

	if (spec.kind == MEMBRANE_STRUCTURED_NONE)
		return (true);
	json::parser_callback_t	cb = [&](int, json::parse_event_t ev,
			json &parsed) -> bool
	{
		if (ev == json::parse_event_t::object_start)
			keys.emplace_back();
		else if (ev == json::parse_event_t::object_end && !keys.empty())
			keys.pop_back();
		else if (ev == json::parse_event_t::key && !keys.empty()
			&& !keys.back().insert(parsed.get<std::string>()).second)
			duplicate = true;
		return (true);
	};
	value = json::parse(text, cb, false);
	if (value.is_discarded())
		return (*reason = "output is not a single valid JSON value", false);
	if (duplicate)
		return (*reason = "output contains a duplicate object key", false);
	if (!value.is_object())
		return (*reason = "output is not a JSON object", false);
	if (spec.kind == MEMBRANE_STRUCTURED_JSON_SCHEMA)
		return (check_value(value, spec.schema, reason, "$"));
	return (true);
}
