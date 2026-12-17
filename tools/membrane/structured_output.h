#ifndef MEMBRANE_STRUCTURED_OUTPUT_H
# define MEMBRANE_STRUCTURED_OUTPUT_H

# include <string>

# include <nlohmann/json.hpp>

/*
 * v1.3 (Milestone N1): generic grammar-constrained JSON output for
 * POST /v1/chat/completions "response_format".
 *
 *   {"type":"text"}          no constraint (the default)
 *   {"type":"json_object"}   any JSON object (nesting depth <= 12)
 *   {"type":"json_schema","json_schema":{"name":..,"schema":{..}}}
 *                            a documented JSON Schema SUBSET (below)
 *
 * Enforcement is two independent steps, both mandatory:
 *   1. a GBNF grammar built here is handed to llama.cpp's grammar
 *      sampler, so tokens outside the grammar are never selected;
 *   2. the finished text is re-parsed and re-checked against the same
 *      request (membrane_structured_validate) before it is returned.
 * Nothing here asks the model to "please return JSON".
 *
 * Supported schema subset (anything else is rejected with 400):
 *   type: "object" | "array" | "string" | "integer" | "number" |
 *         "boolean" | "null"   (a single string, not an array)
 *   object: "properties" (1..64 names, printable ASCII without '"' or
 *           '\\', at most 128 bytes each), "required" (must list every
 *           property -- the same rule as OpenAI strict mode),
 *           "additionalProperties" (absent or false). The output lists
 *           the properties in the order "required" names them.
 *   array:  "items" (required), "minItems", "maxItems" (<= 256)
 *   string: "minLength", "maxLength" (<= 512 characters)
 *   enum (1..256 scalar values) and const, on any node
 *   annotations accepted and ignored: title, description, $schema,
 *   $comment
 * Rejected on purpose: $ref/$defs, anyOf/oneOf/allOf/not, pattern,
 * format, minimum/maximum, type arrays, patternProperties, optional
 * properties, and any unknown keyword.
 *
 * Limits: schema text <= 32 KiB, nesting depth <= 10, <= 256 schema
 * nodes, generated grammar <= 64 KiB. Whitespace between tokens is
 * bounded (at most 32 characters per gap) so a model cannot stall in
 * whitespace.
 */

enum	e_membrane_structured_kind
{
	MEMBRANE_STRUCTURED_NONE = 0,
	MEMBRANE_STRUCTURED_JSON_OBJECT,
	MEMBRANE_STRUCTURED_JSON_SCHEMA,
};

struct	s_membrane_structured_spec
{
	e_membrane_structured_kind	kind = MEMBRANE_STRUCTURED_NONE;
	std::string					name;		/* json_schema.name, if any */
	nlohmann::json				schema;		/* JSON_SCHEMA only */
	std::string					grammar;	/* GBNF, root rule "root" */
};

/* Parses a request's "response_format" value. On failure returns false
 * and fills *code (e.g. "UNSUPPORTED_SCHEMA") and *message. A missing
 * field is the caller's business (kind stays NONE). */
bool	membrane_structured_from_request(const nlohmann::json &response_format,
			s_membrane_structured_spec *out, std::string *code,
			std::string *message);

/* Independent post-generation check of a COMPLETE output (the caller
 * must not call it for a truncated generation). Strict parse: the text
 * must be exactly one JSON value, an object for both modes, with no
 * duplicate keys anywhere, and (JSON_SCHEMA) must satisfy the schema
 * subset. Returns false with a short reason that never echoes the
 * output itself. */
bool	membrane_structured_validate(const s_membrane_structured_spec &spec,
			const std::string &text, std::string *reason);

#endif
