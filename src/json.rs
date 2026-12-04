//! Shared JSON representation for API payloads and checkpoint metadata.

pub(crate) use serde_json::Value as Json;

pub(crate) fn parse(input: &str) -> Result<Json, serde_json::Error> {
    // Keep serde_json's built-in recursion limit. Duplicate keys use the
    // last value, while preserve_order keeps the first key's position.
    serde_json::from_str(input)
}

pub(crate) fn object(entries: impl IntoIterator<Item = (String, Json)>) -> Json {
    Json::Object(entries.into_iter().collect())
}

pub(crate) fn as_usize(value: &Json) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_rejects_excessive_nesting() {
        let input = format!("{}null{}", "[".repeat(256), "]".repeat(256));
        assert!(parse(&input).is_err());
    }

    #[test]
    fn parser_enforces_json_number_and_string_syntax() {
        for input in [
            "01",
            "1.",
            "1e9999",
            "true false",
            "\"a\nb\"",
            r#""\uD800""#,
        ] {
            assert!(parse(input).is_err(), "accepted {input:?}");
        }
        assert_eq!(parse("\"a\\nb\"").unwrap(), Json::from("a\nb"));
    }

    #[test]
    fn integers_retain_precision_and_metadata_requires_unsigned_integers() {
        let max = parse("18446744073709551615").unwrap();
        assert_eq!(max.as_u64(), Some(u64::MAX));
        assert_eq!(max.to_string(), "18446744073709551615");
        for input in ["true", "-1", "1.5", "1.0"] {
            assert_eq!(as_usize(&parse(input).unwrap()), None);
        }
        assert_eq!(as_usize(&parse("10").unwrap()), Some(10));
    }

    #[test]
    fn duplicate_keys_take_last_value_without_reordering() {
        let parsed = parse(r#"{"z":1,"a":{"b":2,"b":3},"z":4}"#).unwrap();
        assert_eq!(parsed.to_string(), r#"{"z":4,"a":{"b":3}}"#);
    }

    #[test]
    fn non_finite_numbers_serialize_as_null() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(Json::from(value), Json::Null);
        }
    }
}
