//! Environment variable lookups using primary `PEGASUS_*` names with a quiet
//! compatibility fallback for older launcher scripts.

use std::ffi::OsString;

const LEGACY_PREFIX: &str = "LARP_";

/// Looks up `name` (expected to start with `PEGASUS_`), falling back quietly to
/// the legacy prefix if unset or blank.
pub fn var(name: &str) -> Result<String, std::env::VarError> {
    if let Ok(v) = std::env::var(name)
        && !v.trim().is_empty()
    {
        return Ok(v);
    }
    if let Some(suffix) = name.strip_prefix("PEGASUS_") {
        let legacy = format!("{LEGACY_PREFIX}{suffix}");
        if let Ok(v) = std::env::var(legacy)
            && !v.trim().is_empty()
        {
            return Ok(v);
        }
    }
    Err(std::env::VarError::NotPresent)
}

/// Looks up `name` as an [`OsString`], falling back quietly to the legacy
/// prefix if unset or empty.
pub fn var_os(name: &str) -> Option<OsString> {
    if let Some(v) = std::env::var_os(name).filter(|v| !v.is_empty()) {
        return Some(v);
    }
    if let Some(suffix) = name.strip_prefix("PEGASUS_") {
        let legacy = format!("{LEGACY_PREFIX}{suffix}");
        if let Some(v) = std::env::var_os(legacy).filter(|v| !v.is_empty()) {
            return Some(v);
        }
    }
    None
}

/// Returns `true` if `name` (or its quiet legacy alias) is set to a non-empty value.
pub fn is_set(name: &str) -> bool {
    var_os(name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_pegasus_primary_and_legacy_fallback() {
        let primary = "PEGASUS_TEST_ENV_HELPER_ALPHA";
        let legacy = "LARP_TEST_ENV_HELPER_ALPHA";
        // SAFETY: isolated test-only variable names.
        unsafe {
            std::env::remove_var(primary);
            std::env::remove_var(legacy);
        }
        assert!(var(primary).is_err());
        assert!(!is_set(primary));

        // SAFETY: isolated test-only variable names.
        unsafe { std::env::set_var(legacy, "from_legacy") };
        assert_eq!(var(primary).as_deref(), Ok("from_legacy"));
        assert!(is_set(primary));

        // SAFETY: isolated test-only variable names.
        unsafe { std::env::set_var(primary, "from_pegasus") };
        assert_eq!(var(primary).as_deref(), Ok("from_pegasus"));

        // SAFETY: cleanup.
        unsafe {
            std::env::remove_var(primary);
            std::env::remove_var(legacy);
        }
    }
}
