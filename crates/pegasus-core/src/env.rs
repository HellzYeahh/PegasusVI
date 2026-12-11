//! Environment variable lookup helpers for `PEGASUS_*` runtime settings.

use std::ffi::OsString;

/// Looks up `name` in the process environment, treating blank/whitespace-only
/// values as unset (`VarError::NotPresent`).
pub fn var(name: &str) -> Result<String, std::env::VarError> {
    match std::env::var(name) {
        Ok(value) if !value.trim().is_empty() => Ok(value),
        Ok(_) => Err(std::env::VarError::NotPresent),
        Err(err) => Err(err),
    }
}

/// Looks up `name` as an [`OsString`], returning `None` when unset or empty.
pub fn var_os(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|val| !val.is_empty())
}

/// Returns `true` if `name` is present and non-empty in the environment.
pub fn is_set(name: &str) -> bool {
    var_os(name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_non_empty_pegasus_env_vars() {
        let key = "PEGASUS_TEST_ENV_LOOKUP_KEY";
        // SAFETY: isolated test-only variable name.
        unsafe { std::env::remove_var(key) };
        assert!(var(key).is_err());
        assert!(!is_set(key));

        // SAFETY: isolated test-only variable name.
        unsafe { std::env::set_var(key, "   ") };
        assert!(var(key).is_err());

        // SAFETY: isolated test-only variable name.
        unsafe { std::env::set_var(key, "active_value") };
        assert_eq!(var(key).as_deref(), Ok("active_value"));
        assert!(is_set(key));

        // SAFETY: cleanup.
        unsafe { std::env::remove_var(key) };
    }
}
