//! Streaming SHA-256 hashing via Windows CNG (`bcrypt.dll`) with zero external crypto crates.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
use windows::Win32::Security::Cryptography::{
    BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE, BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS,
    BCRYPT_SHA256_ALGORITHM, BCryptCloseAlgorithmProvider, BCryptCreateHash, BCryptDestroyHash,
    BCryptFinishHash, BCryptHashData, BCryptOpenAlgorithmProvider,
};

struct AlgGuard(BCRYPT_ALG_HANDLE);
impl Drop for AlgGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: Handle opened by `BCryptOpenAlgorithmProvider`.
            let _ = unsafe { BCryptCloseAlgorithmProvider(self.0, 0) };
        }
    }
}

struct HashGuard(BCRYPT_HASH_HANDLE);
impl Drop for HashGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: Handle created by `BCryptCreateHash`.
            let _ = unsafe { BCryptDestroyHash(self.0) };
        }
    }
}

/// Streaming Windows CNG SHA-256 hasher.
pub struct Sha256Hasher {
    _alg: AlgGuard,
    hash: HashGuard,
}

impl Sha256Hasher {
    pub fn new() -> Result<Self> {
        let mut alg = BCRYPT_ALG_HANDLE::default();
        // SAFETY: `BCRYPT_SHA256_ALGORITHM` is a static valid wide string.
        let st = unsafe {
            BCryptOpenAlgorithmProvider(
                &mut alg,
                BCRYPT_SHA256_ALGORITHM,
                None,
                BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS(0),
            )
        };
        if st.is_err() {
            bail!("BCryptOpenAlgorithmProvider(SHA256) failed: 0x{:08x}", st.0);
        }
        let alg_guard = AlgGuard(alg);

        let mut hash = BCRYPT_HASH_HANDLE::default();
        // SAFETY: `alg` is a valid SHA-256 provider; `None` lets CNG allocate the hash object.
        let st = unsafe { BCryptCreateHash(alg_guard.0, &mut hash, None, None, 0) };
        if st.is_err() {
            bail!("BCryptCreateHash(SHA256) failed: 0x{:08x}", st.0);
        }
        Ok(Self {
            _alg: alg_guard,
            hash: HashGuard(hash),
        })
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.hash.0` is a live CNG hash handle; `chunk` is readable for the call.
        let st = unsafe { BCryptHashData(self.hash.0, chunk, 0) };
        if st.is_err() {
            bail!("BCryptHashData failed: 0x{:08x}", st.0);
        }
        Ok(())
    }

    pub fn finalize_hex(self) -> Result<String> {
        let mut digest = [0u8; 32];
        // SAFETY: `self.hash.0` is valid and `digest` is 32 bytes (SHA-256 length).
        let st = unsafe { BCryptFinishHash(self.hash.0, &mut digest, 0) };
        if st.is_err() {
            bail!("BCryptFinishHash failed: 0x{:08x}", st.0);
        }
        Ok(encode_hex_lower(&digest))
    }
}

pub fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Computes lowercase hex SHA-256 of an in-memory byte slice.
#[cfg(test)]
pub fn sha256_bytes(data: &[u8]) -> Result<String> {
    let mut h = Sha256Hasher::new()?;
    h.update(data)?;
    h.finalize_hex()
}

/// Computes lowercase hex SHA-256 of a file using streaming 64 KiB reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = Sha256Hasher::new()?;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n])?;
    }
    h.finalize_hex()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_bytes(b"").unwrap(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc").unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"PegasusVI v2.5.0").unwrap(),
            sha256_bytes(b"PegasusVI v2.5.0").unwrap()
        );
    }

    #[test]
    fn sha256_file_matches_bytes() {
        let dir = std::env::temp_dir().join("pegasus_launcher_sha256_test");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("sample.bin");
        let payload = vec![0x5Au8; 100_000];
        std::fs::write(&p, &payload).unwrap();
        assert_eq!(sha256_file(&p).unwrap(), sha256_bytes(&payload).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
