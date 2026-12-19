use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::{Generation, RouteMutation, RouterError};

/// Persistence boundaries at which tests can deterministically inject faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistenceFaultPoint {
    BeforeWalSync,
    AfterWalAppend,
    AfterSnapshotTempWrite,
    AfterSnapshotRenameBeforeAck,
}

/// Optional callback invoked at each [`PersistenceFaultPoint`].
pub type PersistenceFaultHook =
    Arc<dyn Fn(PersistenceFaultPoint) -> Result<(), RouterError> + Send + Sync>;

const HEADER_LEN: usize = 8;
const CRC32_TABLE: [u32; 256] = make_crc32_table();

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Computes the IEEE 802.3 CRC32 checksum of `bytes`.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

/// Returns the WAL path (`<state_path>.wal`), preserving the full filename (e.g. `routes.json.wal`).
pub fn wal_path_for(state_path: &Path) -> PathBuf {
    let mut os = state_path.as_os_str().to_os_string();
    os.push(".wal");
    PathBuf::from(os)
}

/// Append-only CRC32-framed write-ahead log for [`RouteMutation`] records.
///
/// Each frame has the layout `[len: u32 LE][crc32: u32 LE][payload_json]`.
pub struct RouteWal {
    path: PathBuf,
    file: Mutex<File>,
}

impl RouteWal {
    /// Opens or creates a WAL file at `path`, creating parent directories if needed.
    pub fn open(path: PathBuf) -> Result<Self, RouterError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        Ok(Self {
            path,
            file: Mutex::new(file),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the current on-disk size of the WAL file in bytes.
    pub fn len_bytes(&self) -> u64 {
        std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }

    /// Appends a single CRC32-framed JSON mutation and flushes data via `sync_data()`.
    ///
    /// Returns the total frame size written in bytes (header + payload).
    pub fn append_and_sync(&self, mutation: &RouteMutation) -> Result<usize, RouterError> {
        self.append_and_sync_with_hook(mutation, None)
    }

    /// Appends a single CRC32-framed JSON mutation, invoking `fault_hook` (if provided) at
    /// [`PersistenceFaultPoint::BeforeWalSync`] before calling `sync_data()`.
    ///
    /// Returns the total frame size written in bytes (header + payload).
    pub fn append_and_sync_with_hook(
        &self,
        mutation: &RouteMutation,
        fault_hook: Option<&PersistenceFaultHook>,
    ) -> Result<usize, RouterError> {
        let payload =
            serde_json::to_vec(mutation).map_err(|e| RouterError::InvalidState(e.to_string()))?;
        let len = u32::try_from(payload.len())
            .map_err(|_| RouterError::InvalidState("WAL mutation frame exceeds u32::MAX".into()))?;
        let checksum = crc32(&payload);

        let mut frame = Vec::with_capacity(HEADER_LEN + payload.len());
        frame.extend_from_slice(&len.to_le_bytes());
        frame.extend_from_slice(&checksum.to_le_bytes());
        frame.extend_from_slice(&payload);

        let mut file = self.file.lock().map_err(|_| RouterError::CachePoisoned)?;
        let start_offset = file.seek(SeekFrom::End(0))?;
        if let Err(err) = file.write_all(&frame) {
            rollback_wal_write(&mut file, start_offset);
            return Err(err.into());
        }
        if let Some(hook) = fault_hook {
            // Release the file lock across BeforeWalSync so fault-injection hooks can inspect/modify
            // the WAL file without deadlocking; hook errors return before sync_data() as injected.
            drop(file);
            hook(PersistenceFaultPoint::BeforeWalSync)?;
            file = self.file.lock().map_err(|_| RouterError::CachePoisoned)?;
        }
        if let Err(err) = file.sync_data() {
            rollback_wal_write(&mut file, start_offset);
            return Err(err.into());
        }
        Ok(frame.len())
    }

    /// Replays all valid frames from the WAL in append order.
    ///
    /// A torn trailing header, torn trailing payload, zero-length trailing frame, or tail CRC32
    /// mismatch at EOF is ignored and truncated back to the last valid frame boundary (with
    /// `sync_data()`) so subsequent appends cannot turn a torn tail into mid-file corruption.
    /// Mid-file corruption (where bytes remain after a bad CRC32 or zero-length frame) fails with
    /// [`RouterError::InvalidState`] without truncating.
    pub fn replay(&self) -> Result<Vec<RouteMutation>, RouterError> {
        let mut file = self.file.lock().map_err(|_| RouterError::CachePoisoned)?;
        file.seek(SeekFrom::Start(0))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;

        let mut mutations = Vec::new();
        let mut offset = 0_usize;
        let mut truncate_tail = false;

        while offset < bytes.len() {
            let remaining = bytes.len() - offset;
            if remaining < HEADER_LEN {
                truncate_tail = true;
                break;
            }
            let len = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            let expected_crc = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]);
            let payload_start = offset + HEADER_LEN;
            let Some(payload_end) = payload_start.checked_add(len) else {
                truncate_tail = true;
                break;
            };
            if payload_end > bytes.len() {
                truncate_tail = true;
                break;
            }
            if len == 0 {
                if payload_end == bytes.len() {
                    truncate_tail = true;
                    break;
                }
                return Err(RouterError::InvalidState(format!(
                    "corrupt WAL at byte {offset}: zero-length frame"
                )));
            }
            let payload = &bytes[payload_start..payload_end];
            let actual_crc = crc32(payload);
            if actual_crc != expected_crc {
                if payload_end == bytes.len() {
                    truncate_tail = true;
                    break;
                }
                return Err(RouterError::InvalidState(format!(
                    "corrupt WAL at byte {offset}: CRC32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
                )));
            }
            let mutation: RouteMutation = serde_json::from_slice(payload).map_err(|e| {
                RouterError::InvalidState(format!("corrupt WAL JSON at byte {offset}: {e}"))
            })?;
            mutations.push(mutation);
            offset = payload_end;
        }

        if truncate_tail {
            file.set_len(offset as u64)?;
            file.sync_data()?;
        }

        Ok(mutations)
    }

    /// Replays all valid WAL mutations with generation strictly greater than `since_gen`.
    pub fn replay_since(&self, since_gen: Generation) -> Result<Vec<RouteMutation>, RouterError> {
        Ok(self
            .replay()?
            .into_iter()
            .filter(|m| m.generation().0 > since_gen.0)
            .collect())
    }

    /// Truncates the WAL file to 0 bytes and syncs metadata/data via `sync_data()`.
    pub fn truncate(&self) -> Result<(), RouterError> {
        let mut file = self.file.lock().map_err(|_| RouterError::CachePoisoned)?;
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        file.sync_data()?;
        Ok(())
    }
}

fn rollback_wal_write(file: &mut File, start_offset: u64) {
    let _ = file.set_len(start_offset);
    let _ = file.seek(SeekFrom::Start(start_offset));
    let _ = file.sync_data();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RouteDefinition;

    fn sample_upsert(generation: u64, name: &str) -> RouteMutation {
        RouteMutation::Upsert {
            generation: Generation(generation),
            route: RouteDefinition {
                name: name.to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "embedroute_wal_{label}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn crc32_matches_ieee_test_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn wal_path_preserves_full_filename() {
        let state = Path::new("/tmp/routes.json");
        assert_eq!(wal_path_for(state), PathBuf::from("/tmp/routes.json.wal"));
        let state2 = Path::new("routes.state.json");
        assert_eq!(wal_path_for(state2), PathBuf::from("routes.state.json.wal"));
    }

    #[test]
    fn append_replay_since_and_truncate_work() {
        let dir = temp_dir("append_replay");
        let path = wal_path_for(&dir.join("routes.json"));
        let wal = RouteWal::open(path).unwrap();
        assert_eq!(wal.len_bytes(), 0);

        let n1 = wal.append_and_sync(&sample_upsert(1, "billing")).unwrap();
        let after_first = wal.len_bytes();
        assert_eq!(after_first, n1 as u64);

        let n2 = wal
            .append_and_sync(&RouteMutation::Delete {
                generation: Generation(2),
                name: "billing".to_string(),
            })
            .unwrap();
        assert_eq!(wal.len_bytes(), (n1 + n2) as u64);

        let all = wal.replay().unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].generation(), Generation(1));
        assert_eq!(all[1].generation(), Generation(2));

        let since = wal.replay_since(Generation(1)).unwrap();
        assert_eq!(since.len(), 1);
        assert_eq!(since[0].generation(), Generation(2));

        wal.truncate().unwrap();
        assert_eq!(wal.len_bytes(), 0);
        assert!(wal.replay().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ignores_and_truncates_partial_or_corrupt_trailing_frame() {
        let dir = temp_dir("torn_tail");
        let path = wal_path_for(&dir.join("routes.json"));
        let wal = RouteWal::open(path.clone()).unwrap();

        let n1 = wal.append_and_sync(&sample_upsert(1, "alpha")).unwrap() as u64;
        let _n2 = wal.append_and_sync(&sample_upsert(2, "beta")).unwrap();

        // Corrupt last byte of trailing frame (tail CRC mismatch).
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        let replayed = wal.replay().unwrap();
        assert_eq!(replayed.len(), 1);
        assert_eq!(replayed[0].name(), "alpha");
        assert_eq!(wal.len_bytes(), n1);

        // Append a torn payload (header claims more bytes than exist).
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(&50_u32.to_le_bytes());
        bytes.extend_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        bytes.extend_from_slice(b"{\"op\":\"");
        std::fs::write(&path, &bytes).unwrap();

        let replayed = wal.replay().unwrap();
        assert_eq!(replayed.len(), 1);
        assert_eq!(wal.len_bytes(), n1);

        // Append a torn header (< 8 bytes).
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(&[1, 2, 3]);
        std::fs::write(&path, &bytes).unwrap();

        let replayed = wal.replay().unwrap();
        assert_eq!(replayed.len(), 1);
        assert_eq!(wal.len_bytes(), n1);

        // Subsequent append after tail truncation remains cleanly replayable.
        wal.append_and_sync(&sample_upsert(3, "gamma")).unwrap();
        let replayed = wal.replay().unwrap();
        assert_eq!(replayed.len(), 2);
        assert_eq!(replayed[1].name(), "gamma");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_on_mid_file_corruption() {
        let dir = temp_dir("mid_corrupt");
        let path = wal_path_for(&dir.join("routes.json"));
        let wal = RouteWal::open(path.clone()).unwrap();

        wal.append_and_sync(&sample_upsert(1, "alpha")).unwrap();
        wal.append_and_sync(&sample_upsert(2, "beta")).unwrap();

        // Flip a byte inside the first frame's payload while frame 2 remains intact.
        let mut bytes = std::fs::read(&path).unwrap();
        let original_len = bytes.len() as u64;
        bytes[HEADER_LEN + 2] ^= 0x55;
        std::fs::write(&path, &bytes).unwrap();

        let err = wal.replay().unwrap_err();
        assert!(matches!(err, RouterError::InvalidState(_)));
        assert!(err.to_string().contains("CRC32 mismatch"));
        // Must not truncate on mid-file corruption.
        assert_eq!(wal.len_bytes(), original_len);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollback_wal_write_keeps_subsequent_appends_replayable() {
        let dir = temp_dir("rollback_write");
        let path = wal_path_for(&dir.join("routes.json"));
        let wal = RouteWal::open(path).unwrap();

        let start_offset = wal.append_and_sync(&sample_upsert(1, "alpha")).unwrap() as u64;
        {
            let mut file = wal.file.lock().unwrap();
            file.seek(SeekFrom::End(0)).unwrap();
            file.write_all(b"\x10\x00\x00\x00\xde\xad\xbe\xefpartial").unwrap();
            rollback_wal_write(&mut file, start_offset);
        }
        assert_eq!(wal.len_bytes(), start_offset);

        wal.append_and_sync(&sample_upsert(2, "beta")).unwrap();
        let replayed = wal.replay().unwrap();
        assert_eq!(replayed.len(), 2);
        assert_eq!(replayed[0].name(), "alpha");
        assert_eq!(replayed[1].name(), "beta");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
