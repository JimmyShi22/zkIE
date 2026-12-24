//! Read-only mapped static data. The caller controls file immutability.
use memmap2::{Mmap, MmapOptions};
use std::{fs::File, io, path::Path};

pub struct MappedWeights {
    _file: File,
    map: Mmap,
}
impl MappedWeights {
    /// Map a nonempty static data file.
    ///
    /// # Safety
    /// The caller must ensure the underlying file is not modified or truncated
    /// for the lifetime of this mapping, including by other processes.
    pub unsafe fn open_immutable(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty weights"));
        }
        // SAFETY: the caller guarantees that the backing file remains immutable.
        let map = unsafe { MmapOptions::new().map(&file)? };
        Ok(Self { _file: file, map })
    }
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }
    pub fn slice(&self, offset: usize, length: usize) -> Option<&[u8]> {
        offset
            .checked_add(length)
            .and_then(|end| self.map.get(offset..end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::OpenOptions,
        io::Write,
        time::{SystemTime, UNIX_EPOCH},
    };
    #[test]
    fn maps_static_data_and_checks_slices() {
        let path = std::env::temp_dir().join(format!(
            "zkie-weights-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(&[1, 2, 3, 4]).unwrap();
        file.sync_all().unwrap();
        drop(file);
        // SAFETY: this test does not modify or truncate the file until the mapping is dropped.
        let mapped = unsafe { MappedWeights::open_immutable(&path) }.unwrap();
        assert_eq!(mapped.bytes(), &[1, 2, 3, 4]);
        assert_eq!(mapped.slice(1, 2), Some(&[2, 3][..]));
        assert!(mapped.slice(3, 2).is_none());
        assert!(mapped.slice(usize::MAX, 2).is_none());
        drop(mapped);
        std::fs::remove_file(path).unwrap();
    }
}
