//! Fixed V11 sidecar loader. The trusted index is part of the binary.
#![forbid(unsafe_code)]
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Header = (String, Vec<(i8, usize, usize)>);

pub fn check(ok: bool, why: &str) -> Result<()> {
    if !ok {
        return Err(why.to_string().into());
    }
    Ok(())
}

fn ans(data: &[u8], width: usize, out: &mut [u8]) -> Result<()> {
    const L: u32 = 1 << 23;
    check(
        (2..=8).contains(&width) && (out.len() * 8).is_multiple_of(width),
        "bad symbol width",
    )?;
    let header = 2 << width;
    check(data.len() >= header + 4, "short rANS input")?;
    let mut table = [(0u16, 0u16, 0u8); 4096];
    let mut count = 0;
    for (code, b) in data[..header].as_chunks::<2>().0.iter().enumerate() {
        let freq = u16::from_le_bytes([b[0], b[1]]);
        check(count + freq as usize <= 4096, "bad frequency")?;
        for index in 0..freq {
            table[count] = (freq, index, code as u8);
            count += 1;
        }
    }
    check(count == 4096, "incomplete frequency table")?;
    let mut pos = data.len() - 4;
    let mut x = u32::from_le_bytes(data[pos..].try_into()?);
    check((L..L * 256).contains(&x), "bad initial state")?;
    let mut bits = 0u16;
    let mut pending = 0;
    for byte in out {
        while pending < 8 {
            let (f, i, code) = table[(x & 4095) as usize];
            x = (x >> 12) * u32::from(f) + u32::from(i);
            while x < L {
                check(pos > header, "truncated rANS payload")?;
                pos -= 1;
                x = (x << 8) | u32::from(data[pos]);
            }
            bits |= u16::from(code) << pending;
            pending += width;
        }
        *byte = bits as u8;
        bits >>= 8;
        pending -= 8;
    }
    check(pending == 0 && pos == header && x == L, "bad final state")
}

pub fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    let n = u32::from_le_bytes(data.get(..4).ok_or("missing header")?.try_into()?) as usize;
    check((1..65536).contains(&n) && data.len() >= 4 + n, "bad header")?;
    let (expected, parts): Header = serde_json::from_slice(&data[4..4 + n])?;
    let mut rest = &data[4 + n..];
    let mut total = 0;
    for &(_, size, packed) in &parts {
        check(
            packed > 0 && packed <= size && size <= 300_000_000 - total,
            "invalid block length",
        )?;
        total += size;
    }
    let mut out = vec![0; total];
    let mut dest = &mut out[..];
    for (kind, size, packed) in parts {
        let (src, tail) = rest.split_at_checked(packed).ok_or("short block")?;
        rest = tail;
        let (dst, tail) = dest.split_at_mut(size);
        dest = tail;
        match kind {
            0 if size == packed => dst.copy_from_slice(src),
            -1 => check(
                zstd::bulk::decompress_to_buffer(src, dst)? == size,
                "bad raw zstd",
            )?,
            -2 if size % 2 == 0 => {
                let buf = zstd::bulk::decompress(src, size)?;
                check(buf.len() == size, "bad split zstd")?;
                for (i, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    pair.copy_from_slice(&[buf[i], buf[i + size / 2]]);
                }
            }
            2..=8 => ans(src, kind as usize, dst)?,
            _ => return Err("unknown block type".into()),
        }
    }
    check(
        rest.is_empty() && format!("{:x}", Sha256::digest(&out)) == expected,
        "archive integrity failure",
    )?;
    Ok(out)
}

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};
const MAGIC: &[u8] = b"SHASHI\0V11\x01";
struct Entry {
    name: String,
    offset: u64,
    size: usize,
    sha: String,
}
pub struct Bundle {
    path: PathBuf,
    entries: BTreeMap<String, Entry>,
    single: bool,
}
impl Bundle {
    pub fn open(path: &Path) -> Result<Self> {
        let manifest: BTreeMap<String, Value> = serde_json::from_str(include_str!("../v11.json"))?;
        let mut offset = MAGIC.len() as u64;
        let mut entries = BTreeMap::new();
        for (name, v) in manifest {
            let size = v["bytes"].as_u64().unwrap();
            let sha = v["sha256"].as_str().unwrap().to_owned();
            entries.insert(
                name.clone(),
                Entry {
                    name,
                    offset,
                    size: size as usize,
                    sha,
                },
            );
            offset += size;
        }
        let single = !path.is_dir();
        if single {
            let mut file = File::open(path)?;
            check(file.metadata()?.len() == offset, "wrong V11 sidecar length")?;
            let mut head = vec![0; MAGIC.len()];
            file.read_exact(&mut head)?;
            check(head == MAGIC, "wrong V11 sidecar version")?;
        }
        Ok(Self {
            path: path.to_owned(),
            single,
            entries,
        })
    }
    pub fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let rec = self.entries.get(name).ok_or("unknown model component")?;
        let mut buf = vec![0u8; rec.size];
        if self.single {
            let mut f = File::open(&self.path)?;
            f.seek(SeekFrom::Start(rec.offset))?;
            f.read_exact(&mut buf)?;
        } else {
            let path = self.path.join(&rec.name);
            let meta = fs::symlink_metadata(&path)?;
            check(
                meta.is_file() && meta.len() == rec.size as u64,
                "bad file type or length",
            )?;
            File::open(path)?.read_exact(&mut buf)?;
        }
        check(
            format!("{:x}", Sha256::digest(&buf)) == rec.sha,
            &format!("damaged model component: {name}"),
        )?;
        Ok(buf)
    }
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let raw = self.raw(name)?;
        if name.ends_with(".ans") {
            unpack(&raw)
        } else {
            Ok(raw)
        }
    }
    pub fn verify(&self) -> Result<()> {
        for name in self.entries.keys() {
            self.raw(name)?;
        }
        println!("Verified all {} V11 components.", self.entries.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn static_stream() {
        let mut src = vec![0u8; 12];
        src[2..4].copy_from_slice(&4096u16.to_le_bytes());
        src[8..].copy_from_slice(&(1u32 << 23).to_le_bytes());
        let mut dst = [0; 3];
        ans(&src, 2, &mut dst).unwrap();
        assert_eq!(dst, [0x55; 3]);
        src[2] = 1;
        assert!(ans(&src, 2, &mut dst).is_err());
        assert!(ans(&[], 2, &mut dst).is_err());
    }
    #[test]
    fn truncated_block() {
        let header = br#"["",[[0,4,4]]]"#;
        let mut bytes = (header.len() as u32).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        assert!(unpack(&bytes).is_err());
    }
}
