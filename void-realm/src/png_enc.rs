//! Fast, zero-dependency pure-Rust 8-bit RGB/RGBA PNG encoder.
//! Uses adaptive per-row PNG filtering (None/Sub/Up/Paeth) and a spec-compliant
//! RFC 1951 fixed-Huffman LZ77 deflate stream wrapped in zlib + CRC32 chunks.

use std::path::Path;

const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
const WINDOW_SIZE: usize = 32768;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const MAX_CHAIN: usize = 4;

/// Write an 8-bit RGB PNG file (`rgb.len() == width * height * 3`).
pub fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    write_png_inner(path, width, height, 3, 2, rgb)
}

/// Write an 8-bit RGBA PNG file (`rgba.len() == width * height * 4`).
pub fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    write_png_inner(path, width, height, 4, 6, rgba)
}

fn write_png_inner(
    path: &Path,
    width: u32,
    height: u32,
    bpp: usize,
    color_type: u8,
    pixels: &[u8],
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("PNG dimensions must be non-zero".into());
    }
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or_else(|| "PNG row size overflow".to_string())?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG buffer size overflow".to_string())?;
    if pixels.len() != expected {
        return Err(format!(
            "PNG buffer length mismatch: got {}, expected {}",
            pixels.len(),
            expected
        ));
    }

    let filtered = filter_scanlines(pixels, row_bytes, height as usize, bpp);
    let zlib = zlib_compress_fixed(&filtered);

    let mut out = Vec::with_capacity(8 + 25 + zlib.len() + 24);
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = color_type;
    ihdr[10] = 0; // compression method: deflate
    ihdr[11] = 0; // filter method: adaptive
    ihdr[12] = 0; // interlace: none
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &zlib);
    write_chunk(&mut out, b"IEND", &[]);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all({}): {}", parent.display(), e))?;
        }
    }
    std::fs::write(path, &out).map_err(|e| format!("write({}): {}", path.display(), e))
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_type_and_data(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = make_crc_table();

fn crc32_type_and_data(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in chunk_type {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let ia = a as i32;
    let ib = b as i32;
    let ic = c as i32;
    let p = ia + ib - ic;
    let pa = (p - ia).abs();
    let pb = (p - ib).abs();
    let pc = (p - ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[inline(always)]
fn signed_abs(v: u8) -> u32 {
    if v <= 128 {
        v as u32
    } else {
        (256u16 - v as u16) as u32
    }
}

fn filter_scanlines(pixels: &[u8], row_bytes: usize, height: usize, bpp: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity((row_bytes + 1) * height);
    let mut cand_sub = vec![0u8; row_bytes];
    let mut cand_up = vec![0u8; row_bytes];
    let mut cand_paeth = vec![0u8; row_bytes];
    let zero_row = vec![0u8; row_bytes];

    for y in 0..height {
        let row = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let prev = if y > 0 {
            &pixels[(y - 1) * row_bytes..y * row_bytes]
        } else {
            &zero_row[..]
        };

        let mut score_none = 0u32;
        let mut score_sub = 0u32;
        let mut score_up = 0u32;
        let mut score_paeth = 0u32;

        for i in 0..row_bytes {
            let x = row[i];
            let a = if i >= bpp { row[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };

            let f_sub = x.wrapping_sub(a);
            let f_up = x.wrapping_sub(b);
            let f_paeth = x.wrapping_sub(paeth(a, b, c));

            cand_sub[i] = f_sub;
            cand_up[i] = f_up;
            cand_paeth[i] = f_paeth;

            score_none += signed_abs(x);
            score_sub += signed_abs(f_sub);
            score_up += signed_abs(f_up);
            score_paeth += signed_abs(f_paeth);
        }

        let mut best_filter = 0u8;
        let mut best_score = score_none;
        if score_sub < best_score {
            best_score = score_sub;
            best_filter = 1;
        }
        if score_up < best_score {
            best_score = score_up;
            best_filter = 2;
        }
        if score_paeth < best_score {
            best_filter = 4;
        }

        out.push(best_filter);
        match best_filter {
            0 => out.extend_from_slice(row),
            1 => out.extend_from_slice(&cand_sub),
            2 => out.extend_from_slice(&cand_up),
            _ => out.extend_from_slice(&cand_paeth),
        }
    }
    out
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, nbits: u32) {
        self.acc |= (val as u64) << self.bits;
        self.bits += nbits;
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    #[inline(always)]
    fn write_huffman_msb(&mut self, code: u32, nbits: u32) {
        // RFC 1951: Huffman codes are transmitted MSB-first inside an LSB-first bitstream.
        let rev = (code as u16).reverse_bits() >> (16 - nbits);
        self.write_bits_lsb(rev as u32, nbits);
    }

    #[inline(always)]
    fn emit_lit_len(&mut self, sym: u32) {
        if sym <= 143 {
            self.write_huffman_msb(0x30 + sym, 8);
        } else if sym <= 255 {
            self.write_huffman_msb(0x190 + (sym - 144), 9);
        } else if sym <= 279 {
            self.write_huffman_msb(sym - 256, 7);
        } else {
            self.write_huffman_msb(0xC0 + (sym - 280), 8);
        }
    }

    fn emit_length(&mut self, len: usize) {
        debug_assert!((MIN_MATCH..=MAX_MATCH).contains(&len));
        if len == 258 {
            self.emit_lit_len(285);
            return;
        }
        let l = (len - 3) as u32;
        if l < 8 {
            self.emit_lit_len(257 + l);
        } else {
            // Codes 265..=284: groups of 4 share extra_bits = msb - 2 (msb = 3..=7)
            let msb = 31 - l.leading_zeros();
            let extra_bits = msb - 2;
            let base_code = 265 + (extra_bits - 1) * 4;
            let sub = (l >> extra_bits) & 3;
            let extra = l & ((1 << extra_bits) - 1);
            self.emit_lit_len(base_code + sub);
            self.write_bits_lsb(extra, extra_bits);
        }
    }

    fn emit_distance(&mut self, dist: usize) {
        debug_assert!((1..=WINDOW_SIZE).contains(&dist));
        let d = (dist - 1) as u32;
        if d < 4 {
            self.write_huffman_msb(d, 5);
        } else {
            let msb = 31 - d.leading_zeros();
            let extra_bits = msb - 1;
            let code = 2 * msb + ((d >> extra_bits) & 1);
            let extra = d & ((1 << extra_bits) - 1);
            self.write_huffman_msb(code, 5);
            self.write_bits_lsb(extra, extra_bits);
        }
    }

    fn finish_byte_align(&mut self) {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc = 0;
            self.bits = 0;
        }
    }
}

#[inline(always)]
fn hash3(data: &[u8], pos: usize) -> usize {
    let v = (data[pos] as u32)
        | ((data[pos + 1] as u32) << 8)
        | ((data[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS)) as usize & HASH_MASK
}

#[inline(always)]
fn find_best_match(
    data: &[u8],
    pos: usize,
    head: &[u32],
    prev_chain: &[u32],
) -> (usize, usize) {
    let max_len = (data.len() - pos).min(MAX_MATCH);
    if max_len < MIN_MATCH {
        return (0, 0);
    }
    let h = hash3(data, pos);
    let mut cur = head[h];
    let mut best_len = 0usize;
    let mut best_dist = 0usize;
    let mut depth = 0usize;

    while cur != 0 && depth < MAX_CHAIN {
        let mpos = (cur - 1) as usize;
        let dist = pos - mpos;
        if dist == 0 || dist > WINDOW_SIZE {
            break;
        }
        // Quick tail/prefix reject before scanning
        if data[mpos] == data[pos]
            && data[mpos + 1] == data[pos + 1]
            && data[mpos + 2] == data[pos + 2]
            && (best_len < 3 || (best_len < max_len && data[mpos + best_len] == data[pos + best_len]))
        {
            let mut l = 3usize;
            while l < max_len && data[mpos + l] == data[pos + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_dist = dist;
                if l == max_len {
                    break;
                }
            }
        }
        let next = prev_chain[mpos & WINDOW_MASK];
        if next >= cur {
            break;
        }
        cur = next;
        depth += 1;
    }
    (best_len, best_dist)
}

#[inline(always)]
fn insert_hash(data: &[u8], pos: usize, head: &mut [u32], prev_chain: &mut [u32]) {
    if pos + MIN_MATCH <= data.len() {
        let h = hash3(data, pos);
        prev_chain[pos & WINDOW_MASK] = head[h];
        head[h] = (pos + 1) as u32;
    }
}

fn zlib_compress_fixed(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::with_capacity((data.len() / 2).max(64) + 16);
    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (fast, FCHECK valid: 0x7801 % 31 == 0)
    bw.buf.push(0x78);
    bw.buf.push(0x01);

    // Single DEFLATE block: BFINAL=1 (bit 0), BTYPE=01 (fixed Huffman, bits 1..=2)
    bw.write_bits_lsb(0b011, 3);

    let mut head = vec![0u32; HASH_SIZE];
    let mut prev_chain = vec![0u32; WINDOW_SIZE];
    let n = data.len();
    let mut pos = 0usize;

    while pos < n {
        let (mlen, mdist) = find_best_match(data, pos, &head, &prev_chain);
        if mlen >= MIN_MATCH {
            bw.emit_length(mlen);
            bw.emit_distance(mdist);
            let end = (pos + mlen).min(n);
            while pos < end {
                insert_hash(data, pos, &mut head, &mut prev_chain);
                pos += 1;
            }
        } else {
            bw.emit_lit_len(data[pos] as u32);
            insert_hash(data, pos, &mut head, &mut prev_chain);
            pos += 1;
        }
    }

    // End-of-block symbol (256)
    bw.emit_lit_len(256);
    bw.finish_byte_align();

    let adler = adler32(data);
    bw.buf.extend_from_slice(&adler.to_be_bytes());
    bw.buf
}
