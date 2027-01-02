//! Fast zero-dependency HTTP/1.1 static file server for the Void Realm WebGL 2 viewer.
//! Binds `127.0.0.1:<port>`, spawns a thread per connection, blocks path traversal,
//! serves proper MIME types + CORS + `no-cache`, and streams files via `Content-Length`.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const MAX_HEADER_BYTES: usize = 16 * 1024;

fn mime_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("svg") => "image/svg+xml",
        Some("glb") => "model/gltf-binary",
        Some("gltf") => "model/gltf+json",
        Some("obj" | "mtl" | "txt" | "md") => "text/plain; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("ico") => "image/x-icon",
        _ => "application/octet-stream",
    }
}

fn percent_decode(input: &str) -> Result<String, ()> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(());
            }
            let hi = (bytes[i + 1] as char).to_digit(16).ok_or(())?;
            let lo = (bytes[i + 2] as char).to_digit(16).ok_or(())?;
            let val = ((hi << 4) | lo) as u8;
            if val == 0 {
                return Err(());
            }
            out.push(val);
            i += 3;
        } else {
            if bytes[i] == 0 {
                return Err(());
            }
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| ())
}

fn resolve_safe_path(root_canon: &Path, raw_target: &str) -> Result<PathBuf, u16> {
    let without_query = raw_target
        .split('?')
        .next()
        .unwrap_or("/")
        .split('#')
        .next()
        .unwrap_or("/");

    let decoded = percent_decode(without_query).map_err(|_| 400u16)?;
    if decoded.contains("..") || decoded.contains('\\') || decoded.contains('\0') {
        return Err(403);
    }

    let trimmed = decoded.trim_start_matches('/');
    let rel = if trimmed.is_empty() { "index.html" } else { trimmed };

    let rel_path = Path::new(rel);
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return Err(403),
        }
    }

    let candidate = root_canon.join(rel_path);
    let canon = match fs::canonicalize(&candidate) {
        Ok(p) => p,
        Err(_) => return Err(404),
    };
    if !canon.starts_with(root_canon) {
        return Err(403);
    }
    if canon.is_dir() {
        let index = canon.join("index.html");
        let index_canon = fs::canonicalize(&index).map_err(|_| 404u16)?;
        if !index_canon.starts_with(root_canon) || !index_canon.is_file() {
            return Err(404);
        }
        return Ok(index_canon);
    }
    if !canon.is_file() {
        return Err(404);
    }
    Ok(canon)
}

fn send_status(stream: &mut TcpStream, code: u16, reason: &str, body: &str, head_only: bool) -> io::Result<()> {
    let bytes = body.as_bytes();
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(bytes)?;
    }
    stream.flush()
}

fn read_request_head(stream: &mut TcpStream) -> io::Result<Option<String>> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return if buf.is_empty() { Ok(None) } else { Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated header")) };
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "header too large"));
        }
    }
    let s = String::from_utf8_lossy(&buf).into_owned();
    Ok(Some(s))
}

fn handle_client(mut stream: TcpStream, root_canon: Arc<PathBuf>) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let req = match read_request_head(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(_) => return send_status(&mut stream, 400, "Bad Request", "400 Bad Request\n", false),
    };

    let line = req.lines().next().unwrap_or("");
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let version = parts.next().unwrap_or("");

    if method.is_empty() || target.is_empty() || !version.starts_with("HTTP/1.") {
        return send_status(&mut stream, 400, "Bad Request", "400 Bad Request\n", false);
    }
    if method != "GET" && method != "HEAD" {
        return send_status(
            &mut stream,
            405,
            "Method Not Allowed",
            "405 Method Not Allowed\n",
            false,
        );
    }
    let head_only = method == "HEAD";

    let file_path = match resolve_safe_path(&root_canon, target) {
        Ok(p) => p,
        Err(400) => return send_status(&mut stream, 400, "Bad Request", "400 Bad Request\n", head_only),
        Err(403) => return send_status(&mut stream, 403, "Forbidden", "403 Forbidden\n", head_only),
        Err(_) => return send_status(&mut stream, 404, "Not Found", "404 Not Found\n", head_only),
    };

    let mut file = match File::open(&file_path) {
        Ok(f) => f,
        Err(_) => return send_status(&mut stream, 404, "Not Found", "404 Not Found\n", head_only),
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mime = mime_type(&file_path);

    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {len}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        io::copy(&mut file, &mut stream)?;
    }
    stream.flush()
}

/// Start a multi-threaded HTTP/1.1 static server serving `web_dir` on `127.0.0.1:<port>`.
pub fn serve(web_dir: &Path, port: u16) -> Result<(), String> {
    let root_canon = fs::canonicalize(web_dir)
        .map_err(|e| format!("web_dir '{}' not accessible: {e}", web_dir.display()))?;
    if !root_canon.is_dir() {
        return Err(format!("web_dir '{}' is not a directory", root_canon.display()));
    }

    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;

    println!("==============================================================");
    println!("  Void Realm WebGL 2 Interactive Viewer");
    println!("  URL  : http://{addr}/");
    println!("  Root : {}", root_canon.display());
    println!("  Press Ctrl+C to stop.");
    println!("==============================================================");

    let root = Arc::new(root_canon);
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let root_clone = Arc::clone(&root);
                thread::spawn(move || {
                    let _ = handle_client(stream, root_clone);
                });
            }
            Err(e) => {
                eprintln!("[Server] accept error: {e}");
            }
        }
    }

    Ok(())
}
