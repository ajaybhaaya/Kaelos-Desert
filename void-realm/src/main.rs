use std::path::PathBuf;
use void_realm::{export_all, server};

fn print_help() {
    println!(
        "Void Realm Archipelago Generator (Rust -> Unity + WebGL 2 Map View)

USAGE:
  void_realm export [--out <dir>] [--seed <u32>] [--sky-width <px>]
  void_realm serve  [--root <dir>] [--port <u16>]
  void_realm all    [--out <dir>] [--seed <u32>] [--sky-width <px>] [--port <u16>]

OPTIONS:
  --out <dir>        Output project root (default: .)
  --root <dir>       Project root containing web_view/ (default: .)
  --seed <u32>       Deterministic generation seed (default: 2027)
  --sky-width <px>   Equirectangular skybox width (height = width/2, default: 2048)
  --port <u16>       Local HTTP port for Web View server (default: 8080)"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(|s| s.as_str()).unwrap_or("export");

    if mode == "-h" || mode == "--help" || mode == "help" {
        print_help();
        return;
    }

    let mut out_root = PathBuf::from(".");
    let mut seed: u32 = 2027;
    let mut sky_width: u32 = 2048;
    let mut port: u16 = 8080;

    let mut i = if matches!(mode, "export" | "serve" | "all") { 1 } else { 0 };
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "--root" if i + 1 < args.len() => {
                out_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(2027);
                i += 2;
            }
            "--sky-width" if i + 1 < args.len() => {
                sky_width = args[i + 1].parse().unwrap_or(2048).max(512);
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8080);
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_help();
                std::process::exit(1);
            }
        }
    }

    match mode {
        "export" => {
            if let Err(e) = export_all(&out_root, seed, sky_width) {
                eprintln!("Export failed: {e}");
                std::process::exit(1);
            }
        }
        "serve" => {
            let web_dir = out_root.join("web_view");
            if let Err(e) = server::serve(&web_dir, port) {
                eprintln!("Server failed: {e}");
                std::process::exit(1);
            }
        }
        "all" => {
            if let Err(e) = export_all(&out_root, seed, sky_width) {
                eprintln!("Export failed: {e}");
                std::process::exit(1);
            }
            let web_dir = out_root.join("web_view");
            if let Err(e) = server::serve(&web_dir, port) {
                eprintln!("Server failed: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            if let Err(e) = export_all(&out_root, seed, sky_width) {
                eprintln!("Export failed: {e}");
                std::process::exit(1);
            }
        }
    }
}
