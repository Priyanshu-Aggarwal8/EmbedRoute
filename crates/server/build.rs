use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<_> = entries.filter_map(Result::ok).collect();
    items.sort_by_key(|e| e.file_name());
    for entry in items {
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, out);
        } else if path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
            if let Ok(rel) = path.strip_prefix(root) {
                let web_path = rel.to_string_lossy().replace('\\', "/");
                out.push((web_path, path));
            }
        }
    }
}

fn mime_for(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if path.ends_with(".js") || path.ends_with(".mjs") {
        "application/javascript; charset=utf-8"
    } else if path.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if path.ends_with(".svg") {
        "image/svg+xml"
    } else if path.ends_with(".png") {
        "image/png"
    } else if path.ends_with(".json") {
        "application/json; charset=utf-8"
    } else if path.ends_with(".woff2") {
        "font/woff2"
    } else if path.ends_with(".ico") {
        "image/x-icon"
    } else {
        "application/octet-stream"
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_dist = manifest_dir.join("../../frontend/dist");
    let bundled_dist = manifest_dir.join("web_dist");
    let dist_dir = if workspace_dist.join("index.html").is_file() {
        workspace_dist
    } else {
        bundled_dist
    };
    println!("cargo:rerun-if-changed={}", dist_dir.display());

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let dest = out_dir.join("web_assets.rs");

    let mut files = Vec::new();
    collect_files(&dist_dir, &dist_dir, &mut files);

    let mut code = String::new();
    if let Some((_, index_path)) = files.iter().find(|(k, _)| k == "index.html") {
        let index_literal = index_path.to_string_lossy().replace('\\', "/");
        code.push_str(&format!(
            "pub const INDEX_HTML: &str = include_str!(\"{index_literal}\");\n\n"
        ));
    } else {
        code.push_str(
            "pub const INDEX_HTML: &str = \"<!doctype html><html><body><h1>EmbedRoute API Server</h1><p>API endpoints are active under /v1/*. Build frontend/dist for the Studio UI.</p></body></html>\";\n\n",
        );
    }
    code.push_str("pub fn lookup_asset(path: &str) -> Option<(&'static str, &'static [u8])> {\n");
    code.push_str("    match path {\n");
    for (web_path, disk_path) in &files {
        let mime = mime_for(web_path);
        let disk_literal = disk_path.to_string_lossy().replace('\\', "/");
        code.push_str(&format!(
            "        \"{web_path}\" => Some((\"{mime}\", include_bytes!(\"{disk_literal}\"))),\n"
        ));
    }
    code.push_str("        _ => None,\n    }\n}\n");

    fs::write(&dest, code).expect("write web_assets.rs");
}
