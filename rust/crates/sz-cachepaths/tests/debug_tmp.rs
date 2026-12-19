use std::fs;
use sz_cachepaths::disk::{real_path, Disk, OsDisk};
use sz_cachepaths::resolve_within_on;

#[test]
fn debug_windows_rules() {
    let base = std::env::temp_dir().join(format!("sz-dbg-{}", std::process::id()));
    let folder = base.join("model");
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("real.bin"), b"x").unwrap();
    std::os::unix::fs::symlink(folder.join("real.bin"), folder.join("link.bin")).unwrap();
    let f = folder.to_str().unwrap().to_string();
    let link = folder.join("link.bin").to_str().unwrap().to_string();
    let target = folder.join("real.bin").to_str().unwrap().to_string();
    eprintln!("DBG folder={f}");
    eprintln!("DBG is_symlink(link)={}", OsDisk.is_symlink(&link));
    eprintln!("DBG read_link={:?}", OsDisk.read_link(&link));
    eprintln!("DBG canon(target)={:?}", OsDisk.canonicalize(&target));
    eprintln!("DBG real_path(folder)={:?}", real_path(&OsDisk, &f, true));
    eprintln!("DBG real_path(target)={:?}", real_path(&OsDisk, &target, true));
    eprintln!("DBG resolve(link, win)={:?}", resolve_within_on(&OsDisk, &link, &f, true).map_err(|e| e.message().to_string()));
    eprintln!("DBG resolve(link, unix)={:?}", resolve_within_on(&OsDisk, &link, &f, false).map_err(|e| e.message().to_string()));
    let _ = fs::remove_dir_all(&base);
}
