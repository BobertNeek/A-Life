//! Separate resources keep the Explorer icons, file descriptions and
//! subsystems of the desktop launcher and the console command distinct.
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=icons\ncargo:rerun-if-env-changed=RC");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let msvc = env::var("TARGET").unwrap().ends_with("-msvc");
    let compiler = env::var_os("RC").map(PathBuf::from).unwrap_or_else(|| {
        if !msvc {
            return "windres".into();
        }
        find_msvc_tools::find_windows_sdk(&env::var("CARGO_CFG_TARGET_ARCH").unwrap())
            .and_then(|sdk| sdk.path().map(|p| p.join("rc.exe")).find(|p| p.is_file()))
            .unwrap_or_else(|| "rc.exe".into())
    });
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let ver = env!("CARGO_PKG_VERSION");
    let num = concat!(
        env!("CARGO_PKG_VERSION_MAJOR"),
        ",",
        env!("CARGO_PKG_VERSION_MINOR"),
        ",",
        env!("CARGO_PKG_VERSION_PATCH"),
        ",0"
    );
    for (bin, desc, file, icon) in [
        ("ferracotta-studio", "Ferracotta Studio - 3D Creature Editor", "Ferracotta Studio.exe", "studio"),
        ("ferracotta", "Ferracotta - Command Line Tools", "ferracotta.exe", "terminal"),
    ] {
        let extra = if icon == "terminal" { "2 ICON \"icons/studio.ico\"\n" } else { "" };
        let (rc, obj) = (out.join(format!("{bin}.rc")), out.join(format!("{bin}.{}", if msvc { "res" } else { "o" })));
        let script = format!(
            "1 ICON \"icons/{icon}.ico\"\n{extra}1 VERSIONINFO\nFILEVERSION {num}\nPRODUCTVERSION {num}\n\
             FILEOS 0x40004\nFILETYPE 1\nBEGIN\nBLOCK \"StringFileInfo\"\nBEGIN\nBLOCK \"040904B0\"\nBEGIN\n\
             VALUE \"CompanyName\", \"Ferracotta contributors\\0\"\nVALUE \"FileDescription\", \"{desc}\\0\"\n\
             VALUE \"FileVersion\", \"{ver}\\0\"\nVALUE \"InternalName\", \"{bin}\\0\"\n\
             VALUE \"OriginalFilename\", \"{file}\\0\"\nVALUE \"ProductName\", \"Ferracotta\\0\"\n\
             VALUE \"ProductVersion\", \"{ver}\\0\"\nVALUE \"LegalCopyright\", \"Copyright Ferracotta contributors\\0\"\n\
             END\nEND\nBLOCK \"VarFileInfo\"\nBEGIN\nVALUE \"Translation\", 0x0409, 1200\nEND\nEND\n"
        );
        fs::write(&rc, script).unwrap();
        let mut cmd = Command::new(&compiler);
        let args = if msvc { ["/nologo", "/fo"] } else { ["-O", "coff"] };
        cmd.args(args);
        if msvc {
            cmd.arg(&obj).arg(&rc);
        } else {
            cmd.arg("-i").arg(&rc).arg("-o").arg(&obj);
        }
        let ok = cmd
            .status()
            .unwrap_or_else(|e| panic!("Cannot run {compiler:?}. Set RC to the Windows resource compiler path. {e}"))
            .success();
        assert!(ok, "Could not compile {bin} resources");
        println!("cargo:rustc-link-arg-bin={bin}={}", obj.display());
    }
}
