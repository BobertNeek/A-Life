//! Separate resources keep the Explorer icons, file descriptions and
//! subsystems of the desktop launcher and the console command distinct.
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=icons");
    println!("cargo:rerun-if-env-changed=RC");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let target = env::var("TARGET").unwrap();
    let msvc = target.ends_with("-msvc");
    let compiler = env::var_os("RC").map(PathBuf::from).unwrap_or_else(|| {
        if !msvc {
            return "windres".into();
        }
        find_msvc_tools::find_windows_sdk(&env::var("CARGO_CFG_TARGET_ARCH").unwrap())
            .and_then(|sdk| sdk.path().map(|p| p.join("rc.exe")).find(|p| p.is_file()))
            .unwrap_or_else(|| "rc.exe".into())
    });
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let version = env!("CARGO_PKG_VERSION");
    let numeric = concat!(
        env!("CARGO_PKG_VERSION_MAJOR"),
        ",",
        env!("CARGO_PKG_VERSION_MINOR"),
        ",",
        env!("CARGO_PKG_VERSION_PATCH"),
        ",0"
    );
    for (bin, description, filename, icon) in [
        ("ferracotta-studio", "Ferracotta Studio - 3D Creature Editor", "Ferracotta Studio.exe", "studio"),
        ("ferracotta", "Ferracotta - Command Line Tools", "ferracotta.exe", "terminal"),
    ] {
        // The CLI can launch the editor too. Resource 2 is its Studio window icon.
        let extra = if icon == "terminal" { "2 ICON \"icons/studio.ico\"" } else { "" };
        let rc = out.join(format!("{bin}.rc"));
        let obj = out.join(format!("{bin}.{}", if msvc { "res" } else { "o" }));
        fs::write(
            &rc,
            format!(
                r#"
1 ICON "icons/{icon}.ico"
{extra}
1 VERSIONINFO
FILEVERSION {numeric}
PRODUCTVERSION {numeric}
FILEOS 0x40004
FILETYPE 1
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "Ferracotta contributors\0"
            VALUE "FileDescription", "{description}\0"
            VALUE "FileVersion", "{version}\0"
            VALUE "InternalName", "{bin}\0"
            VALUE "OriginalFilename", "{filename}\0"
            VALUE "ProductName", "Ferracotta\0"
            VALUE "ProductVersion", "{version}\0"
            VALUE "LegalCopyright", "Copyright Ferracotta contributors\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#
            ),
        )
        .unwrap();
        let mut cmd = Command::new(&compiler);
        if msvc {
            cmd.args(["/nologo", "/fo"]).arg(&obj).arg(&rc);
        } else {
            cmd.args(["-O", "coff", "-i"]).arg(&rc).arg("-o").arg(&obj);
        }
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("Cannot run {compiler:?}. Set RC to the Windows resource compiler path. {e}"));
        assert!(status.success(), "Could not compile {bin} resources");
        println!("cargo:rustc-link-arg-bin={bin}={}", obj.display());
    }
}
