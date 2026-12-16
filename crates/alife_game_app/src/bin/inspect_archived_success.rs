//! Native, read-only inspection. This executable never creates a GPU session.

use std::{ffi::OsStr, path::PathBuf};

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

enum Request {
    Archive(PathBuf, PathBuf),
    Checkpoint(PathBuf, u64),
}

fn parse_request() -> Res<Request> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or(
        "usage: inspect_archived_success SEALED_CYCLE MANIFEST | --validate-checkpoint SEALED_CYCLE --expected-policy POLICY",
    )?;
    if first == "--validate-checkpoint" {
        let source = PathBuf::from(args.next().ok_or("missing checkpoint directory")?);
        if args.next().as_deref() != Some(OsStr::new("--expected-policy")) {
            return Err("checkpoint inspection requires --expected-policy POLICY".into());
        }
        let policy = args
            .next()
            .ok_or("missing expected policy")?
            .to_str()
            .ok_or("expected policy must be an unsigned integer")?
            .parse()?;
        if args.next().is_some() {
            return Err("unexpected checkpoint inspection argument".into());
        }
        return Ok(Request::Checkpoint(source, policy));
    }
    let manifest = PathBuf::from(args.next().ok_or("missing archived success manifest")?);
    if args.next().is_some() {
        return Err("unexpected archive inspection argument".into());
    }
    Ok(Request::Archive(PathBuf::from(first), manifest))
}

fn main() -> Res {
    let request = parse_request()?;
    // Native replay records contain large fixed-size state frames. Keep their
    // read-only decoding off Windows' small default executable stack.
    let inspection = std::thread::Builder::new()
        .name("archive-inspection".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let res: Res<String> = match request {
                Request::Archive(src, man) => alife_game_app::inspect_archived_successes(&src, &man)
                    .and_then(|v| serde_json::to_string_pretty(&v).map_err(Into::into)),
                Request::Checkpoint(src, pol) => alife_game_app::inspect_foundation_checkpoint(&src, pol)
                    .and_then(|v| serde_json::to_string_pretty(&v).map_err(Into::into)),
            };
            res.map_err(|e| e.to_string())
        })?
        .join()
        .map_err(|_| "native archive inspection worker panicked")??;
    println!("{inspection}");
    Ok(())
}
