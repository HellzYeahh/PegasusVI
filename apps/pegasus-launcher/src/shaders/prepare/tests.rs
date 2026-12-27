use super::*;
use crate::settings_io::ConsoleProfile;
use std::ffi::OsStr;
use std::os::windows::process::CommandExt;
use std::process::Stdio;
use std::sync::mpsc;

const COMPLETE: &str = "PEGASUS_PREPARE_V1 complete flush 6 6 0 ok\r\n";

fn result(data: &str, code: i32) -> Outcome {
    read_report(data.as_bytes(), |_| {})
        .unwrap()
        .finish(Some(code))
}

#[test]
fn only_a_single_consistent_success_can_mark_ready() {
    assert_eq!(result(COMPLETE, 0), Outcome::Ready);
    assert_eq!(result(COMPLETE, 1), INVALID);
    assert_eq!(result("", 0), INVALID);
    assert_eq!(result(&COMPLETE.repeat(2), 0), INVALID);
    assert_eq!(result(COMPLETE.trim_end(), 0), INVALID);
    for bad in [
        "checked flush 6 6 0 ok",
        "running flush 6 6 0 ok",
        "complete validate 0 0 0 ok",
        "complete validate 6 6 0 ok",
        "complete scan 6 6 0 ok",
        "complete shaders 6 6 0 ok",
        "complete pipelines 6 6 0 ok",
        "complete flush 0 0 0 ok",
        "complete flush 1 0 0 ok",
        "complete unknown 6 6 0 ok",
        "complete flush 6 6 0 failed",
        "complete flush 5 6 0 ok",
        "complete flush 6 6 1 ok",
        "complete flush 7 6 0 ok",
        "complete flush 6 6 0 ok extra",
        "complete flush +6 6 0 ok",
        "complete flush 6 6 0  ok",
        "complete flush 18446744073709551616 0 0 ok",
    ] {
        let frame = format!("PEGASUS_PREPARE_V1 {bad}\n");
        assert_eq!(result(&frame, 0), INVALID);
        assert_eq!(result(&format!("{COMPLETE}{frame}"), 0), INVALID);
    }
    assert_eq!(
        result(&format!("{}\n{COMPLETE}", "x".repeat(8192)), 0),
        Outcome::Ready
    );
    assert_eq!(
        result(
            &format!("PEGASUS_PREPARE_V1 {}\n{COMPLETE}", "x".repeat(8192)),
            0
        ),
        INVALID
    );
}

#[test]
fn partial_cancel_and_error_are_distinct_and_never_echo_logs() {
    let partial = "PEGASUS_PREPARE_V1 partial pipelines 3 3 1 build_failed\n";
    assert!(matches!(result(partial, 3), Outcome::Partial(_)));
    assert_eq!(result(partial, 0), INVALID);
    let mut last = None;
    let report = read_report(partial.as_bytes(), |p| last = Some(p)).unwrap();
    assert_eq!(
        last.unwrap().counts(),
        "Building pipelines · 3 / 3 · 1 failed"
    );
    assert_eq!(report.finish(None), INVALID);
    let cancel = "PEGASUS_PREPARE_V1 cancelled scan 100 0 0 cancelled\n";
    assert_eq!(result(cancel, 4), Outcome::Cancelled);
    assert_eq!(result(cancel, 0), INVALID);
    let err = "private diagnostic\nPEGASUS_PREPARE_V1 error validate 0 0 0 private_token\n";
    for code in [1, 2] {
        let outcome = result(err, code);
        assert!(matches!(outcome, Outcome::Failed(_)));
        assert!(!outcome.notice().contains("private"));
    }
    assert_eq!(result(err, 0), INVALID);
}

#[test]
fn controls_wait_for_acknowledgement_and_restart_is_fresh() {
    let mut view = View::begin();
    assert!(view.active());
    assert_eq!(view.progress.unwrap().fraction(), None);
    assert!(view.allows(Control::Pause));
    view.pending = Some(Control::Pause);
    view.update(
        parse(b"PEGASUS_PREPARE_V1 running shaders 1 2 0 ok")
            .unwrap()
            .progress,
    );
    assert!(!view.allows(Control::Resume));
    assert!(view.status().starts_with("Pausing"));
    view.update(
        parse(b"PEGASUS_PREPARE_V1 paused shaders 1 2 0 ok")
            .unwrap()
            .progress,
    );
    assert_eq!(view.progress.unwrap().fraction(), Some(0.5));
    assert!(view.allows(Control::Resume));
    assert!(view.allows(Control::Cancel));
    view.pending = Some(Control::Resume);
    view.update(
        parse(b"PEGASUS_PREPARE_V1 running shaders 2 2 0 ok")
            .unwrap()
            .progress,
    );
    assert!(view.allows(Control::Pause));
    view.pending = Some(Control::Cancel);
    assert!(!view.allows(Control::Pause));
    assert!(!view.allows(Control::Cancel));
    view.outcome = Some(Outcome::Cancelled);
    assert!(!view.active());
    assert!(view.status().starts_with("Cancelled"));
    assert!(View::begin().outcome.is_none());
    assert!(!View::default().status().contains("Ready"));
}

#[test]
fn prepare_inherits_run_paths_and_profile_without_title_execution() {
    let root = std::env::temp_dir().join(format!("prepare command {}", std::process::id()));
    let bin = root.join("bin");
    let title = root.join("title");
    std::fs::create_dir(&root).unwrap();
    std::fs::create_dir(&bin).unwrap();
    std::fs::create_dir(&title).unwrap();
    let exe = bin.join("pegasus.exe");
    let game = title.join("game_scarlett_master.exe");
    std::fs::write(&exe, []).unwrap();
    std::fs::write(&game, []).unwrap();
    let config = LauncherConfig {
        game_dir: Some(title.clone()),
        d3d12_debug: true,
        extra_args: "--execute --skip".into(),
        ..Default::default()
    };
    for console_profile in ConsoleProfile::ALL {
        let settings = QuickSettings {
            console_profile,
            ..Default::default()
        };
        let cmd = runtime::prepare_command(&root, &config, &settings).unwrap();
        assert_eq!(cmd.get_program(), exe.as_os_str());
        assert_eq!(cmd.get_current_dir(), Some(root.as_path()));
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            [
                OsStr::new("prepare"),
                game.as_os_str(),
                OsStr::new("--console"),
                OsStr::new(console_profile.as_ini())
            ]
        );
        let env: std::collections::HashMap<_, _> = cmd.get_envs().collect();
        for (name, value) in [
            ("PEGASUS_CACHE_DIR", root.join("cache")),
            ("PEGASUS_DATA_DIR", root.join("data")),
            ("PEGASUS_GAME_DIR", title.clone()),
            ("PEGASUS_DLSS_PATH", bin.join("dlss")),
            ("PEGASUS_FSR_PATH", bin.join("fsr")),
            ("PEGASUS_SHADER_REPLACE", bin.join("shader-replace")),
            ("PEGASUS_DISPLAY_MODE", "borderless".into()),
            ("PEGASUS_D3D12_DEBUG", "1".into()),
            ("PEGASUS_DS_TRIGGERS", "1".into()),
        ] {
            assert_eq!(env[OsStr::new(name)], Some(value.as_os_str()));
        }
        for name in ["PEGASUS_PRELOAD", "PEGASUS_HIDDEN_WINDOW"] {
            assert_eq!(env[OsStr::new(name)], None);
        }
    }
    assert!(!root.join("cache").exists());
    for file in [exe, game] {
        std::fs::remove_file(file).unwrap();
    }
    for dir in [bin, title, root] {
        std::fs::remove_dir(dir).unwrap();
    }
}

// The only child used by this test is another copy of the test harness.
// It writes enough stderr to fill a pipe before starting its handshake.
#[test]
fn pipe_fixture() {
    if std::env::var_os("PREPARE_PIPE_FIXTURE").is_none() {
        return;
    }
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(10));
        std::process::exit(90);
    });
    io::stderr().write_all(&vec![b'x'; 256 << 10]).unwrap();
    println!();
    for (state, expected) in [
        ("running", "pause"),
        ("paused", "resume"),
        ("running", "cancel"),
    ] {
        println!("PEGASUS_PREPARE_V1 {state} shaders 1 2 0 ok");
        io::stdout().flush().unwrap();
        let mut line = String::new();
        io::stdin().read_line(&mut line).unwrap();
        assert_eq!(line.trim_end(), expected);
    }
    println!("PEGASUS_PREPARE_V1 cancelled shaders 1 2 0 cancelled");
    io::stdout().flush().unwrap();
    std::process::exit(4);
}

#[test]
fn drains_both_pipes_and_delivers_controls_while_backend_waits() {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--exact",
        "shaders::prepare::tests::pipe_fixture",
        "--nocapture",
        "--test-threads=1",
    ])
    .env("PREPARE_PIPE_FIXTURE", "1")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .creation_flags(0x0800_0000);
    let (tx, rx) = mpsc::channel();
    let mut commands = [Control::Pause, Control::Resume, Control::Cancel].into_iter();
    let outcome = drive(&mut cmd, None, rx, |p| {
        if let Some(command) = commands.next() {
            assert_eq!(p.paused, command == Control::Resume);
            tx.send(command).unwrap();
        }
    })
    .unwrap();
    assert_eq!(outcome, Outcome::Cancelled);
    assert_eq!(commands.len(), 0);
}

#[test]
fn resilient_single_recipe_skip_tolerates_isolated_stale_entry_but_rejects_systemic_failures() {
    // The real-world `99672/99672 · 1 failed` bug from 1 stale local created-pipelines.bin entry
    // must resolve cleanly to Ready instead of failing Prepare Game.
    let stale_one = "PEGASUS_PREPARE_V1 partial pipelines 99672 99672 1 build_failed\n";
    assert_eq!(result(stale_one, 3), Outcome::Ready);
    assert_eq!(result(stale_one, 0), INVALID);

    let stale_flush = "PEGASUS_PREPARE_V1 partial flush 99672 99672 3 build_failed\n";
    assert_eq!(result(stale_flush, 3), Outcome::Ready);

    // Small catalogs (< 100 entries) remain strictly zero-tolerance.
    let small_fail = "PEGASUS_PREPARE_V1 partial pipelines 3 3 1 build_failed\n";
    assert!(matches!(result(small_fail, 3), Outcome::Partial(_)));

    // Systemic failures (> 32 or > 0.1%) still report Partial.
    let systemic = "PEGASUS_PREPARE_V1 partial pipelines 99672 99672 500 build_failed\n";
    assert!(matches!(result(systemic, 3), Outcome::Partial(_)));

    // Non-build_failed partial reasons (e.g. missing_shaders / incomplete_catalog) stay Partial.
    let missing = "PEGASUS_PREPARE_V1 partial pipelines 99672 99672 1 missing_shaders\n";
    assert!(matches!(result(missing, 3), Outcome::Partial(_)));

    // Smart Prewarm Tier defaults to Smart and roundtrips all 4 tiers.
    assert_eq!(PrewarmTier::default(), PrewarmTier::Smart);
    for tier in PrewarmTier::ALL {
        assert_eq!(PrewarmTier::parse(Some(tier.as_env())), tier);
        assert!(!tier.label().is_empty());
    }
    assert_eq!(PrewarmTier::parse(None), PrewarmTier::Smart);
}
