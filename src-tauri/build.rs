use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=system_audio_capture.swift");
    println!("cargo:rerun-if-env-changed=TARGET");
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    // Keep generated resources under Cargo's ignored target directory so `tauri dev` won't watch them.
    let binary_dir = manifest.join("target").join("voice-bridge-resources");
    let _ = fs::create_dir_all(&binary_dir);
    let helper = binary_dir.join("system-audio-capture");
    let source = manifest.join("system_audio_capture.swift");
    let target = env::var("TARGET").unwrap_or_default();
    let available = if target.contains("apple-darwin") {
        let source_modified = fs::metadata(&source).and_then(|metadata| metadata.modified()).ok();
        let helper_modified = fs::metadata(&helper).and_then(|metadata| metadata.modified()).ok();
        let helper_is_stub = fs::read(&helper)
            .map(|contents| contents.starts_with(b"#!/bin/sh"))
            .unwrap_or(false);
        // Tauri watches bundled resources; rewriting this helper on every build restarts `tauri dev` endlessly.
        let needs_compile = helper_is_stub
            || match (source_modified, helper_modified) {
                (Some(source_time), Some(helper_time)) => source_time > helper_time,
                _ => true,
            };

        if needs_compile {
            // Without a target, swiftc builds for the building machine's macOS only.
            let swift_target = if target.starts_with("aarch64") {
                "arm64-apple-macos14.0"
            } else {
                "x86_64-apple-macos14.0"
            };
            let result = Command::new("xcrun")
                .arg("swiftc")
                .args(["-O", "-target", swift_target])
                .arg(&source)
                .args([
                    "-framework", "ScreenCaptureKit",
                    "-framework", "AVFoundation",
                    "-framework", "CoreMedia",
                    "-framework", "CoreAudio",
                    "-framework", "AppKit",
                    "-framework", "AudioToolbox",
                    "-o",
                ])
                .arg(&helper)
                .status();
            matches!(result, Ok(status) if status.success())
        } else {
            true
        }
    } else {
        false
    };

    if !available {
        let stub = b"#!/bin/sh\necho 'System audio capture is only available in the macOS desktop app with Xcode Command Line Tools installed.' >&2\nexit 78\n";
        let stub_is_current = fs::read(&helper)
            .map(|contents| contents == stub)
            .unwrap_or(false);
        if !stub_is_current {
            let _ = fs::write(&helper, stub);
        }
    }
    #[cfg(unix)]
    if available {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&helper, fs::Permissions::from_mode(0o755));
    }
    println!("cargo:rustc-env=SYSTEM_AUDIO_CAPTURE_AVAILABLE={available}");
    tauri_build::build()
}
