#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{
    path::BaseDirectory, AppHandle, Emitter, Manager, PhysicalPosition, RunEvent, State,
    WindowEvent,
};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

// Not CmdOrCtrl+Shift+M: Discord and Teams already use that to mute.
const MUTE_SHORTCUT: &str = "CmdOrCtrl+Alt+Shift+M";

#[derive(Default)]
struct MicMute {
    muted: AtomicBool,
    shortcut_registered: AtomicBool,
}

fn set_muted(app: &AppHandle, muted: bool) {
    app.state::<MicMute>().muted.store(muted, Ordering::SeqCst);
    let _ = app.emit("mic-mute-changed", muted);
}

#[tauri::command]
fn set_mic_muted(app: AppHandle, muted: bool) {
    set_muted(&app, muted);
}

/// Returns (muted, global shortcut is registered).
#[tauri::command]
fn mic_mute_state(state: State<'_, MicMute>) -> (bool, bool) {
    (
        state.muted.load(Ordering::SeqCst),
        state.shortcut_registered.load(Ordering::SeqCst),
    )
}

// `uv run` starts Python as a child, so killing only `uv` would orphan the API.
#[cfg(unix)]
fn kill_tree(child: &mut Child) {
    let table = Command::new("ps")
        .args(["-A", "-o", "pid=,ppid="])
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
        .unwrap_or_default();
    let pairs: Vec<(u32, u32)> = table
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            Some((fields.next()?.parse().ok()?, fields.next()?.parse().ok()?))
        })
        .collect();
    let mut tree = vec![child.id()];
    let mut index = 0;
    while index < tree.len() {
        let parent = tree[index];
        tree.extend(pairs.iter().filter(|pair| pair.1 == parent).map(|pair| pair.0));
        index += 1;
    }
    let signal = |name: &str, pid: u32| {
        Command::new("kill")
            .args([name, &pid.to_string()])
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    };
    for &pid in &tree {
        signal("-TERM", pid);
    }
    for _ in 0..20 {
        let exited = matches!(child.try_wait(), Ok(Some(_)));
        if exited && !tree[1..].iter().any(|&pid| signal("-0", pid)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    for &pid in &tree[1..] {
        signal("-KILL", pid);
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(windows)]
fn kill_tree(child: &mut Child) {
    use std::os::windows::process::CommandExt;
    let _ = Command::new("taskkill")
        .args(["/PID", &child.id().to_string(), "/T", "/F"])
        .creation_flags(0x08000000) // CREATE_NO_WINDOW
        .status();
    let _ = child.kill();
    let _ = child.wait();
}

struct ChildProcesses {
    backend: Mutex<Vec<Child>>,
    system_audio: Mutex<Option<Child>>,
}

fn system_audio_helper_path(app: &AppHandle) -> Result<PathBuf, String> {
    if env!("SYSTEM_AUDIO_CAPTURE_AVAILABLE") != "true" {
        return Err(
            "Computer audio capture could not be built. Install Xcode Command Line Tools and rebuild Voice Bridge.".to_string(),
        );
    }
    let resource_path = app
        .path()
        .resolve("binaries/system-audio-capture", BaseDirectory::Resource)
        .ok();
    let development_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("voice-bridge-resources")
        .join("system-audio-capture");
    let helper = resource_path
        .filter(|path| path.is_file())
        .unwrap_or(development_path);
    if !helper.is_file() {
        return Err(
            "The computer audio capture helper is missing. Rebuild Voice Bridge.".to_string(),
        );
    }
    Ok(helper)
}

/// The Python runtime and app code shipped inside an installed build.
struct Bundled {
    python: PathBuf,
    root: PathBuf,
}

fn bundled_backend(app: &AppHandle) -> Option<Bundled> {
    if cfg!(debug_assertions) {
        return None;
    }
    let root = app.path().resolve("backend", BaseDirectory::Resource).ok()?;
    let python = if cfg!(windows) {
        root.join("python").join("python.exe")
    } else {
        root.join("python").join("bin").join("python3")
    };
    python.is_file().then_some(Bundled { python, root })
}

/// Runs a module with the shipped Python, keeping every write in the app data folder.
fn bundled_command(app: &AppHandle, bundled: &Bundled, module: &str) -> Result<Command, String> {
    let data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not find the app data folder: {error}"))?;
    std::fs::create_dir_all(&data)
        .map_err(|error| format!("Could not create the app data folder: {error}"))?;
    let mut command = Command::new(&bundled.python);
    command
        .current_dir(&bundled.root)
        .args(["-m", module])
        .env("VOICE_BRIDGE_DATA_DIR", data)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    Ok(command)
}

#[cfg(target_os = "windows")]
fn windows_audio_command(app: &AppHandle) -> Result<Command, String> {
    use std::os::windows::process::CommandExt;
    if let Some(bundled) = bundled_backend(app) {
        return bundled_command(app, &bundled, "app.windows_audio_capture");
    }
    let root = project_root();
    let python = root.join(".venv").join("Scripts").join("python.exe");
    if !python.is_file() {
        return Err("The Python environment is missing. Start Voice Bridge with uv first.".to_string());
    }
    let mut command = Command::new(python);
    command.current_dir(root).args(["-m", "app.windows_audio_capture"]);
    command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    Ok(command)
}

#[tauri::command]
fn list_audio_outputs(app: AppHandle) -> Result<String, String> {
    #[cfg(target_os = "macos")]
    {
        let helper = system_audio_helper_path(&app)?;
        let output = Command::new(helper)
            .arg("--list-outputs")
            .output()
            .map_err(|error| format!("Could not list audio outputs: {error}"))?;
        if !output.status.success() {
            return Err("Could not identify the current audio output.".to_string());
        }
        return String::from_utf8(output.stdout)
            .map_err(|_| "Audio output details could not be read.".to_string());
    }
    #[cfg(target_os = "windows")]
    {
        let output = windows_audio_command(&app)?.arg("--list-outputs").output()
            .map_err(|error| format!("Could not list audio outputs: {error}"))?;
        if !output.status.success() {
            return Err("Could not identify the current audio output.".to_string());
        }
        return String::from_utf8(output.stdout)
            .map_err(|_| "Audio output details could not be read.".to_string());
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = app;
        Err("Audio output detection is available on macOS and Windows.".to_string())
    }
}

#[tauri::command]
fn start_system_audio_capture(
    app: AppHandle,
    state: State<'_, ChildProcesses>,
    direction: String,
) -> Result<(), String> {
    if !matches!(direction.as_str(), "both" | "en" | "zh" | "en-ru" | "ru-en") {
        return Err("Choose a valid translation direction first.".to_string());
    }
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        #[cfg(target_os = "macos")]
        let mut command = Command::new(system_audio_helper_path(&app)?);
        #[cfg(target_os = "windows")]
        let mut command = windows_audio_command(&app)?;

        let mut capture = state
            .system_audio
            .lock()
            .map_err(|_| "Computer audio capture is busy.".to_string())?;
        if let Some(mut previous) = capture.take() {
            let _ = previous.kill();
            let _ = previous.wait();
        }
        let url = format!("ws://127.0.0.1:8765/ws/live-audio?source=system&direction={direction}");
        let mut child = command.arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("Could not start computer audio capture: {error}"))?;
        if let Some(stderr) = child.stderr.take() {
            let app = app.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().flatten() {
                    let _ = app.emit("system-audio-capture-log", line);
                }
            });
        }
        *capture = Some(child);
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (app, state);
        Err("Computer audio capture is available on macOS and Windows.".to_string())
    }
}

#[tauri::command]
fn stop_system_audio_capture(state: State<'_, ChildProcesses>) -> Result<(), String> {
    let mut capture = state
        .system_audio
        .lock()
        .map_err(|_| "Computer audio capture is busy.".to_string())?;
    if let Some(mut child) = capture.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    Ok(())
}

#[tauri::command]
fn open_main_window(app: AppHandle) -> Result<(), String> {
    let window = app
        .get_webview_window("main")
        .ok_or_else(|| "The Voice Bridge window is unavailable.".to_string())?;
    window.unminimize().map_err(|error| error.to_string())?;
    window.show().map_err(|error| error.to_string())?;
    window.set_focus().map_err(|error| error.to_string())
}

#[tauri::command]
fn show_menu_bar_controls(app: AppHandle) -> Result<(), String> {
    if app.get_webview_window("menubar").is_none() {
        return Err("The menu bar controls are unavailable.".to_string());
    }
    show_menu_window(&app, None);
    Ok(())
}

#[tauri::command]
fn hide_menu_window(app: AppHandle) -> Result<(), String> {
    let window = app
        .get_webview_window("menubar")
        .ok_or_else(|| "The menu bar controls are unavailable.".to_string())?;
    window.hide().map_err(|error| error.to_string())
}

#[tauri::command]
fn quit_app(app: AppHandle) {
    app.exit(0);
}

struct TrayMenu {
    show: MenuItem<tauri::Wry>,
    open: MenuItem<tauri::Wry>,
    quit: MenuItem<tauri::Wry>,
}

/// The interface owns the translations, so it sends the menu text for the chosen language.
#[tauri::command]
fn set_tray_labels(
    app: AppHandle,
    show: String,
    open: String,
    quit: String,
) -> Result<(), String> {
    let menu = app
        .try_state::<TrayMenu>()
        .ok_or_else(|| "The menu bar controls are unavailable.".to_string())?;
    for (item, label) in [(&menu.show, show), (&menu.open, open), (&menu.quit, quit)] {
        item.set_text(label).map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn show_menu_window(app: &AppHandle, tray_rect: Option<tauri::Rect>) {
    let Some(window) = app.get_webview_window("menubar") else {
        return;
    };

    if let Some(rect) = tray_rect {
        let scale_factor = window.scale_factor().unwrap_or(1.0);
        let tray_position: PhysicalPosition<f64> = rect.position.to_physical(scale_factor);
        let tray_size = rect.size.to_physical::<f64>(scale_factor);
        if let Ok(window_size) = window.outer_size() {
            let mut x =
                tray_position.x.round() as i32 + tray_size.width as i32 - window_size.width as i32;
            let mut y = tray_position.y.round() as i32 + tray_size.height as i32;

            if let Ok(Some(monitor)) = app.monitor_from_point(tray_position.x, tray_position.y) {
                let area = monitor.work_area();
                let max_x = area.position.x + area.size.width as i32 - window_size.width as i32;
                let max_y = area.position.y + area.size.height as i32 - window_size.height as i32;
                x = x.clamp(area.position.x, max_x.max(area.position.x));
                y = y.clamp(area.position.y, max_y.max(area.position.y));
            }
            let _ = window.set_position(PhysicalPosition::new(x, y));
        }
    } else if let Ok(Some(monitor)) = app.primary_monitor() {
        if let Ok(window_size) = window.outer_size() {
            let area = monitor.work_area();
            let x = (area.position.x + area.size.width as i32 - window_size.width as i32 - 12)
                .max(area.position.x);
            let y = (area.position.y + 12).min(
                (area.position.y + area.size.height as i32 - window_size.height as i32)
                    .max(area.position.y),
            );
            let _ = window.set_position(PhysicalPosition::new(x, y));
        }
    }

    let _ = window.show();
    let _ = window.set_focus();
}

fn build_tray(app: &mut tauri::App) -> tauri::Result<()> {
    let show_controls = MenuItem::with_id(
        app,
        "show-controls",
        "Show listening controls",
        true,
        None::<&str>,
    )?;
    let open_app = MenuItem::with_id(app, "open-app", "Open Voice Bridge", true, None::<&str>)?;
    let separator = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, "quit", "Quit Voice Bridge", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_controls, &open_app, &separator, &quit])?;

    let mut tray = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("Voice Bridge")
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "show-controls" => show_menu_window(app, None),
            "open-app" => {
                let _ = open_main_window(app.clone());
            }
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                rect,
                ..
            } = event
            {
                show_menu_window(tray.app_handle(), Some(rect));
            }
        });

    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    app.manage(TrayMenu {
        show: show_controls,
        open: open_app,
        quit,
    });
    Ok(())
}

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../")
}

fn uv_command() -> Option<PathBuf> {
    let command = if cfg!(windows) { "uv.exe" } else { "uv" };
    if Command::new(command).arg("--version").output().is_ok() {
        return Some(PathBuf::from(command));
    }
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE")
    } else {
        std::env::var_os("HOME")
    };
    let mut candidates = Vec::new();
    if let Some(home) = home {
        candidates.push(PathBuf::from(home).join(".local").join("bin").join(command));
    }
    if cfg!(target_os = "macos") {
        candidates.extend([
            PathBuf::from("/opt/homebrew/bin/uv"),
            PathBuf::from("/usr/local/bin/uv"),
        ]);
    }
    candidates.into_iter().find(|candidate| candidate.is_file())
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(MicMute::default())
        .invoke_handler(tauri::generate_handler![
            list_audio_outputs,
            start_system_audio_capture,
            stop_system_audio_capture,
            open_main_window,
            show_menu_bar_controls,
            hide_menu_window,
            quit_app,
            set_mic_muted,
            mic_mute_state,
            set_tray_labels
        ])
        .on_window_event(|window, event| match event {
            WindowEvent::CloseRequested { api, .. } if window.label() == "main" => {
                api.prevent_close();
                let _ = window.hide();
            }
            WindowEvent::CloseRequested { api, .. } if window.label() == "menubar" => {
                api.prevent_close();
                window.app_handle().exit(0);
            }
            _ => {}
        })
        .setup(|app| {
            #[cfg(target_os = "macos")]
            let _ = app
                .handle()
                .set_activation_policy(tauri::ActivationPolicy::Accessory);

            let root = project_root();
            let mut children = Vec::new();
            let backend_child = if let Some(bundled) = bundled_backend(app.handle()) {
                let mut command = bundled_command(app.handle(), &bundled, "uvicorn")?;
                let data = app.path().app_data_dir()?;
                let log = std::fs::File::create(data.join("backend.log"))?;
                command
                    .args(["app.api:app", "--host", "127.0.0.1", "--port", "8765"])
                    .stdout(Stdio::null())
                    .stderr(log)
                    .spawn()
                    .ok()
            } else if let Some(uv) = uv_command() {
                Command::new(uv)
                    .args([
                        "run",
                        "--extra",
                        "desktop",
                        "--extra",
                        "local-cpu",
                        "--extra",
                        "convert",
                        "python",
                        "-m",
                        "uvicorn",
                        "app.api:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8765",
                    ])
                    .current_dir(&root)
                    .stdout(Stdio::null())
                    .stderr(Stdio::inherit())
                    .spawn()
                    .ok()
            } else {
                let python = if cfg!(windows) {
                    root.join(".venv").join("Scripts").join("python.exe")
                } else {
                    root.join(".venv").join("bin").join("python")
                };
                Command::new(python)
                    .args([
                        "-m",
                        "uvicorn",
                        "app.api:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8765",
                    ])
                    .current_dir(&root)
                    .stdout(Stdio::null())
                    .stderr(Stdio::inherit())
                    .spawn()
                    .ok()
            };
            if let Some(child) = backend_child {
                children.push(child);
            } else {
                eprintln!("Could not launch the Python API. Install uv or run `uv sync` first.");
            }
            app.manage(ChildProcesses {
                backend: Mutex::new(children),
                system_audio: Mutex::new(None),
            });
            build_tray(app)?;
            let registered = app.global_shortcut().on_shortcut(MUTE_SHORTCUT, |app, _, event| {
                if event.state == ShortcutState::Pressed {
                    set_muted(app, !app.state::<MicMute>().muted.load(Ordering::SeqCst));
                }
            });
            match registered {
                Ok(()) => app
                    .state::<MicMute>()
                    .shortcut_registered
                    .store(true, Ordering::SeqCst),
                Err(error) => eprintln!("Could not register {MUTE_SHORTCUT}: {error}"),
            }
            if let Some(main) = app.handle().get_webview_window("main") {
                main.show()?;
                main.set_focus()?;
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Tauri application");

    app.run(|app: &AppHandle, event: RunEvent| {
        if let RunEvent::Exit = event {
            if let Some(state) = app.try_state::<ChildProcesses>() {
                if let Ok(mut capture) = state.system_audio.lock() {
                    if let Some(mut child) = capture.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
                if let Ok(mut children) = state.backend.lock() {
                    for child in children.iter_mut() {
                        kill_tree(child);
                    }
                }
            }
        }
    });
}
