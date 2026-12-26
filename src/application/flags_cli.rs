//! CLI and interactive formatting/persistence for feature and Labs flags.

use super::flags::{REGISTRY, env_var, load_map, parse_switch, resolve, settings_path};

pub(crate) fn format_list() -> String {
    let saved = load_map().unwrap_or_default();
    let mut out = String::from("Features\n");
    for stage in ["stable", "labs"] {
        if stage == "labs" {
            out.push_str("\nLabs (experimental)\n");
        }
        for spec in REGISTRY.iter().filter(|s| s.stage == stage) {
            let (on, src) = resolve(spec, &saved);
            let chip = if on { "on " } else { "off" };
            out.push_str(&format!(
                "  [{chip}]  {:<12}  {}  ({src})\n",
                spec.name, spec.description
            ));
        }
    }
    out
}

pub(crate) fn format_json() -> String {
    let saved = load_map().unwrap_or_default();
    let rows: Vec<serde_json::Value> = REGISTRY
        .iter()
        .map(|spec| {
            let (enabled, source) = resolve(spec, &saved);
            serde_json::json!({
                "name": spec.name,
                "stage": spec.stage,
                "enabled": enabled,
                "default": spec.default,
                "source": source,
                "env": env_var(spec.name),
                "description": spec.description,
            })
        })
        .collect();
    serde_json::json!({ "status": "ok", "flags": rows }).to_string()
}

pub(crate) fn apply_change(name: &str, value: Option<&str>) -> Result<String, String> {
    let Some(spec) = REGISTRY.iter().find(|s| s.name == name) else {
        let names = REGISTRY
            .iter()
            .map(|s| s.name)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!("unknown flag '{name}'; valid flags: {names}"));
    };
    if let Ok(raw) = std::env::var(env_var(spec.name))
        && parse_switch(&raw).is_some()
    {
        return Err(format!(
            "{name} is pinned by {} for this session",
            env_var(spec.name)
        ));
    }
    let Some(path) = settings_path() else {
        return Err("no XDG_CONFIG_HOME or HOME set; cannot save settings".to_string());
    };
    let mut saved = load_map()?;
    let receipt = match value {
        None => {
            saved.remove(name);
            format!(
                "reset {name} to default ({})",
                if spec.default { "on" } else { "off" }
            )
        }
        Some(raw) => {
            let on = parse_switch(raw).ok_or_else(|| "expected on or off".to_string())?;
            saved.insert(name.to_string(), on);
            format!("set {name} {}", if on { "on" } else { "off" })
        }
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(&saved).map_err(|e| e.to_string())?;
    std::fs::write(&path, format!("{json}\n")).map_err(|e| e.to_string())?;
    Ok(format!("{receipt} ({})", path.display()))
}

pub(crate) fn run_settings_cli(args: &[String]) -> i32 {
    let result = match args {
        [] => Ok(format_list()),
        [cmd] if cmd == "list" => Ok(format_list()),
        [cmd] if cmd == "--json" => Ok(format!("{}\n", format_json())),
        [cmd, flag] if cmd == "list" && flag == "--json" => Ok(format!("{}\n", format_json())),
        [cmd] if cmd == "-h" || cmd == "--help" => {
            Ok("Usage: llm settings [list [--json] | set <flag> on|off | reset <flag>]\n".into())
        }
        [cmd, name, state] if cmd == "set" => {
            apply_change(name, Some(state)).map(|s| format!("{s}\n"))
        }
        [cmd, name] if cmd == "reset" => apply_change(name, None).map(|s| format!("{s}\n")),
        _ => Err("usage: llm settings [list [--json] | set <flag> on|off | reset <flag>]".into()),
    };
    match result {
        Ok(text) => {
            print!("{text}");
            0
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            2
        }
    }
}
