//! Feature flags and user settings: one tiny registry shared by the CLI
//! (`llm settings`) and interactive chat (`/settings`, `/set`). Precedence:
//! env (`RG_FLAG_<NAME>`) -> settings JSON -> default.

use std::{collections::BTreeMap, path::PathBuf};

pub(crate) struct FlagSpec {
    pub name: &'static str,
    pub stage: &'static str,
    pub default: bool,
    pub description: &'static str,
}

pub(crate) const REGISTRY: [FlagSpec; 2] = [
    FlagSpec {
        name: "kv-cache",
        stage: "stable",
        default: true,
        description: "Use KV-cached decoding in greedy interactive chat.",
    },
    FlagSpec {
        name: "raw-prompt",
        stage: "labs",
        default: false,
        description: "Send chat prompts verbatim without the 'User: ' prefix.",
    },
];

/// Cached snapshot of resolved flags so interactive chat never re-reads
/// `settings.json` from disk on every prompt turn.
pub(crate) struct FlagState {
    saved: BTreeMap<String, bool>,
}

impl FlagState {
    pub(crate) fn load() -> Self {
        Self {
            saved: load_map().unwrap_or_default(),
        }
    }

    pub(crate) fn saved(&self) -> &BTreeMap<String, bool> {
        &self.saved
    }

    pub(crate) fn enabled(&self, name: &str) -> bool {
        let Some(spec) = REGISTRY.iter().find(|s| s.name == name) else {
            return false;
        };
        resolve(spec, &self.saved).0
    }
}

pub(crate) fn env_var(name: &str) -> String {
    format!("RG_FLAG_{}", name.replace('-', "_").to_ascii_uppercase())
}

pub(crate) fn settings_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("rustgpt/settings.json"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/rustgpt/settings.json"))
}

pub(crate) fn load_map() -> Result<BTreeMap<String, bool>, String> {
    let Some(path) = settings_path() else {
        return Ok(BTreeMap::new());
    };
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            serde_json::from_str(&text).map_err(|err| format!("invalid {}: {err}", path.display()))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(err) => Err(format!("could not read {}: {err}", path.display())),
    }
}

pub(crate) fn parse_switch(raw: &str) -> Option<bool> {
    match raw.to_ascii_lowercase().as_str() {
        "on" | "1" | "true" => Some(true),
        "off" | "0" | "false" => Some(false),
        _ => None,
    }
}

pub(crate) fn resolve(spec: &FlagSpec, saved: &BTreeMap<String, bool>) -> (bool, &'static str) {
    if let Ok(raw) = std::env::var(env_var(spec.name))
        && let Some(on) = parse_switch(&raw)
    {
        return (on, "env");
    }
    if let Some(&on) = saved.get(spec.name) {
        return (on, "settings");
    }
    (spec.default, "default")
}
