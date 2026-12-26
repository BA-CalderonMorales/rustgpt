use std::io::Write;

use llm::{DecodeKnobs, LLM};

use super::{Trace, flags::FlagState, flags_cli, trace_turn};

/// Prompt loop until "exit": the shared chat surface of the training demo
/// and the loaded-model use path. Traced turns capture every decode step;
/// knobbed turns sample through the full stack; the default path uses
/// KV-cached greedy decoding when `kv-cache` is enabled.
pub(crate) fn chat_loop(llm: &mut LLM, trace: &Trace, knobs: &mut DecodeKnobs) {
    // Load feature flags once per session; `/set` refreshes the snapshot.
    let mut flag_state = FlagState::load();

    // Announce interactive mode and active decode posture.
    let mode = if knobs.is_greedy() {
        "greedy"
    } else {
        "sampling"
    };
    println!("\nInteractive mode (decode: {mode})");
    println!("  type a prompt and press Enter; 'exit' quits; '/help' lists commands");
    let mut input = String::new();
    loop {
        // Read the next prompt.
        input.clear();
        print!("\nyou> ");
        let _ = std::io::stdout().flush();

        // End of input (closed pipe) ends the session cleanly instead of
        // spinning on an empty buffer.
        if std::io::stdin().read_line(&mut input).unwrap_or(0) == 0 {
            println!();
            println!("Exiting interactive mode.");
            break;
        }

        // Skip blank lines instead of sending an empty "User: " prompt.
        let trimmed_input = input.trim();
        if trimmed_input.is_empty() {
            continue;
        }

        // The exit words end the session; a leading slash is a command.
        if trimmed_input.eq_ignore_ascii_case("exit") || trimmed_input.eq_ignore_ascii_case("quit")
        {
            println!("Exiting interactive mode.");
            break;
        }
        if let Some(command) = trimmed_input.strip_prefix('/') {
            if command.eq_ignore_ascii_case("exit") || command.eq_ignore_ascii_case("quit") {
                println!("Exiting interactive mode.");
                break;
            }
            handle_command(command, knobs, &mut flag_state);
            continue;
        }

        // Honor raw-prompt (Labs) for base/story models; default keeps 'User: '.
        let formatted_input = if flag_state.enabled("raw-prompt") {
            trimmed_input.to_string()
        } else {
            format!("User: {trimmed_input}")
        };
        let prediction = if trace.on || !knobs.is_greedy() {
            let mut rng = llm::Xorshift::new(llm::seed());
            let (output, steps) = llm.generate_with_steps(
                &formatted_input,
                knobs.temperature,
                knobs.top_p,
                knobs.presence,
                knobs.repetition,
                &mut rng,
            );
            if trace.on {
                trace_turn(llm, &formatted_input, &steps, trace);
            }
            output
        } else if flag_state.enabled("kv-cache") {
            llm.predict_cached(&formatted_input)
        } else {
            llm.predict(&formatted_input)
        };
        println!("model> {}\n", render_answer(&prediction));
    }
}

/// Render the trailing </s> as a clean end-of-answer: the marker ends the
/// generation, it is not part of the text.
pub(crate) fn render_answer(answer: &str) -> String {
    match answer.strip_suffix("</s>") {
        Some(head) => head.trim_end().to_string(),
        None => answer.to_string(),
    }
}

/// Dispatch one slash command. Unknown names and bad values print a
/// friendly error and leave every knob unchanged.
fn handle_command(command: &str, knobs: &mut DecodeKnobs, flag_state: &mut FlagState) {
    let mut parts = command.split_whitespace();
    let name = parts.next().unwrap_or("").to_ascii_lowercase();
    let value = parts.next();

    // Dispatch the command name to its action.
    match name.as_str() {
        "help" => print_help(),
        "config" => print_config(knobs),
        "settings" => print!("{}", flags_cli::format_list()),
        "set" => {
            let state = parts.next();
            match value {
                Some(flag_name) => {
                    let arg = match state {
                        Some("reset") | None => None,
                        other => other,
                    };
                    match flags_cli::apply_change(flag_name, arg) {
                        Ok(msg) => {
                            *flag_state = FlagState::load();
                            println!("{msg}");
                        }
                        Err(msg) => println!("error: {msg}"),
                    }
                }
                None => println!("error: /set needs <flag> on|off|reset"),
            }
        }
        "reset" => {
            knobs.reset();
            println!("Decode knobs reset to greedy.");
            print_config(knobs);
        }
        "temp" | "temperature" => set_knob("temp", value, knobs),
        "top-p" | "presence" | "repetition" => set_knob(&name, value, knobs),
        other => println!("Unknown command '/{other}'. Type /help for the list."),
    }
}

/// Apply one knob set; a rejected value leaves the config untouched.
fn set_knob(name: &str, value: Option<&str>, knobs: &mut DecodeKnobs) {
    let Some(raw) = value else {
        println!("error: /{name} needs a number, e.g. /{name} 0.7");
        return;
    };
    let parsed: f32 = match raw.parse() {
        Ok(parsed) => parsed,
        Err(_) => {
            println!("error: '{raw}' is not a number (config unchanged)");
            return;
        }
    };
    let result = match name {
        "temp" => knobs.set_temperature(parsed),
        "top-p" => knobs.set_top_p(parsed),
        "presence" => knobs.set_presence(parsed),
        _ => knobs.set_repetition(parsed),
    };

    // Success echoes the new config; rejection explains itself.
    match result {
        Ok(()) => print_config(knobs),
        Err(message) => println!("error: {message} (config unchanged)"),
    }
}

fn print_help() {
    println!("Commands (anything else is sent to the model):");
    println!(
        "  /temp <t>        sampling temperature (> 0; 1.0 = unscaled -- greedy while no other knob moves)"
    );
    println!("  /top-p <p>       nucleus mass cutoff ((0, 1]; off by default)");
    println!("  /presence <c>    flat penalty per seen word (>= 0; 0 = off)");
    println!("  /repetition <r>  count-scaled repeat penalty (>= 1; 1 = off)");
    println!("  /config          show the current decode knobs");
    println!("  /settings        show feature and Labs flags");
    println!("  /set <flag> <v>  toggle a flag (on|off|reset)");
    println!("  /reset           restore greedy defaults");
    println!("  /exit            quit the session");
}

fn print_config(knobs: &DecodeKnobs) {
    let mode = if knobs.is_greedy() {
        "greedy"
    } else {
        "sampling"
    };
    println!("config ({mode})");
    println!("  temperature  {}", knobs.temperature);
    println!("  top-p        {}", neutral_off(knobs.top_p, 0.0));
    println!("  presence     {}", neutral_off(knobs.presence, 0.0));
    println!("  repetition   {}", neutral_off(knobs.repetition, 1.0));
}

/// A knob's display value: the neutral setting reads as 'off'.
fn neutral_off(value: f32, neutral: f32) -> String {
    if value == neutral {
        "off".to_string()
    } else {
        format!("{value}")
    }
}
