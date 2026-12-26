mod application;
mod cli;

fn main() {
    // Instant settings route: no dataset load, leaves CLI contract flags intact.
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.first().map(String::as_str) == Some("settings") {
        std::process::exit(application::run_settings_cli(&raw_args[1..]));
    }

    // The CLI owns every argument: mode, seed, model path, epochs, and the
    // trace flag. Machine modes default to seed 42; a bare interactive run
    // draws a random seed (pass --seed 42 for a reproducible session).
    let mut invocation = cli::parse_invocation();

    // A catalog id becomes its artifact path exactly once, here: loads,
    // interactive's loaded-model check, and save targets all share one
    // real path from this point on.
    application::resolve_model_arg(&mut invocation.model);

    llm::set_seed(invocation.seed);

    // The catalog probe and the guided demo are pure reads: no datasets,
    // no water-cycle model build.
    if matches!(invocation.mode, cli::Mode::Models) {
        application::run_models();
        return;
    }
    if matches!(invocation.mode, cli::Mode::Demo) {
        application::run_demo();
        return;
    }

    // Load water-cycle datasets only when needed: an existing checkpoint
    // serving `--ask`, `--probe`, `--e2e`, or `--tiny --eval` skips disk I/O
    // and works from any directory.
    let checkpoint_ready = invocation
        .model
        .as_deref()
        .is_some_and(|p| std::path::Path::new(p).exists());
    let needs_datasets = match invocation.mode {
        cli::Mode::Ask { .. } | cli::Mode::Probe => false,
        cli::Mode::E2e { .. } => !checkpoint_ready,
        cli::Mode::Eval => !invocation.tiny,
        cli::Mode::Train { .. } => false,
        cli::Mode::Interactive => !checkpoint_ready || invocation.trace,
        cli::Mode::Models | cli::Mode::Demo => false,
    };
    let dataset = if needs_datasets {
        application::load_datasets()
    } else {
        llm::Dataset {
            pretraining_data: Vec::new(),
            chat_training_data: Vec::new(),
        }
    };
    let mut model = application::build_llm(&dataset, &invocation);

    match invocation.mode {
        cli::Mode::Interactive => {
            application::run_interactive(&invocation, &dataset, &mut model);
        }
        _ => {
            application::run_headless(&invocation, &dataset, &mut model);
        }
    }
}
