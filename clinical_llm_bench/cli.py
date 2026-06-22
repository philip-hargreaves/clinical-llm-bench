""" bench CLI - run benchmark tracks defined in bench.yaml """

import json
import logging
from pathlib import Path
from typing import Optional

import typer

import clinical_llm_bench.runners  # noqa: F401  (imports populate the runner registry)
from clinical_llm_bench import config, discovery, registry, results

app = typer.Typer(
    help="Configurable benchmark CLI for on-device (OpenVINO) clinical LLMs.",
    no_args_is_help=True,
)
list_app = typer.Typer(help="List models, task presets, or tracks.", no_args_is_help=True)
app.add_typer(list_app, name="list")
models_app = typer.Typer(help="Discover models on disk.", no_args_is_help=True)
app.add_typer(models_app, name="models")

CONFIG_OPT = typer.Option("bench.yaml", "--config", help="Path to bench.yaml.")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )


def _load(config_path: Path) -> config.BenchConfig:
    """Load config, turning config errors into a clean CLI exit."""
    try:
        return config.load(config_path)
    except (FileNotFoundError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


def _print_results(res: dict) -> None:
    for task, m in res.items():
        acc = m.get("acc,none", m.get("acc"))
        if acc is None:
            typer.echo(f"  {task:34s} (no acc)")
            continue
        line = f"  {task:34s} {acc * 100:5.1f}"
        stderr = m.get("acc_stderr,none")
        if stderr is not None:
            line += f" +/- {stderr * 100:.1f}"
        typer.echo(line)


@app.command()
def run(
    model: str = typer.Argument(..., help="Model name from bench.yaml."),
    track: str = typer.Option("knowledge", help="Benchmark track to run."),
    tasks: str = typer.Option("med9", help="Task preset name, or comma-separated task ids."),
    batch: Optional[int] = typer.Option(None, help="Override the resolved batch size."),
    device: Optional[str] = typer.Option(None, help="Override device (CPU, GPU.0, NPU)."),
    num_fewshot: Optional[int] = typer.Option(None, "--num-fewshot", help="Override shot count."),
    config_path: Path = CONFIG_OPT,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show info logs."),
):
    """Run a benchmark track for one model and save the results."""
    _setup_logging(verbose)
    cfg = _load(config_path)
    try:
        model_cfg = config.get_model(cfg, model)
        run_obj = registry.get(track)
    except KeyError as e:
        typer.secho(e.args[0], fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    spec = tasks.split(",") if "," in tasks else tasks
    task_list = config.resolve_tasks(cfg, spec)
    batch = config.resolve_batch(cfg, model_cfg, batch)
    device = device or cfg.device
    num_fewshot = num_fewshot if num_fewshot is not None else cfg.num_fewshot

    typer.echo(
        f"Running {track} | {model_cfg.name} on {device} | "
        f"{len(task_list)} task(s), batch {batch}, {num_fewshot}-shot"
    )
    res = run_obj.run(model_cfg, task_list, batch, device, num_fewshot)

    path = results.save(res, cfg.results_dir, model_cfg.name, track)
    typer.echo("\nResults:")
    _print_results(res)
    typer.secho(f"\nSaved -> {path}", fg=typer.colors.GREEN)


@app.command()
def show(path: Path = typer.Argument(..., help="Path to a results JSON file.")):
    """Pretty-print a saved results JSON file."""
    if not path.is_file():
        typer.secho(f"file not found: {path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    _print_results(json.loads(path.read_text(encoding="utf-8")))


@list_app.command("models")
def list_models(config_path: Path = CONFIG_OPT):
    """List the models defined in bench.yaml."""
    cfg = _load(config_path)
    for name, m in cfg.models.items():
        contam = f"  contaminated={','.join(m.contaminated)}" if m.contaminated else ""
        typer.echo(f"{name:18s} role={m.role:10s} {m.path}{contam}")


@list_app.command("tasks")
def list_tasks(config_path: Path = CONFIG_OPT):
    """List task presets and the tasks they expand to."""
    cfg = _load(config_path)
    for name, task_ids in cfg.task_presets.items():
        typer.echo(f"{name:10s} {', '.join(task_ids)}")


@list_app.command("tracks")
def list_tracks():
    """List the registered benchmark tracks."""
    for name in sorted(registry.RUNNERS):
        typer.echo(name)


@models_app.command("scan")
def models_scan(config_path: Path = CONFIG_OPT):
    """Scan model_dirs for OpenVINO models."""
    cfg = _load(config_path)
    found = discovery.scan(cfg.model_dirs)
    if not found:
        dirs = ", ".join(cfg.model_dirs) or "(none configured)"
        typer.echo(f"No models found in: {dirs}")
        return
    # match annotated models by path (yaml uses short aliases, discovery uses folder names)
    alias_by_path = {str(Path(m.path)): name for name, m in cfg.models.items()}
    for dm in found:
        vocab = str(dm.vocab) if dm.vocab is not None else "?"
        alias = alias_by_path.get(str(Path(dm.path)))
        tag = f"  [bench.yaml: {alias}]" if alias else ""
        typer.echo(f"{dm.name:24s} vocab={vocab:8s} {dm.arch or '':28s} {dm.path}{tag}")


@models_app.command("dirs")
def models_dirs(config_path: Path = CONFIG_OPT):
    """Show the configured model directories."""
    cfg = _load(config_path)
    if not cfg.model_dirs:
        typer.echo("No model_dirs configured in bench.yaml.")
        return
    for d in cfg.model_dirs:
        missing = "" if Path(d).is_dir() else "  (missing)"
        typer.echo(f"{d}{missing}")


@app.command()
def tui(config_path: Path = CONFIG_OPT):
    """Launch the interactive model browser."""
    from clinical_llm_bench.tui import ModelBrowser  # import here to keep other commands light

    ModelBrowser(str(config_path)).run()


if __name__ == "__main__":
    app()
