import typer

from brainforge.cli import (
    abliterate_cmd,
    config_cmd,
    dataset_cmd,
    models_cmd,
    ops_cmd,
    pipeline_cmd,
    providers_cmd,
    quickstart_cmd,
    rag_cmd,
    roles_cmd,
    teacher_cmd,
    train_cmd,
)
from brainforge.domains import registry

app = typer.Typer(
    name="brainforge",
    help=(
        "Build security & coding datasets with multi-teacher LLM pipelines"
        " and train small local models."
    ),
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

for sub_app, name, help_text in [
    (config_cmd, "config", "Configuration utilities."),
    (models_cmd, "models", "Model registry operations."),
    (roles_cmd, "roles", "Role inspection."),
    (teacher_cmd, "teacher", "Run teachers on cases."),
    (pipeline_cmd, "pipeline", "Run dataset generation pipelines."),
    (providers_cmd, "providers", "Provider diagnostics (logprobs probe)."),
    (rag_cmd, "rag", "Local RAG index and search."),
    (dataset_cmd, "dataset", "Dataset utilities."),
    (
        train_cmd,
        "train",
        "Training: prepare datasets, run QLoRA or full fine-tuning, evaluate, export.",
    ),
    (abliterate_cmd, "abliterate", "Abliteration: remove refusal directions (experimental)."),
    (ops_cmd, "ops", "Run-state and log inspection."),
    (quickstart_cmd, "quickstart", "One-shot: cases -> distilled dataset -> trained student."),
]:
    app.add_typer(sub_app.app, name=name, help=help_text)


def _mount_pack_commands(target: typer.Typer) -> None:
    """Mount each registered pack's optional ``cli()`` app under its name."""
    taken = {info.name for info in target.registered_groups} | {
        info.name for info in target.registered_commands if info.name
    }
    for pack in registry.all_packs():
        pack_app = pack.cli()
        if pack_app is None or pack.name in taken:
            continue
        help_text = pack_app.info.help or pack.description
        target.add_typer(pack_app, name=pack.name, help=help_text)
        taken.add(pack.name)


_mount_pack_commands(app)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
