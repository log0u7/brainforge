"""Domain packs contribute CLI subcommands through DomainPack.cli()."""

import typer
from typer.testing import CliRunner

from brainforge.cli import _mount_pack_commands
from brainforge.domains import registry
from brainforge.domains.generic import GenericPack

runner = CliRunner()


class _WithCli(GenericPack):
    def cli(self) -> typer.Typer:
        sub = typer.Typer(help="Bespoke commands.", no_args_is_help=True)

        @sub.command("hello")
        def hello() -> None:
            typer.echo("hello from pack")

        return sub


def _assemble(monkeypatch, *packs) -> typer.Typer:
    monkeypatch.setattr(registry, "_PACKS", {p.name: p for p in packs})
    app = typer.Typer()

    @app.command("existing")
    def existing() -> None:
        typer.echo("ok")

    _mount_pack_commands(app)
    return app


def test_pack_cli_mounted_under_pack_name(monkeypatch) -> None:
    app = _assemble(monkeypatch, _WithCli(name="acme", description="d"))
    result = runner.invoke(app, ["acme", "hello"])
    assert result.exit_code == 0
    assert "hello from pack" in result.output


def test_pack_without_cli_adds_nothing(monkeypatch) -> None:
    app = _assemble(monkeypatch, GenericPack(name="plain", description="d"))
    assert [g.name for g in app.registered_groups] == []


def test_pack_name_clash_is_skipped(monkeypatch) -> None:
    app = _assemble(monkeypatch, _WithCli(name="existing", description="d"))
    assert app.registered_groups == []
    assert runner.invoke(app, []).exit_code == 0


def test_ctf_command_comes_from_pack() -> None:
    from brainforge.cli import app

    top = runner.invoke(app, ["ctf", "--help"])
    assert top.exit_code == 0
    assert "enrich-flags" in top.output
    assert "ingest-trajectories" in top.output
    sub = runner.invoke(app, ["ctf", "enrich-flags", "--help"])
    assert sub.exit_code == 0
