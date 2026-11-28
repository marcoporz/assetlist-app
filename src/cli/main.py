"""CLI entry point for AssetList."""
from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from ..core.models import (
    AnalysisConfig,
    LLMEngine,
    WhisperModel,
)
from ..core.pipeline import create_pipeline

console = Console()


def progress_callback(message: str, progress: float):
    """Callback for CLI progress (handled by rich Progress context)."""
    # This will be called from the pipeline, but we use rich Progress instead
    pass


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """AssetList - Genera liste della spesa precise per produzione video."""
    pass


@cli.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("--whisper-model", type=click.Choice([m.value for m in WhisperModel]), default="small", help="Modello Whisper")
@click.option("--language", default=None, help="Lingua (auto, it, en, ...)")
@click.option("--device", type=click.Choice(["auto", "cpu", "cuda"]), default="auto", help="Device per Whisper")
@click.option("--compute-type", type=click.Choice(["auto", "int8", "float16", "float32"]), default="auto", help="Compute type")
@click.option("--llm-engine", type=click.Choice([e.value for e in LLMEngine]), default="ollama", help="Motore LLM")
@click.option("--ollama-model", default="llama3.1:8b", help="Modello Ollama")
@click.option("--ollama-host", default="http://localhost:11434", help="Host Ollama")
@click.option("--openai-key", envvar="OPENAI_API_KEY", help="OpenAI API Key")
@click.option("--openai-model", default="gpt-4o-mini", help="Modello OpenAI")
@click.option("--anthropic-key", envvar="ANTHROPIC_API_KEY", help="Anthropic API Key")
@click.option("--anthropic-model", default="claude-3-haiku-20240307", help="Modello Anthropic")
@click.option("--project-name", default=None, help="Nome progetto (default: nome file)")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("projects"), help="Cartella output")
@click.option("--media-index", type=click.Path(path_type=Path), default=None, help="Percorso media/index.json")
@click.option("--no-auto-sync", is_flag=True, help="Disabilita sync automatico media index")
@click.option("--no-json", is_flag=True, help="Non generare JSON")
@click.option("--no-md", is_flag=True, help="Non generare Markdown")
@click.option("--no-csv", is_flag=True, help="Non generare CSV")
def analyze(
    source: Path,
    whisper_model: str,
    language: str | None,
    device: str,
    compute_type: str,
    llm_engine: str,
    ollama_model: str,
    ollama_host: str,
    openai_key: str | None,
    openai_model: str,
    anthropic_key: str | None,
    anthropic_model: str,
    project_name: str | None,
    output_dir: Path,
    media_index: Path | None,
    no_auto_sync: bool,
    no_json: bool,
    no_md: bool,
    no_csv: bool,
):
    """Analizza un file audio/video e genera la lista asset."""
    console.print(f"[bold cyan]AssetList[/bold cyan] - Analisi: [green]{source.name}[/green]")

    config = AnalysisConfig(
        source_path=source,
        whisper_model=WhisperModel(whisper_model),
        language=language if language != "auto" else None,
        device=device,
        compute_type=compute_type,
        llm_engine=LLMEngine(llm_engine),
        ollama_model=ollama_model,
        ollama_host=ollama_host,
        openai_api_key=openai_key,
        openai_model=openai_model,
        anthropic_api_key=anthropic_key,
        anthropic_model=anthropic_model,
        project_name=project_name,
        output_dir=output_dir,
        media_index_path=media_index,
        auto_sync=not no_auto_sync,
        generate_json=not no_json,
        generate_markdown=not no_md,
        generate_csv=not no_csv,
    )

    pipeline = create_pipeline(
        source_path=config.source_path,
        output_dir=config.output_dir,
        project_name=config.project_name,
        whisper_model=config.whisper_model,
        language=config.language,
        llm_engine=config.llm_engine,
        ollama_model=config.ollama_model,
        ollama_host=config.ollama_host,
        openai_api_key=config.openai_api_key,
        anthropic_api_key=config.anthropic_api_key,
        media_index_path=config.media_index_path,
        auto_sync=config.auto_sync,
    )

    # Run with rich progress
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Inizializzazione...", total=100)

        def update_progress(msg: str, pct: float):
            progress.update(task, description=msg, completed=pct * 100)

        pipeline.progress = update_progress  # type: ignore

        try:
            project = pipeline.run()
        except Exception as e:
            console.print(f"[bold red]Errore:[/bold red] {e}")
            sys.exit(1)

    # Summary
    console.print("\n[bold green]✅ Completato![/bold green]")
    console.print(f"Progetto: [cyan]{project.project}[/cyan]")
    console.print(f"Asset totali: {project.summary.get('total_assets', 0)}")
    console.print(f"  ✅ Hai: {project.summary.get('have', 0)}")
    console.print(f"  🔴 Serve: {project.summary.get('need', 0)}")
    console.print(f"  ❓ Senza descrizione: {project.summary.get('missing_descriptions', 0)}")
    console.print(f"  ⭐ Opzionali: {project.summary.get('optional', 0)}")
    console.print(f"\nOutput in: [cyan]{output_dir / project.project}[/cyan]")


@cli.command()
@click.argument("media_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--index-name", default="index.json", help="Nome file indice")
def scan(media_dir: Path, index_name: str):
    """Scansiona una cartella media e crea/aggiorna index.json."""
    from ..core.media_index import MediaIndex

    index_path = media_dir / index_name
    index = MediaIndex(index_path)
    index.scan_directory(media_dir)
    console.print(f"[green]Indice aggiornato:[/green] {index_path} ({len(index._index.get('files', []))} file)")


@cli.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def open_output(project_dir: Path):
    """Apre la cartella output del progetto."""
    import subprocess
    import sys

    if sys.platform == "darwin":
        subprocess.run(["open", str(project_dir)])
    elif sys.platform == "win32":
        import os
        os.startfile(project_dir)
    else:
        subprocess.run(["xdg-open", str(project_dir)])
    console.print(f"[green]Aperto:[/green] {project_dir}")


if __name__ == "__main__":
    cli()