"""AgentMesh CLI -- command-line interface for managing the mesh.

Usage:
    agentmesh init my-agent            Scaffold a new agent file
    agentmesh up                       Start the registry (+ dashboard if available)
    agentmesh call <capability> --input '{"...": "..."}'   Invoke a capability
    agentmesh registry start           Start the registry server
    agentmesh agent list               List all registered agents
    agentmesh demo run                 Run the end-to-end demo
    agentmesh demo run --query "..."   Run demo with a custom query
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys

import click
import httpx
from rich import box
from rich.console import Console
from rich.json import JSON
from rich.panel import Panel
from rich.table import Table

console = Console()

REGISTRY_URL = os.environ.get("REGISTRY_URL", "http://localhost:8080")
QUICKSTART_REGISTRY_URL = os.environ.get("REGISTRY_URL", "http://localhost:8000")


@click.group()
def main():
    """AgentMesh -- peer-to-peer agent discovery and communication network."""


# ---------------------------------------------------------------------------
# Quickstart commands: init / up / call
# ---------------------------------------------------------------------------

def _to_snake_case(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_")
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    return s.lower() or "my_agent"


@main.command("init")
@click.argument("name")
def init(name: str):
    """Scaffold a new agent file from a template.

    Args:
        name: Agent name, used to derive the capability name and filename.
    """
    from .templates import AGENT_TEMPLATE

    snake_name = _to_snake_case(name)
    filename = f"{snake_name}.py"

    if os.path.exists(filename):
        console.print(f"[red]{filename} already exists -- refusing to overwrite.[/]")
        raise SystemExit(1)

    content = AGENT_TEMPLATE.format(
        title=name.replace("_", " ").replace("-", " ").title(),
        filename=filename,
        snake_name=snake_name,
    )
    with open(filename, "w") as f:
        f.write(content)

    console.print(f"[green]Created {filename}[/]")
    console.print(
        "\n[bold]Next steps:[/]\n"
        f"  1. [cyan]agentmesh up[/]                          # start the registry\n"
        f"  2. [cyan]python {filename}[/]                     # run your agent\n"
        f"  3. [cyan]agentmesh call {snake_name} --input "
        f"""'{{"text": "hi"}}'[/]   # test it"""
    )


@main.command("up")
@click.option("--port", default=8000, type=int, help="Registry port (default: 8000)")
@click.option("--no-dashboard", is_flag=True, default=False, help="Skip launching the dashboard")
def up(port: int, no_dashboard: bool):
    """Start the registry (and dashboard, if available) with one command."""
    console.print(f"[cyan]Starting AgentMesh registry on 0.0.0.0:{port}...[/]")
    console.print(f"[dim]export REGISTRY_URL=http://localhost:{port}[/]\n")

    registry_cmd = [
        sys.executable, "-m", "uvicorn",
        "mesh.registry:app",
        "--host", "0.0.0.0",
        "--port", str(port),
    ]
    procs: list[subprocess.Popen] = []
    try:
        procs.append(subprocess.Popen(registry_cmd))

        if not no_dashboard:
            import pathlib

            dashboard_dir = pathlib.Path(__file__).parent.parent / "dashboard"
            if (dashboard_dir / "package.json").exists() and shutil.which("npm"):
                try:
                    procs.append(
                        subprocess.Popen(["npm", "run", "dev"], cwd=str(dashboard_dir))
                    )
                    console.print("[cyan]Dashboard starting in dashboard/ (npm run dev)[/]")
                except Exception as e:
                    console.print(f"[yellow]Could not start dashboard: {e}[/]")
            else:
                console.print("[dim]Dashboard not available (no dashboard/package.json or npm) -- skipping.[/]")

        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        console.print("\n[cyan]Shutting down...[/]")
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


@main.command("call")
@click.argument("capability_name")
@click.option("--input", "input_json", default="{}", help="JSON input for the capability")
@click.option("--registry-url", default=QUICKSTART_REGISTRY_URL, envvar="REGISTRY_URL")
@click.option("--policy", default=None, help="Routing policy preset: balanced/quality/cost/speed")
@click.option("--min-trust", default=0.0, type=float, help="Minimum trust score filter")
@click.option("--deadline-ms", default=30000, type=int, help="Task deadline in milliseconds")
def call(
    capability_name: str,
    input_json: str,
    registry_url: str,
    policy: str | None,
    min_trust: float,
    deadline_ms: int,
):
    """Invoke a capability on the mesh from the terminal.

    Args:
        capability_name: Name of the capability to call.
        input_json: JSON-encoded input data.
        registry_url: Registry URL.
        policy: Optional routing policy preset.
        min_trust: Minimum trust score filter.
        deadline_ms: Task deadline in milliseconds.
    """
    try:
        input_data = json.loads(input_json)
    except json.JSONDecodeError as e:
        console.print(f"[red]Invalid JSON for --input: {e}[/]")
        raise SystemExit(2) from e

    from sdk.client import MeshClient

    async def _run():
        client = MeshClient(registry_url=registry_url)
        return await client.run(
            capability_name,
            input_data,
            policy=policy,
            min_trust=min_trust,
            deadline_ms=deadline_ms,
        )

    try:
        result = asyncio.run(_run())
    except Exception as e:
        console.print(f"[red]Call failed: {e}[/]")
        raise SystemExit(1) from e

    status_color = "green" if result.status == "completed" else "red"
    console.print(
        Panel(
            f"[bold]{result.status}[/] · executor={result.executor_id} · "
            f"{result.execution_time_ms}ms",
            title="Result",
            border_style=status_color,
        )
    )
    console.print(JSON.from_data(result.output))

    if result.status != "completed":
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Registry commands
# ---------------------------------------------------------------------------

@main.group()
def registry():
    """Manage the AgentMesh registry."""


@registry.command("start")
@click.option("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
@click.option("--port", default=8080, type=int, help="Bind port (default: 8080)")
@click.option("--reload", is_flag=True, default=False, help="Enable auto-reload")
@click.option(
    "--log-level",
    default=os.environ.get("LOG_LEVEL", "info").lower(),
    type=click.Choice(["debug", "info", "warning", "error"]),
    help="Uvicorn log level",
)
def registry_start(host: str, port: int, reload: bool, log_level: str):
    """Start the AgentMesh registry server with uvicorn.

    Args:
        host: Interface to bind.
        port: Port to listen on.
        reload: Enable hot reload (development only).
        log_level: Uvicorn log verbosity.
    """
    console.print(f"[cyan]Starting AgentMesh registry on {host}:{port}...[/]")
    cmd = [
        sys.executable, "-m", "uvicorn",
        "mesh.registry:app",
        "--host", host,
        "--port", str(port),
        "--log-level", log_level,
    ]
    if reload:
        cmd.append("--reload")
    subprocess.run(cmd)


# ---------------------------------------------------------------------------
# Agent commands
# ---------------------------------------------------------------------------

@main.group()
def agent():
    """Inspect agents registered on the mesh."""


@agent.command("list")
@click.option(
    "--registry-url",
    default=REGISTRY_URL,
    envvar="REGISTRY_URL",
    help="Registry URL (default: http://localhost:8080)",
)
@click.option(
    "--status",
    type=click.Choice(["all", "healthy", "degraded", "offline"]),
    default="all",
    help="Filter by agent status",
)
def agent_list(registry_url: str, status: str):
    """List all agents registered on the mesh.

    Args:
        registry_url: URL of the registry service.
        status: Status filter.
    """
    async def _fetch():
        async with httpx.AsyncClient() as client:
            try:
                resp = await client.get(f"{registry_url}/agents", timeout=10)
                resp.raise_for_status()
                return resp.json()
            except httpx.ConnectError:
                console.print(f"[red]Cannot connect to registry at {registry_url}[/]")
                return []

    agents = asyncio.run(_fetch())

    if status != "all":
        agents = [a for a in agents if a["manifest"]["status"] == status or a["status"] == status]

    if not agents:
        console.print("[yellow]No agents found.[/]")
        return

    table = Table(
        title=f"[bold cyan]Registered Agents ({len(agents)} total)[/]",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("ID", style="dim font-mono", min_width=20)
    table.add_column("Name", style="cyan", min_width=18)
    table.add_column("Status", justify="center", min_width=10)
    table.add_column("Trust", justify="right", min_width=8)
    table.add_column("Capabilities", min_width=20)
    table.add_column("Tags", style="dim", min_width=16)

    for rec in agents:
        m = rec["manifest"]
        agent_status = rec.get("status", "unknown")
        status_display = {
            "healthy": "[green]healthy[/]",
            "degraded": "[yellow]degraded[/]",
            "offline": "[red]offline[/]",
        }.get(agent_status, agent_status)

        cap_names = ", ".join(c["name"] for c in m.get("capabilities", []))
        tags = ", ".join(m.get("tags", []))
        trust = f"{rec.get('trust_score', 0):.2f}"

        table.add_row(
            m["agent_id"][:22],
            m["name"],
            status_display,
            trust,
            cap_names[:30] or "[dim]none[/]",
            tags[:20] or "[dim]none[/]",
        )

    console.print(table)

    # Summary
    healthy = sum(1 for a in agents if a.get("status") == "healthy")
    console.print(
        f"\n[dim]{healthy}/{len(agents)} healthy | "
        f"Avg trust: {sum(a.get('trust_score', 0) for a in agents)/len(agents):.2f}[/]"
    )


# ---------------------------------------------------------------------------
# Demo commands
# ---------------------------------------------------------------------------

@main.group()
def demo():
    """Run the AgentMesh end-to-end demonstration."""


@demo.command("run")
@click.option(
    "--query",
    default=(
        "Write a competitive analysis of LangChain vs CrewAI vs AutoGen for building "
        "multi-agent systems. Include code examples showing how each framework handles "
        "tool calling."
    ),
    help="Research query to submit to the mesh",
)
def demo_run(query: str):
    """Start all agents and run a live multi-agent research task.

    Args:
        query: The research task to submit.
    """
    # Import here to avoid importing demo.py's subprocess logic at module load
    import importlib.util
    import pathlib

    demo_path = pathlib.Path(__file__).parent.parent / "demo.py"
    spec = importlib.util.spec_from_file_location("demo", demo_path)
    demo_module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(demo_module)  # type: ignore[union-attr]

    asyncio.run(demo_module.run_demo(query))
