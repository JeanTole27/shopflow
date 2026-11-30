"""Consola interactiva de ShopFlow (menú de pasos, sin flags).

    uv run shopflow

La consola es solo una interfaz sobre `SupportService` / `Runtime`; una futura
interfaz HTTP reutilizaría el mismo núcleo sin cambiar el grafo.
"""

from __future__ import annotations

import asyncio
import getpass
import re
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm as _RichConfirm
from rich.prompt import Prompt
from rich.table import Table

console = Console()


class Confirm(_RichConfirm):
    """Confirmación en español: acepta s/n (y también y/yes/si/sí/no)."""

    choices = ["s", "n"]
    validate_error_message = "[prompt.invalid]Responde s o n"

    def process_response(self, value: str) -> bool:
        value = value.strip().lower()
        if value in {"s", "si", "sí", "y", "yes"}:
            return True
        if value in {"n", "no"}:
            return False
        from rich.prompt import InvalidResponse

        raise InvalidResponse(self.validate_error_message)

    def render_default(self, default) -> str:  # muestra (s) / (n)
        from rich.text import Text

        return Text(f"({'s' if default else 'n'})", "prompt.default")

MENU = [
    ("1", "Chat con el asistente"),
    ("2", "Cargar un documento al RAG (.md / .txt)"),
    ("3", "Ver o quitar documentos del RAG"),
    ("4", "Buscar en el RAG (sin agente)"),
    ("5", "Ejecutar la evaluación E01–E12"),
    ("6", "Firmar una aprobación (para LangGraph Studio)"),
    ("7", "Reiniciar el estado de reembolsos simulados"),
    ("8", "Ver configuración y proveedor LLM"),
    ("9", "Cambiar el modelo LLM"),
    ("0", "Salir"),
]


# Cerebro LLM elegido al arrancar. La API key queda solo dentro del cliente del
# modelo, en memoria: no se escribe en .env, en variables de entorno ni en disco.
SESSION: dict[str, Any] = {"brain": None}


# --------------------------------------------------------------------------- selección del LLM
def ask_secret(prompt: str) -> str:
    """Lee un secreto mostrando '*' por cada carácter (no se muestra el valor ni se guarda).
    Admite pegar, Retroceso y Ctrl+C. Sin terminal interactiva, usa getpass."""
    import sys

    if not sys.stdin.isatty():
        return getpass.getpass(prompt)
    sys.stdout.write(prompt)
    sys.stdout.flush()
    chars: list[str] = []
    if sys.platform == "win32":
        import msvcrt

        def read_char() -> str:
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):  # teclas especiales (flechas, F1...): se ignoran
                msvcrt.getwch()
                return ""
            return ch

        restore = None
    else:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setraw(fd)

        def read_char() -> str:
            return sys.stdin.read(1)

        def restore() -> None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    try:
        while True:
            ch = read_char()
            if ch in ("\r", "\n"):
                break
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch in ("\b", "\x7f"):
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
            elif ch and ch.isprintable():
                chars.append(ch)
                sys.stdout.write("*")
            sys.stdout.flush()
    finally:
        if restore:
            restore()
        sys.stdout.write("\n")
        sys.stdout.flush()
    return "".join(chars)


def _ask_local_model(settings) -> str | None:
    from shopflow.llm.factory import local_chat_models

    with console.status(f"Buscando modelos en Ollama ({settings.ollama_base_url})..."):
        models = local_chat_models(settings.ollama_base_url)
    if models is None:
        console.print(f"[red]Ollama no responde en {settings.ollama_base_url}.[/] Inícialo o elige otro proveedor.")
        return None
    if not models:
        console.print("[red]Ollama no tiene modelos de chat instalados.[/] Ejecuta, por ejemplo: ollama pull qwen2.5:7b")
        return None
    if len(models) == 1:
        console.print(f"Modelo local detectado: [bold]{models[0]}[/]")
        return models[0]
    for i, name in enumerate(models, 1):
        console.print(f"  [bold cyan]{i}[/]  {name}")
    pick = Prompt.ask("Elige el modelo local", choices=[str(i) for i in range(1, len(models) + 1)], default="1")
    return models[int(pick) - 1]


def select_llm():
    """Pregunta proveedor, modelo y API key (oculta). Devuelve el cerebro, o None si se sale."""
    from shopflow.llm.factory import PROVIDERS, LLMBrain, ProviderInfo, build_checked_model

    settings = _settings()
    while True:
        console.print(Panel("\n".join(f"[bold cyan]{k}[/]  {spec.title}" for k, spec in PROVIDERS.items())
                            + "\n[bold cyan]0[/]  Salir",
                            title="Elige el modelo LLM", border_style="magenta"))
        choice = Prompt.ask("Proveedor", choices=[*PROVIDERS, "0"], show_choices=False)
        if choice == "0":
            return None
        spec = PROVIDERS[choice]
        api_key = None
        if spec.needs_key:
            model_name = Prompt.ask(f"Modelo de {spec.title} (p. ej. {spec.example_model})").strip()
            if not model_name:
                console.print("[red]Indica un modelo.[/]")
                continue
            console.print(f"[dim]API key en {spec.key_url}. No se mostrará ni se guardará; se pide en cada inicio.[/]")
            api_key = ask_secret("API key (se muestra como ****): ").strip()
            if not api_key:
                console.print("[red]La API key es obligatoria para este proveedor.[/]")
                continue
            detail = "API key en memoria, no se guarda"
        else:
            model_name = _ask_local_model(settings)
            if not model_name:
                continue
            detail = f"local en {settings.ollama_base_url}"
        info = ProviderInfo(spec.provider, model_name, detail, api_key=api_key)
        with console.status(f"Comprobando {info.label}..."):
            model, error = build_checked_model(info, settings)
        if error:
            console.print(Panel(error, title=f"No se pudo usar {info.label}", border_style="red"))
            continue
        console.print(f"[green]Modelo listo:[/] {info.label}")
        return LLMBrain(settings, info=info, model=model)


# --------------------------------------------------------------------------- utilidades
def _settings():
    from shopflow.config import get_settings

    return get_settings()


def _retriever():
    from shopflow.rag.retriever import POLICY_SOURCE, PolicyRetriever

    s = _settings()
    r = PolicyRetriever(s.chroma_dir, top_k=s.rag_top_k, min_score=s.rag_min_score)
    if POLICY_SOURCE not in r.sources():
        r.ingest((s.data_dir / "refund_policy.md").read_text(encoding="utf-8"), POLICY_SOURCE)
    return r


def _provider_status() -> tuple[str, str | None]:
    brain = SESSION["brain"]
    if brain is None:
        return "no seleccionado", "No hay un modelo LLM seleccionado. Usa la opción 9 para elegir uno."
    return f"{brain.info.label} ({brain.info.detail})", None


def _render_trace(trace: list[dict[str, Any]]) -> None:
    table = Table(title="Traza de coordinación", header_style="bold cyan")
    table.add_column("#", justify="right")
    table.add_column("Actor")
    table.add_column("Evento")
    table.add_column("Detalle", overflow="fold")
    hidden = {"step", "actor", "event"}
    for e in trace:
        detail = ", ".join(f"{k}={v}" for k, v in e.items() if k not in hidden and v not in (None, [], {}, False))
        table.add_row(str(e.get("step", "")), e.get("actor", ""), e.get("event", ""), detail)
    console.print(table)


def _require_llm() -> bool:
    label, error = _provider_status()
    if error:
        console.print(Panel(error, title="LLM no disponible", border_style="red"))
        return False
    return True


# --------------------------------------------------------------------------- opciones
def option_chat() -> None:
    if not _require_llm():
        return
    show_trace = Confirm.ask("¿Mostrar la traza de delegación en cada respuesta?", default=True)

    async def run() -> None:
        from shopflow.domain.approvals import sign_approval
        from shopflow.service import SupportService

        with console.status("Iniciando servidor MCP, RAG y modelo..."):
            svc = SupportService(brain=SESSION["brain"])
            await svc.__aenter__()
        try:
            thread_id = f"chat-{uuid.uuid4().hex[:6]}"
            console.print(f"[bold]Sesión {thread_id}[/] · LLM {svc.brain.name} · "
                          f"documentos RAG: {', '.join(svc.retriever.sources())}")
            console.print("[dim]Escribe 'menu' para volver al menú.[/]")
            while True:
                text = await asyncio.to_thread(Prompt.ask, "[bold cyan]operador[/]")
                if text.strip().lower() in {"menu", "menú", "salir", "volver"}:
                    return
                if not text.strip():
                    continue
                with console.status("Pensando..."):
                    turn = await svc.ask(thread_id, text)
                if turn.pending_approval:
                    p = turn.pending_approval
                    if show_trace:
                        _render_trace(turn.trace)
                    console.print(Panel(
                        f"Pedido [bold]{p['order_id']}[/] · Importe [bold]USD {p['amount']:.2f}[/]\n"
                        f"{p['reason']}\nID: {p['approval_id']}",
                        title="Aprobación del operador requerida", border_style="yellow"))
                    approved = await asyncio.to_thread(Confirm.ask, "¿Aprobar el reembolso?", default=False)
                    # La firma la genera el canal del operador, nunca el LLM.
                    token = sign_approval(p["approval_id"], svc.settings.operator_secret) if approved else None
                    with console.status("Procesando decisión..."):
                        turn = await svc.resume(thread_id, approved=approved, operator_token=token)
                if show_trace:
                    _render_trace(turn.trace)
                console.print(Panel(turn.answer or "(sin respuesta)", title="ShopFlow", border_style="green"))
        finally:
            await svc.__aexit__(None, None, None)

    asyncio.run(run())


def option_load_document() -> None:
    from shopflow.rag.ingest import SUPPORTED_SUFFIXES, chunk_document, read_document

    raw = Prompt.ask(f"Ruta del archivo ({', '.join(sorted(SUPPORTED_SUFFIXES))})").strip().strip('"').strip("'")
    if not raw:
        return
    path = Path(raw).expanduser()
    if not path.is_file():
        console.print(f"[red]No existe el archivo:[/] {path}")
        return
    try:
        text = read_document(path)
    except (ValueError, UnicodeDecodeError) as exc:
        console.print(f"[red]No se pudo leer el documento:[/] {exc}")
        return
    chunks = chunk_document(text)
    table = Table(title=f"Vista previa de fragmentos · {path.name}", header_style="bold cyan")
    table.add_column("ID")
    table.add_column("Texto", overflow="fold")
    for c in chunks[:5]:
        table.add_row(c.chunk_id, c.text[:160] + ("…" if len(c.text) > 160 else ""))
    console.print(table)
    console.print(f"{len(chunks)} fragmento(s) en total.")
    if Confirm.ask(f"¿Indexar '{path.name}' en el RAG?", default=True):
        with console.status("Indexando..."):
            n = _retriever().ingest(text, path.name)
        console.print(f"[green]Indexado:[/] {path.name} · {n} fragmentos. El chat ya puede usarlo.")


def option_list_documents() -> None:
    from shopflow.rag.retriever import POLICY_SOURCE

    r = _retriever()
    sources = r.sources()
    table = Table(title="Documentos en el RAG", header_style="bold cyan")
    table.add_column("#", justify="right")
    table.add_column("Documento")
    table.add_column("Fragmentos", justify="right")
    names = sorted(sources)
    for i, name in enumerate(names, 1):
        table.add_row(str(i), name + (" [dim](política, vía MCP)[/]" if name == POLICY_SOURCE else ""), str(sources[name]))
    console.print(table)
    removable = [n for n in names if n != POLICY_SOURCE]
    if removable and Confirm.ask("¿Quitar algún documento?", default=False):
        name = Prompt.ask("Documento a quitar", choices=removable)
        console.print(f"Quitados {r.remove(name)} fragmentos de {name}.")


def option_search() -> None:
    query = Prompt.ask("Pregunta").strip()
    if not query:
        return
    res = _retriever().search(query)
    if not res.found:
        console.print(f"[yellow]Sin información relevante[/] (mejor puntuación {res.best_score:.3f}).")
        return
    for c in res.chunks:
        console.print(f"[{c.score:.3f}] sem={c.semantic:.3f} lex={c.lexical:.2f} · [bold]{c.source}[/] · {c.text}")


def option_eval() -> None:
    if not _require_llm():
        return
    from shopflow.evaluation import run_all, write_report

    console.print("[dim]Ejecuta los 12 escenarios con el LLM configurado; puede tardar varios minutos.[/]")
    start = time.perf_counter()
    with console.status("Evaluando escenarios..."):
        results = asyncio.run(run_all(brain=SESSION["brain"], progress=lambda cid: console.print(f"  · {cid}")))
    md_path = write_report(results, "reports")
    table = Table(title="Evaluación ShopFlow", header_style="bold cyan")
    for col in ("ID", "Categoría", "Resultado", "Tools", "Checks fallidos"):
        table.add_column(col, overflow="fold")
    for r in results:
        failed = ", ".join(c["name"] for c in r["checks"] if not c["ok"]) or "-"
        table.add_row(r["id"], r["category"], "[green]PASS[/]" if r["passed"] else "[red]FAIL[/]",
                      ", ".join(r["tools"]), failed)
    console.print(table)
    passed = sum(r["passed"] for r in results)
    console.print(f"{passed}/{len(results)} superados en {time.perf_counter() - start:.0f}s · reporte: {md_path}")


def option_sign_approval() -> None:
    from shopflow.domain.approvals import sign_approval

    approval_id = Prompt.ask("approval_id (p. ej. AP-1A2B3C4D5E)").strip().upper()
    if not re.fullmatch(r"AP-[0-9A-F]{10}", approval_id):
        console.print("[red]Formato inválido.[/]")
        return
    if not Confirm.ask(f"¿Confirmas que apruebas el reembolso {approval_id}?", default=False):
        console.print("No se generó firma.")
        return
    token = sign_approval(approval_id, _settings().operator_secret)
    console.print(Panel(
        f'{{"approved": true, "operator_token": "{token}"}}',
        title="Reanuda la interrupción en Studio con este valor", border_style="yellow"))


def option_change_llm() -> None:
    brain = select_llm()
    if brain is not None:
        SESSION["brain"] = brain


def option_reset_state() -> None:
    from shopflow.mcp_server.repository import OrderRepository

    if Confirm.ask("¿Borrar los reembolsos simulados y aprobaciones pendientes?", default=False):
        s = _settings()
        OrderRepository(s.data_dir, s.state_dir).reset()
        console.print(f"Estado reiniciado en {s.state_dir}")


def option_config() -> None:
    s = _settings()
    label, error = _provider_status()
    table = Table(title="Configuración", show_header=False)
    rows = [
        ("Modelo LLM (sesión)", label),
        ("Ollama", s.ollama_base_url),
        ("Fecha de referencia", s.today.isoformat()),
        ("Ventana / límite automático", f"{s.refund_window_days} días / USD {s.auto_approve_limit:.2f}"),
        ("Pasos máx. / reintentos MCP", f"{s.max_steps} / {s.mcp_retries} (timeout {s.mcp_timeout_seconds:.0f}s)"),
        ("Chroma", str(s.chroma_dir)),
        ("Estado de reembolsos", str(s.state_dir)),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)
    if error:
        console.print(Panel(error, title="LLM no disponible", border_style="red"))


ACTIONS = {
    "1": option_chat, "2": option_load_document, "3": option_list_documents, "4": option_search,
    "5": option_eval, "6": option_sign_approval, "7": option_reset_state, "8": option_config, "9": option_change_llm,
}


def main() -> None:
    load_dotenv(override=False)
    try:
        SESSION["brain"] = select_llm()  # antes del menú; la key se pide en cada inicio
    except (KeyboardInterrupt, EOFError):
        return
    if SESSION["brain"] is None:
        return
    label, _ = _provider_status()
    while True:
        console.print()
        console.print(Panel("\n".join(f"[bold cyan]{k}[/]  {v}" for k, v in MENU),
                            title="ShopFlow · asistente de soporte", subtitle=f"LLM: {label}", border_style="cyan"))
        choice = Prompt.ask("Elige una opción", choices=[k for k, _ in MENU], show_choices=False)
        if choice == "0":
            return
        try:
            ACTIONS[choice]()
        except KeyboardInterrupt:
            console.print("\n[dim]Cancelado.[/]")
        except Exception as exc:  # noqa: BLE001 - la consola no debe cerrarse por un error
            console.print(f"[red]Error:[/] {type(exc).__name__}: {exc}")
        label, _ = _provider_status()


if __name__ == "__main__":
    main()
