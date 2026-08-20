"""Command line interface."""

from __future__ import annotations

import json
from datetime import date

import typer
from rich.console import Console
from rich.table import Table

from .cities import load_city
from .config import settings
from .db import init_db
from .query import parse_query
from .weights import WeightError, list_profiles, load_weights

app = typer.Typer(
    add_completion=False,
    help="Find bars that are hard to book but still have a table right now.",
    no_args_is_help=True,
)
weights_app = typer.Typer(help="Inspect and tune scoring weights.", no_args_is_help=True)
app.add_typer(weights_app, name="weights")

console = Console()

LANE_STYLE = {
    "just_opened": ("bold green", "Just opened up (likely a cancellation)"),
    "bookable": ("cyan", "Bookable now"),
    "walk_in": ("yellow", "Walk-in only — no reservations exist"),
    "no_availability": ("dim", "Hot but nothing open in your window"),
}


@app.command("init-db")
def init_db_command() -> None:
    """Create the database schema."""
    engine = init_db()
    console.print(f"[green]Schema ready[/green] at {engine.url}")


@app.command()
def parse(
    query: str = typer.Argument(..., help="Natural-language request"),
    city: str = typer.Option("nyc", "--city", "-c"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Force the rule-based parser"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show how a query is interpreted.

    Worth running before a search: if the parse is wrong, nothing downstream can
    be right, and this is much easier to read than a ranking.
    """
    city_config = load_city(city)
    intent = parse_query(query, city_config, use_llm=not no_llm)

    if as_json:
        console.print_json(
            json.dumps(
                {
                    "raw_query": intent.raw_query,
                    "parsed_by": intent.parsed_by,
                    "axes": intent.vibe.axes,
                    "emphasis": intent.vibe.confidence,
                    "tags": sorted(intent.vibe.tags),
                    "neighborhoods": intent.neighborhoods,
                    "party_size": intent.party_size,
                    "window": str(intent.window) if intent.window else None,
                    "price_max": intent.price_max,
                    "residual": intent.residual_text,
                },
                ensure_ascii=False,
            )
        )
        return

    console.print(f"[bold]{intent.raw_query}[/bold]")
    console.print(f"parsed by: [dim]{intent.parsed_by}[/dim]\n")

    table = Table(show_header=True, header_style="bold")
    table.add_column("axis")
    table.add_column("value", justify="right")
    table.add_column("emphasis", justify="right")
    table.add_column("reads as")

    from .vibe import AXIS_BY_KEY

    if not intent.vibe.axes:
        console.print("[yellow]No style axes detected[/yellow] — every venue will fit equally.")
    for key, value in sorted(intent.vibe.axes.items()):
        axis = AXIS_BY_KEY[key]
        pole = axis.low if value <= 0.35 else axis.high if value >= 0.65 else "middle"
        table.add_row(key, f"{value:.2f}", f"{intent.vibe.confidence.get(key, 1.0):.2f}", pole)
    if intent.vibe.axes:
        console.print(table)

    console.print()
    console.print(f"tags:          {', '.join(sorted(intent.vibe.tags)) or '—'}")
    console.print(f"neighborhoods: {', '.join(intent.neighborhoods) or 'any'}")
    console.print(f"party size:    {intent.party_size}")
    console.print(f"window:        {intent.window or 'unspecified'}")
    console.print(f"price cap:     {intent.price_max or 'any'}")
    if intent.residual_text:
        console.print(f"residual:      [dim]{intent.residual_text}[/dim]")


@app.command()
def search(
    query: str = typer.Argument(..., help="What you're looking for, in plain language"),
    city: str = typer.Option("nyc", "--city", "-c"),
    profile: str = typer.Option("default", "--profile", "-p", help="Weight profile"),
    set_: list[str] = typer.Option(
        [], "--set", "-s", help="Override a weight, e.g. --set compose.trust=1.2"
    ),
    weights_file: str | None = typer.Option(None, "--weights", help="Custom weights YAML"),
    limit: int = typer.Option(10, "--limit", "-n"),
    no_llm: bool = typer.Option(False, "--no-llm"),
    explain: bool = typer.Option(False, "--explain", help="Show why each venue ranked"),
) -> None:
    """Search for bars matching a request."""
    city_config = load_city(city)
    try:
        weights = load_weights(
            profile,
            path=__import__("pathlib").Path(weights_file) if weights_file else None,
            overrides=list(set_),
        )
    except WeightError as exc:
        raise typer.BadParameter(str(exc)) from exc

    intent = parse_query(query, city_config, use_llm=not no_llm)

    console.print(f"[bold]{intent.describe()}[/bold]")
    console.print(f"[dim]weights: {weights.describe()}[/dim]\n")

    from .pipeline.search import run_search

    outcome = run_search(intent, city_config, weights, limit=limit)
    lanes = outcome.lanes

    if not outcome.shown:
        console.print(f"[yellow]No results.[/yellow] {outcome.diagnose()}")
        return

    for lane in ("just_opened", "bookable", "walk_in", "no_availability"):
        venues = lanes.get(lane) or []
        if not venues:
            continue
        style, label = LANE_STYLE[lane]
        console.print(f"[{style}]{label}[/{style}]")
        for i, venue in enumerate(venues, 1):
            hood = f" · {venue.neighborhood}" if venue.neighborhood else ""
            console.print(
                f"  {i}. [bold]{venue.name}[/bold]{hood}  "
                f"[dim]score {venue.score:.3f} | fit {venue.fit:.2f} | "
                f"heat {venue.heat:.0f} | trust {venue.trust:.2f}[/dim]"
            )
            if explain:
                for reason in venue.reasons:
                    console.print(f"       [green]+[/green] {reason}")
                for warning in venue.warnings:
                    console.print(f"       [yellow]![/yellow] {warning}")
        console.print()


@app.command()
def seed(
    city: str = typer.Option("nyc", "--city", "-c"),
    discover: bool = typer.Option(
        False, "--discover", help="Also sweep Google Places (needs a key, costs money)"
    ),
) -> None:
    """Seed venues from curated award lists, and optionally Google Places."""
    from .pipeline.seed import seed_city

    city_config = load_city(city)
    result = seed_city(city_config, discover=discover)

    console.print(f"[green]Seeded[/green] {result.created} new, {result.updated} updated")
    if result.skipped:
        console.print(f"[yellow]Skipped[/yellow] {len(result.skipped)}:")
        for name, reason in result.skipped:
            console.print(f"  · {name}: [dim]{reason}[/dim]")
    if not discover and not settings.google_places_key:
        console.print(
            "\n[dim]No Google Places key set — venues carry approximate "
            "neighbourhood coordinates and no ratings. Set "
            "BARSCOUT_GOOGLE_PLACES_KEY and re-run with --discover to resolve "
            "them.[/dim]"
        )


@app.command()
def doctor() -> None:
    """Report what is configured, what is dark, and how to fix it.

    Run this first when results look flat: every axis has a fallback, so a
    missing key degrades silently rather than erroring.
    """
    from .setup_check import Level, run_doctor

    report = run_doctor()
    icons = {
        Level.OK: "[green]OK[/green]     ",
        Level.DEGRADED: "[yellow]DEGRADED[/yellow]",
        Level.MISSING: "[red]MISSING[/red] ",
        Level.WARN: "[yellow]WARN[/yellow]   ",
    }

    for check in report.checks:
        console.print(f"{icons[check.level]}  [bold]{check.name}[/bold] — {check.detail}")
        if check.unlocks:
            console.print(f"            [dim]unlocks: {check.unlocks}[/dim]")
        if check.fix:
            console.print(f"            [cyan]fix:[/cyan] {check.fix}")
        console.print()

    if report.counts:
        table = Table(show_header=True, header_style="bold", title="Data on disk")
        table.add_column("table")
        table.add_column("rows", justify="right")
        for key, value in report.counts.items():
            table.add_row(key, f"{value:,}")
        console.print(table)


@app.command()
def enrich(
    city: str = typer.Option("nyc", "--city", "-c"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="Cap venues, to control spend"),
    refresh: bool = typer.Option(False, "--refresh", help="Re-fetch even if cached"),
    no_evidence: bool = typer.Option(
        False, "--no-evidence", help="Ratings only; skip reviews and photos (much cheaper)"
    ),
) -> None:
    """Fetch ratings, review text and photo references from Google Places."""
    from .pipeline.enrich import enrich_city

    report = enrich_city(
        city, limit=limit, refresh=refresh, with_evidence=not no_evidence
    )
    console.print(f"[green]{report.summary()}[/green]")
    for name, reason in report.skipped[:10]:
        console.print(f"  [dim]skipped {name}: {reason}[/dim]")
    if len(report.skipped) > 10:
        console.print(f"  [dim]... and {len(report.skipped) - 10} more[/dim]")
    for name, error in report.errors:
        console.print(f"  [red]error {name}: {error}[/red]")


@app.command()
def photos(
    city: str = typer.Option("nyc", "--city", "-c"),
    limit_per_venue: int | None = typer.Option(None, "--per-venue"),
) -> None:
    """Analyse stored photos with the vision model."""
    from .pipeline.enrich import download_photos

    analysed, skipped = download_photos(city, limit_per_venue=limit_per_venue)
    if analysed == 0 and skipped == 0:
        console.print(
            "[yellow]Nothing analysed.[/yellow] Needs both a vision provider and a "
            "Google Places key — run `barscout doctor`."
        )
        return
    console.print(f"[green]{analysed} photos analysed[/green], {skipped} skipped")


@app.command()
def profile(
    city: str = typer.Option("nyc", "--city", "-c"),
    refresh: bool = typer.Option(False, "--refresh"),
    no_llm: bool = typer.Option(False, "--no-llm"),
) -> None:
    """Build vibe profiles and trust assessments from stored evidence.

    Runs offline against the database — no network, no billing. Re-run it freely
    whenever the scoring changes.
    """
    from .pipeline.profile import build_profiles

    report = build_profiles(city, use_llm=not no_llm, refresh=refresh)
    console.print(f"[green]{report.summary()}[/green]")

    if report.flagged:
        console.print("\n[yellow]Authenticity flags[/yellow]")
        for name, trust, flags in report.flagged:
            console.print(f"  {name} [dim](trust {trust:.2f})[/dim]: {'; '.join(flags)}")
    if report.thin_evidence:
        console.print(
            f"\n[dim]{len(report.thin_evidence)} venues have thin evidence "
            "(Google returns at most 5 reviews per place, which is below the "
            "threshold for the distributional astroturf checks).[/dim]"
        )


@app.command()
def poll(
    city: str = typer.Option("nyc", "--city", "-c"),
    adapter: list[str] = typer.Option([], "--adapter", "-a", help="Limit to these adapters"),
    horizon: int = typer.Option(30, "--horizon", help="Days ahead to check"),
    party: int | None = typer.Option(None, "--party"),
    all_nights: bool = typer.Option(
        False, "--all-nights", help="Poll every night, not just the prime window (~7x the requests)"
    ),
    limit: int | None = typer.Option(None, "--limit", "-n"),
) -> None:
    """Snapshot availability and update slot lifetimes.

    This is the command that must run on a schedule. Scarcity is a time series;
    a single run tells you almost nothing.
    """
    from .pipeline.availability import poll_city

    city_config = load_city(city)
    report = poll_city(
        city_config,
        adapter_names=list(adapter) or None,
        horizon_days=horizon,
        party_size=party,
        prime_only=not all_nights,
        limit=limit,
    )
    console.print(f"[green]{report.summary()}[/green]")

    if report.cancellations:
        console.print("\n[bold green]Slots that just opened up[/bold green]")
        for name, service_date, slot_time in report.cancellations:
            console.print(f"  {name} — {service_date} at {slot_time}")
    for name, reason in report.skipped[:10]:
        console.print(f"  [dim]skipped {name}: {reason}[/dim]")
    for name, error in report.errors[:10]:
        console.print(f"  [red]{name}: {error}[/red]")


@app.command()
def probe(
    adapter_name: str = typer.Argument(..., help="resy | sevenrooms | opentable"),
    venue: str = typer.Option(..., "--venue", help="Platform venue id or slug"),
    service_date: str = typer.Option(..., "--date", help="YYYY-MM-DD"),
    party: int = typer.Option(2, "--party"),
) -> None:
    """Dump a raw availability response next to what the parser made of it.

    The endpoint shapes in the community adapters are unverified reconstructions.
    This is how you check one: if `parsed_slots` is empty but the payload clearly
    contains times, the parser needs a hint — and a wrong parse is worse than an
    error, because "no availability" and "parser broke" look identical
    downstream.
    """
    from datetime import date as _date

    from .adapters import get_adapter

    try:
        target = get_adapter(adapter_name)
    except KeyError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not hasattr(target, "probe"):
        raise typer.BadParameter(f"{adapter_name} does not support probing")

    result = target.probe(venue, _date.fromisoformat(service_date), party)
    console.print_json(json.dumps(result, ensure_ascii=False, default=str))


@weights_app.command("list")
def weights_list() -> None:
    """List available weight profiles."""
    for name in list_profiles():
        console.print(f"  {name}")


@weights_app.command("show")
def weights_show(
    profile: str = typer.Option("default", "--profile", "-p"),
    set_: list[str] = typer.Option([], "--set", "-s"),
) -> None:
    """Print the fully merged weights for a profile."""
    try:
        weights = load_weights(profile, overrides=list(set_))
    except WeightError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[dim]{weights.describe()}[/dim]\n")
    console.print(weights.to_yaml())


@weights_app.command("diff")
def weights_diff(
    left: str = typer.Argument("default"),
    right: str = typer.Argument(...),
) -> None:
    """Show which weights differ between two profiles."""
    a, b = load_weights(left), load_weights(right)

    def flatten(node: dict, prefix: str = "") -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in node.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                out.update(flatten(value, f"{path}."))
            else:
                out[path] = value
        return out

    fa, fb = flatten(a.data), flatten(b.data)
    table = Table(show_header=True, header_style="bold")
    table.add_column("weight")
    table.add_column(left, justify="right")
    table.add_column(right, justify="right")

    for key in sorted(set(fa) | set(fb)):
        if fa.get(key) != fb.get(key):
            table.add_row(key, str(fa.get(key, "—")), str(fb.get(key, "—")))
    console.print(table)


@app.command()
def version() -> None:
    """Print the version."""
    console.print("barscout 0.1.0")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
