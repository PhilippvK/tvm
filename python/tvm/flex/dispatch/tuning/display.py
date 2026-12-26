# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Rich views for one opt-in FLEX scheduler session."""

from rich import box
from rich.console import Console
from rich.live import Live
from rich.table import Table as RichTable
from rich.text import Text

from ..summary import _charge, _total, _us, _implementation
from .live import capture


def _grid(labels):
    table = RichTable(box=box.SIMPLE_HEAD, padding=(0, 1), expand=True, collapse_padding=True)
    for i, label in enumerate(labels):
        table.add_column(label, ratio=3 if i == 0 else None, overflow="fold")
    return table


def _line(table, cells, style=""):
    table.add_row(*(Text(str(c)) for c in cells), style=style)


def _headline(snapshot):
    result = snapshot.result
    n = result.counts
    choices = sum(r.winner is not None for r in result.regions)
    label = f"FLEX | serial {_total(result.estimate)} | regions {choices}/{n.regions}"
    if snapshot.graph:
        label = "FLEX | " + snapshot.graph.headline()
    if snapshot.progress:
        p = snapshot.progress
        label += f" | submitted {p.submitted}/{p.budget} | ok {p.completed} failed {p.failed}"
    if snapshot.search_view:
        streams = [b for b in snapshot.search_view.branches if b.strategy == "llvm"]
        learned = sum(b.phase == "xgb" for b in streams)
        label += f" | XGB {learned}/{len(streams)}"
    return label


def _search_table(snapshot, width, focus):
    view = snapshot.search_view
    headers = ["Task / search", "Phase", "Labels", "Gen/Adm/Paid", "Err", "Saved us"]
    if width >= 92:
        headers += ["Raw us", "Break-even"]
    if width >= 116:
        headers += ["Dup/Rej", "Worker s"]
    table = _grid(headers)
    names = {}
    for variant in snapshot.result.study.variants:
        for step in variant.steps:
            names.setdefault(step.task, []).append(variant.id)
    mapping = {t: row.id for row in snapshot.scheduler for t in row.tasks}
    for b in view.branches:
        if focus is not None and mapping.get(b.task) != focus:
            continue
        name = ",".join(dict.fromkeys(names.get(b.task, [b.task])))
        if b.strategy == "llvm":
            name += " LLVM"
        cells = [
            f"{mapping.get(b.task, '-')} {name}",
            b.phase,
            "-" if b.trained is None else b.trained,
            f"{b.generated}/{b.admitted}/{b.submitted}",
            b.failed,
            _us(b.marginal_us),
            _us(b.best_us),
            b.break_even if b.break_even is not None else "-",
            f"{b.duplicates}/{b.rejected}",
            "?" if b.wall_us is None else f"{b.wall_us * 1e-6:.3f}",
        ]
        _line(table, cells[: len(headers)], "cyan" if b.phase == "xgb" else "")
    return table


class Table:
    """Adapt each refresh to the terminal. The saved projections remain complete."""

    def __init__(self, snapshot, focus=None):
        self.snapshot = snapshot
        self.focus = focus

    def __rich_console__(self, console, options):
        snap = self.snapshot
        result = snap.result
        width = options.max_width
        yield Text(_headline(snap), style="bold cyan")
        if snap.graph:
            for name, pick in snap.graph.calls.items():
                if not pick.covered or name == pick.covered[0]:
                    ids = ",".join(pick.covered or (name,))
                    yield Text(
                        f"  {ids}  {pick.variant}  {pick.task}  {pick.record[:14]}", style="green"
                    )
            for edge, cost in snap.graph.charges.items():
                yield Text(f"  {edge}  {cost:g} us")
        controls = [f"{k} {_total(v)}" for k, v in sorted(result.controls.items())]
        n = result.counts
        yield Text(
            " | ".join(controls + [f"variants {n.measured}/{n.eligible}", f"tasks {n.tasks}"])
        )
        if snap.progress:
            p = snap.progress
            yield Text(
                f"Search effort (us)  compile {_us(p.compile_us)}   run {_us(p.run_us)}"
                f"   wall {_us(p.wall_us)}   retries {p.retried}"
            )
        else:
            yield Text(f"Compile {_us(result.compile_us)} us | tuning {_us(result.tuning_us)} us")
        for charge in result.study.shared:
            yield Text("Shared " + _charge(charge))

        # In a short live terminal keep changing tasks in view. Final output is unfiltered.
        focus = self.focus
        if snap.scheduler:
            headers = ["MS task", "Wt", "Trials", "B/R err", "Raw us", "Gop/s"]
            if width >= 100:
                headers += ["Sources", "State"]
            native = _grid(headers)
            for s in snap.scheduler:
                if focus is not None and focus != s.id:
                    continue
                name = s.name
                if name.startswith("flex.") and len(name) > 24:
                    labels = dict.fromkeys(t.split(".")[0] for t in s.tasks)
                    name = "+".join(labels) + " " + name[5:13]
                cells = [
                    f"{s.id} {name}",
                    f"{s.weight:g}",
                    s.trials,
                    f"{s.build_errors}/{s.run_errors}",
                    _us(s.best_us),
                    _us(s.gops),
                ]
                if width >= 100:
                    cells += [",".join(s.calls), "done" if s.done else "open"]
                _line(native, cells)
            yield native
        if snap.search_view:
            view = snap.search_view
            yield _search_table(snap, width, focus)
            note = f"Labels at ask (warmup {view.warmup}). Savings per branch, never summed."
            if view.last_trial:
                e = view.last_trial
                note += f" Last slot {_us(e.wall_us)} us, saved {_us(e.marginal_us)} us/call."
            yield Text(note, style="dim")
        headers = ["Region / option", "us", "Trials", "Status"]
        if width >= 82:
            headers += ["Priority", "MS id"]
        if width >= 116:
            headers += ["Record", "Workers / layout"]
        variants = {v.id: v for v in result.study.variants}
        tasks = {t.id: t for t in result.study.tasks}
        inverse = {v: k for k, v in snap.source.items()}
        ids = {}
        for row in snap.scheduler:
            for task in row.tasks:
                ids.setdefault(task, []).append(str(row.id))
        table = _grid(headers)
        for region, decision in zip(result.study.regions, result.regions):
            sources = [inverse[c] for c in region.calls]
            if focus is not None and not set(sources).intersection(snap.scheduler[focus].calls):
                continue
            label = f"{region.id} x{region.executions}"
            if width >= 82:
                label += "  " + ",".join(sources)
            status = decision.winner or "incomplete"
            if snap.graph:
                label += " (columns)"
                status = "best column " + status
            _line(table, [label, _us(decision.cost_us), "", status], "bold")
            for row in decision.candidates:
                v = variants[row.id]
                style = "green" if row.status == "selected" and not snap.graph else ""

                def details(step):
                    task = tasks[step.task]
                    layout = task.layout
                    desc = str(task.execution.threads)
                    if layout:
                        desc += f" {layout.data}/{layout.kernel}/{layout.output}"
                    choice = _implementation(task)
                    if choice:
                        desc += " " + choice
                    return [
                        ",".join(ids.get(step.task, ())) or "-",
                        (step.record or "-")[:14],
                        desc,
                    ]

                def status_for(step, status):
                    chosen = (snap.winning_trials or {}).get(step.record)
                    if row.status == "selected" and chosen:
                        return f"{status} {chosen.label}"
                    return status

                extras = ["", "", ""]
                if len(row.steps) == 1:
                    extras = details(row.steps[0])
                # A variant price includes all steps and charges once per invocation.
                cells = [
                    "  " + v.id,
                    _us(row.cost_us),
                    row.steps[0].trials if len(row.steps) == 1 else "",
                    status_for(row.steps[0], row.status) if len(row.steps) == 1 else row.status,
                    v.priority,
                ] + extras
                _line(table, cells[: len(headers)], style)
                if len(row.steps) > 1:
                    for step in row.steps:
                        cells = [
                            "    " + step.task,
                            _us(step.cost_us),
                            step.trials,
                            status_for(step, f"x{step.count}"),
                            "",
                        ] + details(step)
                        _line(table, cells[: len(headers)])
                for charge in v.charges:
                    _line(table, ["    " + _charge(charge)])
        yield table
        if focus is not None:
            yield Text("Active context only. The final table includes all regions.", style="dim")


class Display:
    """Install on a dedicated TaskScheduler. Refresh after joins and terminations."""

    def __init__(self, bindings, latest, *, console=None, directory=None):
        self.bindings = tuple(bindings)
        self.latest = latest
        self.console = console or Console()
        self.directory = directory
        self.snapshot = None
        self._live = None

    def attach(self, scheduler):
        """Install the per-instance statistics hook before starting this scheduler."""
        from tvm.meta_schedule import _ffi_api

        _ffi_api.TaskSchedulerSetPrintTuningStatisticsFunc(scheduler, self._refresh)

    def _refresh(self, scheduler):
        from tvm.meta_schedule import _ffi_api

        self.update(_ffi_api.TaskSchedulerTaskStats(scheduler))

    def update(self, stats):
        """Project one scheduler sample. A pipe gets progress lines and a final table."""
        snapshot = capture(self.latest(), self.bindings, stats)
        previous = self.snapshot
        self.snapshot = snapshot
        if self.directory is not None:
            snapshot.save(self.directory)
        if self._live is None:
            if previous is None or _headline(snapshot) != _headline(previous):
                self.console.print(Text(_headline(snapshot)), soft_wrap=True)
            return
        focus = None
        size = (
            len(snapshot.scheduler)
            + snapshot.result.counts.regions
            + snapshot.result.counts.variants
        )
        if snapshot.search_view:
            size += len(snapshot.search_view.branches) + 6
        if size + 12 > self.console.height and snapshot.scheduler:
            focus = next(
                (
                    s.id
                    for s in snapshot.scheduler
                    if s.trials
                    and (previous is None or s.trials != previous.scheduler[s.id].trials)
                ),
                max(snapshot.scheduler, key=lambda s: s.trials).id,
            )
        self._live.update(Table(snapshot, focus), refresh=True)

    def __enter__(self):
        if self.console.is_terminal:
            self._live = Live("", console=self.console, auto_refresh=False, transient=True)
            self._live.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._live:
            self._live.stop()
            self._live = None
        if self.snapshot and exc_type is None:
            self.console.print(self.snapshot.table())
