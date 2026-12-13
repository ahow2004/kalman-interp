"""The `kalmanterp` command: one entry point for training, scoring and the model zoo.

    kalmanterp                       banner and command list
    kalmanterp zoo                   list the zoo's models and how close each is to optimal
    kalmanterp eval [...]            score a method or run an analysis (same flags as kalmanterp-eval)
    kalmanterp train [...]           train a tracker (same flags as kalmanterp-train)
    kalmanterp analyze [...]         probes, baselines and patching across runs
    kalmanterp version
"""
import os
import sys

from . import __version__

# A magnifying glass over a tracked target: noisy measurements (·), the filter's
# estimated track, and its current estimate (●).
ART = [
    "    ╭───────╮     ",
    "  ╭─╯    · ●╰─╮   ",
    "  │   · ╭──╯  │   ",
    "  │ · ╭─╯ ·   │   ",
    "  │ ──╯  ·    │   ",
    "  ╰─╮ ·     ╭─╯   ",
    "    ╰───────╯╲    ",
    "              ╲╲  ",
    "               ╲╲ ",
]
TEXT = ["", "", "kalmanterp {v}", "interpretability tools vs. the Kalman answer key", "", "", "", "", ""]

COMMANDS = [
    ("zoo", "list the model zoo and each model's gap to the Bayes-optimal filter"),
    ("eval", "score a probe or method, or run das / sae / circuits / steering / patching"),
    ("train", "train a tracker with full Kalman ground truth"),
    ("analyze", "probes, fixed-window baselines and head patching across runs"),
    ("version", "print the version"),
]


def color_on(stream=sys.stdout):
    if "NO_COLOR" in os.environ:
        return False
    return bool(os.environ.get("FORCE_COLOR")) or stream.isatty()


def paint(s, code, on=None):
    on = color_on() if on is None else on
    return f"\033[{code}m{s}\033[0m" if on else s


def dim(s):
    return paint(s, "2")


def bold(s):
    return paint(s, "1")


def accent(s):
    return paint(s, "36")


def banner():
    out = []
    for i, art in enumerate(ART):
        t = TEXT[i].format(v=__version__)
        out.append(accent(art) + ("  " + (bold(t) if i == 2 else dim(t)) if t else ""))
    return "\n".join(line.rstrip() for line in out)


def bar(v, width=20):
    """Unicode bar for a score in [0, 1]; negative scores show as an empty bar."""
    v = max(0.0, min(1.0, float(v)))
    full, part = divmod(round(v * width * 8), 8)
    s = "█" * full + ("▏▎▍▌▋▊▉"[part - 1] if part else "")
    return s.ljust(width)


def zoo_table(zoo):
    rows = zoo.manifest["models"]
    print(bold(f"{'model':<10}{'position':<10}{'in dist':>9}{'50% drop':>10}{'2x length':>11}"))
    for m in rows:
        e = m.get("excess_over_bayes_pct", {})
        pos = {"none": "NoPE", "rope": "RoPE"}.get(m["config"].get("pos"), m["config"].get("pos"))
        print(f"{m['name']:<10}{pos:<10}{e.get('in_dist', float('nan')):>8.1f}%"
              f"{e.get('drop_0.5', float('nan')):>9.1f}%{e.get('long_in', float('nan')):>10.0f}%")
    print(dim("error above the Bayes-optimal filter bank on the shared held-out set"))


def main(argv=None):
    try:
        _main(argv)
    except ImportError as e:            # a missing optional extra: show the fix, not a traceback
        print(paint(f"kalmanterp: {e}", "33", color_on(sys.stderr)), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


def _main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv else ""
    if cmd in ("", "-h", "--help", "help"):
        print(banner())
        print()
        for name, desc in COMMANDS:
            print(f"  {accent(name):<{18 if color_on() else 9}} {desc}")
        print()
        print(dim("  kalmanterp <command> --help for options"))
        return
    if cmd in ("version", "--version", "-V"):
        print(f"kalmanterp {__version__}")
        return
    if cmd == "zoo":
        from .zoo import load_zoo
        src = argv[0] if argv else "ahow2004/kalmanterp-zoo"
        zoo_table(load_zoo(src))
        return
    targets = {"eval": ("evaluate", "kalmanterp-eval"), "train": ("pipeline", "kalmanterp-train"),
               "analyze": ("analysis", "kalmanterp-analyze")}
    if cmd not in targets:
        print(f"unknown command: {cmd}\n", file=sys.stderr)
        _main([])
        sys.exit(2)
    import importlib
    mod, prog = targets[cmd]
    sys.argv = [prog] + argv
    importlib.import_module(f".{mod}", __package__).main()


if __name__ == "__main__":
    main()
