from std.pathlib import Path
from std.sys import argv

comptime MAX_SLOWDOWN = 0.10


def load(path: String) raises -> Dict[String, Float64]:
    var times = Dict[String, Float64]()
    var lines = Path(path).read_text().splitlines()
    for i in range(1, len(lines)):
        var cols = lines[i].split(",")
        times[String(cols[0].strip('"'))] = atof(cols[1])
    return times^


def main() raises:
    var base = load(String(argv()[1]))
    var now = load(String(argv()[2]))
    var failed = List[String]()
    for entry in base.items():
        var change = now[entry.key] / entry.value - 1.0
        print(t"{entry.key}: {entry.value} -> {now[entry.key]} ms ({round(change * 100.0, 1)}%)")
        if change > MAX_SLOWDOWN:
            failed.append(entry.key)
    if failed:
        raise Error("slower than baseline: " + ", ".join(failed))
