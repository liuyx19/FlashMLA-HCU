"""Compare fresh release artefacts with the binaries actually used in paired runs."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r7"))
import isa


def scan(src, directory):
    isa.out = directory
    rows = list(isa.inspect(src))
    assert rows and all(row["sha256"] == rows[0]["sha256"] for row in rows)
    prefix = directory / src.stem
    code = prefix.with_suffix(".text")
    subprocess.run([isa.llvm / "llvm-objcopy", "--dump-section", f".text={code}",
                    prefix.with_suffix(".hsaco"), prefix.with_suffix(".elf")], check=True)
    assert code.stat().st_size > 0
    return (rows[0]["sha256"], hashlib.sha256(code.read_bytes()).hexdigest(),
            sorted(({k: v for k, v in row.items() if k != "sha256"} for row in rows),
                   key=lambda d: d["symbol"]))


def compare(other):
    root = Path(__file__).resolve().parent
    # libraries.sh contains only the release list (one Bash array).
    listing = subprocess.check_output(
        ["bash", "-ec", 'source "$1"\nprintf "%s\\n" "${r8_libraries[@]}"',
         "list", root / "libraries.sh"], text=True).splitlines()
    assert listing and len(set(listing)) == len(listing)
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        for item in listing:
            name = f"libr8_{item}.so"
            live = scan(Path("build") / name, Path(tmp))
            new = scan(other / name, Path(tmp))
            matched = live[1:] == new[1:]
            print(name, len(live[2]), "DSO", live[0]==new[0], "device", matched)
            yield dict(name=name, kernels=len(live[2]), live_dso=live[0], rebuilt_dso=new[0],
                       live_text=live[1], rebuilt_text=new[1], metadata_equal=live[2]==new[2],
                       device_equal=matched)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    checks = list(compare(args.build))
    if args.save:
        with args.save.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=checks[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(checks)
    assert all(r["device_equal"] for r in checks)
    print("DSO", sum(r["live_dso"]==r["rebuilt_dso"] for r in checks), "of", len(checks),
          "device kernels checked", sum(r["kernels"] for r in checks))
