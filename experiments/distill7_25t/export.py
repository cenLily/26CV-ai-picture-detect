"""Create self-contained single-student inference packages for 25-model KD; never overwrite a release."""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["full", "fold0"])
    parser.add_argument("--dest", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    name = "kd7_25t_" + args.mode
    package = args.dest / name
    archive = args.dest / (name + ".tar")
    if archive.exists():
        raise FileExistsError(archive)
    package.mkdir(parents=True)
    (package / "src").mkdir()
    for file in ("models.py", "infer_test.py"):
        shutil.copyfile(ROOT / "src" / file, package / "src" / file)
    cal = HERE / "calibration_utils.py"
    shutil.copyfile(cal if cal.exists() else ROOT / "src/calibration_utils.py", package / cal.name)
    for file in ("predict.py", "USAGE.md"):
        shutil.copyfile(HERE / file, package / file)
    shutil.copyfile(HERE / args.mode / "ep3.pt", package / "student.pt")
    shutil.copyfile(HERE / args.mode / "config.json", package / "config.json")
    assert sha(package / "student.pt") == sha(HERE / args.mode / "ep3.pt")
    csv_out = package / (name + ".csv")
    subprocess.run([sys.executable, "-B", "predict.py", "--data", str(ROOT / "data/raw"),
                    "--out", str(csv_out.resolve()), "--scores", str(HERE / (name + "_scores.csv"))],
                   cwd=package, check=True)
    with (package / "SHA256SUMS.txt").open("x") as f:
        for path in sorted(package.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS.txt":
                print(sha(path), " " + str(path.relative_to(package)), file=f)
    with tarfile.open(archive, "x") as tf:
        tf.add(package, arcname=name)
    with tarfile.open(archive) as tf:
        for item in tf.getmembers():
            if item.isfile():
                assert hashlib.sha256(tf.extractfile(item).read()).hexdigest() == sha(args.dest / item.name)
    print(archive, archive.stat().st_size, sha(archive))
    print(csv_out, sha(csv_out))


if __name__ == "__main__":
    main()
