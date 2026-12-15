"""Compare local and remote source. Archive differences before explicit --apply."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOTS = "analysis data decoding distillation evaluation experiments models tests".split()
def paths():
    return sorted([p for r in ROOTS for p in Path(r).glob("*.py")] +
                  list(Path("experiments").glob("*.sh")) + list(Path("experiments").glob("*.sbatch")) +
                  list(Path("configs").glob("model-pair*.json")))

def main():
    if "--remote" not in sys.argv:
        out = Path("runs/b8sync.zip")
        out.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(out,"w",8) as z:
            for p in paths():
                z.write(p)
        return
    import time
    with zipfile.ZipFile("runs/b8sync.zip") as z:
        names = z.namelist()
        missing = [n for n in names if not Path(n).exists()]
        changed = [n for n in names if n not in missing and Path(n).read_bytes()!=z.read(n)]
        extra = sorted(set(p.as_posix() for p in paths())-set(names))
        print("files",len(names),"missing",missing,"changed",changed,"extra",extra)
        if "--apply" in sys.argv:
            if changed:
                with zipfile.ZipFile("runs/b8-before-%d.zip"%time.time_ns(),"x",8) as backup:
                    for n in changed:
                        backup.write(n)
            for n in missing+changed:
                z.extract(n)
            hashes = {}
            for n in names:
                assert Path(n).read_bytes()==z.read(n)
                hashes[n]=hashlib.sha256(z.read(n)).hexdigest()
            Path("runs/b8a-7b-1215/source.json").write_text(json.dumps(hashes,indent=2))
            print("verified",len(hashes))

if __name__=="__main__":
    main()
