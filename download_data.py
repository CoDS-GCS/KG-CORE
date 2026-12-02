"""
download_data.py — Fetch the Full-KG evaluation data from Hugging Face.

The KG-CORE full knowledge graphs (YAGO3, BioKG, MAG — up to 118M triples)
are too large to host in this git repository.  They are hosted on the
Hugging Face dataset repo  afandi794/KG-CORE-full-kgs  (zstd-compressed),
together with the target-relation test queries and the LLM-oracle predicate
files used by the paper.

This script downloads the files for a given KG/task, verifies checksums
(md5 of the decompressed content), decompresses them, and places them under
datasets/ mirroring the layout of the paper's campaign:

    datasets/yago3/train_FG_YAGO3.txt            (Full KG for playsFor /
                                                  isLocatedIn / isAffiliatedTo)
    datasets/yago3/train_FG_graduatedFrom.txt
    datasets/yago3/test_graduatedFrom.txt, llm_preds_graduatedFrom.txt, ...
    datasets/biokg_DIRECT_PARENT/{train_FG,test,llm_preds}.txt
    datasets/mag_hasVenue/{train_FG,test,llm_preds}.txt
    ...

The three BioKG tasks DIRECT_PARENT / PROTEIN_DISEASE / DRUG_ATC share one
identical Full-KG file: it is downloaded once and hard-linked for the other
task directories.

The dataset repo is **public** — no login required (an optional
`hf auth login` gives higher rate limits).  Requires `huggingface_hub` and
the `zstd` binary (decompression only).

Examples
--------
    # one task:
    python download_data.py --kg yago3 --task graduatedFrom

    # all tasks of one KG:
    python download_data.py --kg biokg

    # everything (~30 GB decompressed):
    python download_data.py --all

    # list what is available:
    python download_data.py --list
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
REPO_ID = "afandi794/KG-CORE-full-kgs"
STAGING = REPO_ROOT / "datasets" / ".hf_cache"

G = REPO_ROOT / "datasets"

# task key (kg, task) -> (repo path of the compressed Full KG, dest dir, test/llm repo prefix)
TASKS = {
    ("yago3", "playsFor"):        ("yago3/train_FG_YAGO3.txt.zst",         "yago3",              "yago3"),
    ("yago3", "isLocatedIn"):     ("yago3/train_FG_YAGO3.txt.zst",         "yago3",              "yago3"),
    ("yago3", "isAffiliatedTo"):  ("yago3/train_FG_YAGO3.txt.zst",         "yago3",              "yago3"),
    ("yago3", "graduatedFrom"):   ("yago3/train_FG_graduatedFrom.txt.zst", "yago3",              "yago3"),
    ("yago3", "hasWonPrize"):     ("yago3/train_FG_hasWonPrize.txt.zst",   "yago3",              "yago3"),
    ("biokg", "DIRECT_PARENT"):   ("biokg/train_FG__DIRECT_PARENT-PROTEIN_DISEASE-DRUG_ATC.txt.zst", "biokg_DIRECT_PARENT",   "biokg/DIRECT_PARENT"),
    ("biokg", "PROTEIN_DISEASE"): ("biokg/train_FG__DIRECT_PARENT-PROTEIN_DISEASE-DRUG_ATC.txt.zst", "biokg_PROTEIN_DISEASE", "biokg/PROTEIN_DISEASE"),
    ("biokg", "DRUG_ATC"):        ("biokg/train_FG__DIRECT_PARENT-PROTEIN_DISEASE-DRUG_ATC.txt.zst", "biokg_DRUG_ATC",        "biokg/DRUG_ATC"),
    ("biokg", "SPECIES"):         ("biokg/train_FG_SPECIES.txt.zst",       "biokg_SPECIES",      "biokg/SPECIES"),
    ("biokg", "GO_BP"):           ("biokg/train_FG_GO_BP.txt.zst",         "biokg_GO_BP",        "biokg/GO_BP"),
    ("mag",   "hasVenue"):        ("mag/train_FG_hasVenue.txt.zst",        "mag_hasVenue",       "mag/hasVenue"),
    ("mag",   "hasParent"):       ("mag/train_FG_hasParent.txt.zst",       "mag_hasParent",      "mag/hasParent"),
    ("mag",   "created"):         ("mag/train_FG_created.txt.zst",         "mag_created",        "mag/created"),
    ("mag",   "hasPub"):          ("mag/train_FG_hasPub.txt.zst",          "mag_hasPub",         "mag/hasPub"),
}

# Full-KG files shared by several tasks: repo .zst path -> ordered task keys.
# The first task is the canonical destination; the rest are hard-linked to it.
SHARED_FG = {
    "yago3/train_FG_YAGO3.txt.zst": [
        ("yago3", "playsFor"), ("yago3", "isLocatedIn"), ("yago3", "isAffiliatedTo")],
    "biokg/train_FG__DIRECT_PARENT-PROTEIN_DISEASE-DRUG_ATC.txt.zst": [
        ("biokg", "DIRECT_PARENT"), ("biokg", "PROTEIN_DISEASE"), ("biokg", "DRUG_ATC")],
}

# md5 of the decompressed content, keyed by repo path (without the .zst suffix;
# small plain files are keyed by their repo path). Same values as manifest.md5.
MD5 = {
    "yago3/train_FG_YAGO3.txt": "083d992d6aa26ec4258e9f5b8fd92b4b",
    "yago3/train_FG_graduatedFrom.txt": "2b56f86f6ccca52f16fc36659b7b0933",
    "yago3/train_FG_hasWonPrize.txt": "3afa4c98dcc92684d540c5d7327b6c66",
    "biokg/train_FG__DIRECT_PARENT-PROTEIN_DISEASE-DRUG_ATC.txt": "4854286d4b1b2e8e9a7e8ebab782144c",
    "biokg/train_FG_SPECIES.txt": "d63ca8eda879c4c506b0976cb089f98d",
    "biokg/train_FG_GO_BP.txt": "a451e92e45c8468a131fdd71f4488dc7",
    "mag/train_FG_hasVenue.txt": "1a439289283769ae46224e71dc7800d3",
    "mag/train_FG_hasParent.txt": "0c1a1abd34516b8ae5dd20e1835e4b73",
    "mag/train_FG_created.txt": "bbc5246aeba3da1cf96080b222e10a1f",
    "mag/train_FG_hasPub.txt": "092c93a08846969e263b045cfbd0bee1",
    "yago3/test_playsFor.txt": "3dece0e87b5235c6f851f40913708a10",
    "yago3/llm_preds_playsFor.txt": "46cfe09ba72a95a040b989348e3ad41b",
    "yago3/test_isLocatedIn.txt": "b1109494c38be42e4266be7eb7f7712e",
    "yago3/llm_preds_isLocatedIn.txt": "ff02a0a10b58cb693e3275649b4d4213",
    "yago3/test_isAffiliatedTo.txt": "a8e0fdb51407716635e8e4ea0ae248f5",
    "yago3/llm_preds_isAffiliatedTo.txt": "622d75e93e31daacb7d7a68379b783fc",
    "yago3/test_graduatedFrom.txt": "ba31923d814dc860434004b90b153f67",
    "yago3/llm_preds_graduatedFrom.txt": "5836863102556f05acf7580e3822cd3f",
    "yago3/test_hasWonPrize.txt": "7ad79340e71d1320141c71450279e81d",
    "yago3/llm_preds_hasWonPrize.txt": "6879b23171d23657749346f00ab9e5c1",
    "biokg/DIRECT_PARENT/test.txt": "c2bbf53c8734fd04fde8f6b9a47373a7",
    "biokg/DIRECT_PARENT/llm_preds.txt": "c6bd9fa40c6db8ca6e817c0b518095e8",
    "biokg/PROTEIN_DISEASE/test.txt": "27f3bd361d5bcca8b9798548c725d8ba",
    "biokg/PROTEIN_DISEASE/llm_preds.txt": "9408c2915c9a6222e852740501439626",
    "biokg/DRUG_ATC/test.txt": "bcdb3c24d876c8f9222a95996e9345ee",
    "biokg/DRUG_ATC/llm_preds.txt": "0977897802c7845f21023b91e71b4b76",
    "biokg/SPECIES/test.txt": "04a4183cd2529bcfe0482ea37dff5f78",
    "biokg/SPECIES/llm_preds.txt": "a82830068d387eb670a5723f460f6c4f",
    "biokg/GO_BP/test.txt": "1f80ba1f903d558d1833ab3080ed3ba2",
    "biokg/GO_BP/llm_preds.txt": "b2f7ed95712774e64def27edd2127d74",
    "mag/hasVenue/test.txt": "9561af92a232a9a5e7a1880e78b034f0",
    "mag/hasVenue/llm_preds.txt": "f207298f8662540185c4e8934bc3ece7",
    "mag/hasParent/test.txt": "e289832e44933cd088f3dc284f6cc37f",
    "mag/hasParent/llm_preds.txt": "ed7b076b9885c1ca084d929a48d353f5",
    "mag/created/test.txt": "c10054914570a75cb18f1107cab12910",
    "mag/created/llm_preds.txt": "c3f9f2173d042cdc4d2a5924ddf7e184",
    "mag/hasPub/test.txt": "0becbe465e5fa219bb19bd484d7d1c58",
    "mag/hasPub/llm_preds.txt": "50efd6a87d1314d1345ed4cd435e6d5f",
}

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    raise SystemExit("pip install huggingface_hub")


def md5sum(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_and_decompress(repo_zst: str, dest: Path) -> None:
    """Download one .zst from the HF repo, decompress + verify into dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    want = MD5.get(repo_zst[:-4])
    if dest.is_file():
        got = md5sum(dest)
        if want is None or got == want:
            print(f"[skip] {dest} already present (md5 ok)")
            return
        print(f"[warn] {dest} exists but md5 mismatch — re-downloading")
        dest.unlink()
    got = hf_hub_download(REPO_ID, repo_zst, repo_type="dataset", local_dir=STAGING)
    tmp = dest.with_name(dest.name + ".part")
    subprocess.run(["zstd", "-d", "-f", "-q", got, "-o", str(tmp)], check=True)
    got_md5 = md5sum(tmp)
    if want and got_md5 != want:
        tmp.unlink()
        raise SystemExit(f"Checksum mismatch for {dest}: got {got_md5}, want {want}")
    tmp.replace(dest)
    Path(got).unlink(missing_ok=True)          # free the cached archive
    print(f"[ok  ] {dest}  ({dest.stat().st_size:,} bytes, md5 {got_md5[:12]}…)")


def ensure_fg(kg: str, task: str) -> None:
    """Fetch the Full-KG file for a task, deduplicating shared files."""
    fg_zst, tdir, _ = TASKS[(kg, task)]
    fg_name = f"train_FG_{task}.txt" if kg == "yago3" else "train_FG.txt"
    dest = G / tdir / fg_name

    if fg_zst in SHARED_FG:
        # canonical task first: only it downloads; the others hard-link
        canon_kg, canon_task = SHARED_FG[fg_zst][0]
        canon_name = f"train_FG_{canon_task}.txt" if canon_kg == "yago3" else "train_FG.txt"
        canon = G / TASKS[(canon_kg, canon_task)][1] / canon_name
        if dest == canon:
            fetch_and_decompress(fg_zst, dest)
        elif canon.is_file():
            if not dest.is_file():
                os.link(canon, dest)
                print(f"[link] {dest} → {canon.name} (identical shared Full KG)")
        else:
            fetch_and_decompress(fg_zst, dest)  # standalone download for this task
    else:
        fetch_and_decompress(fg_zst, dest)


def download(repo_path: str, dest: Path) -> None:
    """Download a small (plain) file from the HF repo, verify, place it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    want = MD5.get(repo_path)
    if dest.is_file():
        got = md5sum(dest)
        if want is None or got == want:
            print(f"[skip] {dest} already present (md5 ok)")
            return
        print(f"[warn] {dest} exists but md5 mismatch — re-downloading")
        dest.unlink()
    got = hf_hub_download(REPO_ID, repo_path, repo_type="dataset", local_dir=STAGING)
    if got != str(dest):
        shutil_copy = Path(got).read_bytes()
        dest.write_bytes(shutil_copy)
        Path(got).unlink(missing_ok=True)
    got_md5 = md5sum(dest)
    if want and got_md5 != want:
        dest.unlink()
        raise SystemExit(f"Checksum mismatch for {dest}: got {got_md5}, want {want}")
    print(f"[ok  ] {dest}  ({dest.stat().st_size:,} bytes)")


def get_task(kg: str, task: str) -> None:
    _, tdir, prefix = TASKS[(kg, task)]
    base = G / tdir
    # test queries + LLM-oracle predicate file (small, plain text)
    if kg == "yago3":
        download(f"yago3/test_{task}.txt",     base / f"test_{task}.txt")
        download(f"yago3/llm_preds_{task}.txt", base / f"llm_preds_{task}.txt")
    else:
        download(f"{prefix}/test.txt",      base / "test.txt")
        download(f"{prefix}/llm_preds.txt", base / "llm_preds.txt")
    ensure_fg(kg, task)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", choices=sorted({k for k, _ in TASKS}))
    ap.add_argument("--task", help="task/relation name (e.g. graduatedFrom); use with --kg")
    ap.add_argument("--all", action="store_true", help="download every task")
    ap.add_argument("--list", action="store_true", help="list available tasks and exit")
    args = ap.parse_args()

    if args.list:
        print(f"source repo: {REPO_ID} (zstd-compressed; md5-verified on download)")
        for (kg, task) in sorted(TASKS):
            fg_zst, tdir, _ = TASKS[(kg, task)]
            print(f"  --kg {kg:6s} --task {task:16s} → datasets/{tdir}/   (Full KG: {fg_zst})")
        return

    wanted = []
    if args.all:
        wanted = sorted(TASKS)
    elif args.kg and args.task:
        wanted = [(args.kg, args.task)]
    elif args.kg:
        wanted = sorted((k, t) for (k, t) in TASKS if k == args.kg)
    else:
        ap.error("specify --kg [--task], or --all, or --list")

    from huggingface_hub import whoami
    try:
        whoami()
        print("[hf  ] authenticated (higher rate limits)")
    except Exception:
        print("[hf  ] anonymous access (public repo — no token needed)")

    for kg, task in wanted:
        print(f"\n=== {kg} / {task} ===")
        get_task(kg, task)


if __name__ == "__main__":
    main()
