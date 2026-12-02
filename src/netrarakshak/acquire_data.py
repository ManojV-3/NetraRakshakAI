"""Dataset acquisition helper for APTOS 2019 and IDRiD grading datasets."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from src.netrarakshak.config import (
    APTOS_COMPETITION,
    IDRID_OFFICIAL_URL,
    RAW_APTOS_DIR,
    RAW_IDRID_DIR,
)


def find_kaggle_executable() -> str | None:
    """Locate the Kaggle CLI executable in the current environment or PATH."""
    scripts_dir = Path(sys.executable).resolve().parent
    for candidate_name in ("kaggle.exe", "kaggle"):
        local_candidate = scripts_dir / candidate_name
        if local_candidate.exists():
            return str(local_candidate)
    return shutil.which("kaggle")


def has_kaggle_credentials_configured() -> tuple[bool, list[str]]:
    """Check whether Kaggle credentials exist in environment variables or ~/.kaggle."""
    found: list[str] = []
    if os.environ.get("KAGGLE_API_TOKEN"):
        found.append("env:KAGGLE_API_TOKEN")
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        found.append("env:KAGGLE_USERNAME+KAGGLE_KEY")

    kaggle_dir = Path.home() / ".kaggle"
    for filename in ("access_token", "kaggle.json"):
        path = kaggle_dir / filename
        try:
            if path.exists():
                found.append(str(path))
        except OSError:
            pass
    return (len(found) > 0), found


def check_aptos_access(kaggle_exe: str) -> tuple[bool, str]:
    """Verify Kaggle CLI authentication and APTOS 2019 competition access."""
    try:
        proc = subprocess.run(
            [kaggle_exe, "competitions", "files", "-c", APTOS_COMPETITION],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except OSError as exc:
        return False, f"Failed to execute Kaggle CLI: {exc}"
    except subprocess.TimeoutExpired:
        return False, "Timed out while checking Kaggle API access."

    combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
    if proc.returncode == 0:
        return True, combined_output
    return False, combined_output


def extract_zip_safely(zip_path: Path, target_dir: Path) -> list[Path]:
    """Extract a ZIP archive without overwriting existing files or escaping target_dir."""
    extracted: list[Path] = []
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest_path = (resolved_target / member.filename).resolve()
            if resolved_target not in dest_path.parents and dest_path != resolved_target:
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            if member.is_dir():
                dest_path.mkdir(parents=True, exist_ok=True)
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if not dest_path.exists():
                with zf.open(member, "r") as src, open(dest_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(dest_path)
    return extracted


def acquire_aptos(dest_dir: Path, skip_download: bool = False) -> bool:
    """Check access, download (if needed), and extract APTOS 2019 dataset."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    train_csv = dest_dir / "train.csv"
    train_images = dest_dir / "train_images"

    if train_csv.exists() and train_images.exists() and any(train_images.iterdir()):
        print(f"[APTOS] Already extracted at {dest_dir}. Skipping download.")
        return True

    archive_path = dest_dir / f"{APTOS_COMPETITION}.zip"
    if not archive_path.exists() and not skip_download:
        kaggle_exe = find_kaggle_executable()
        if kaggle_exe is None:
            print("[APTOS] Kaggle CLI not found. Install it with: pip install kaggle six")
            return False

        creds_ok, cred_sources = has_kaggle_credentials_configured()
        print(f"[APTOS] Kaggle CLI: {kaggle_exe}")
        print(
            "[APTOS] Local credential sources: "
            + (", ".join(cred_sources) if creds_ok else "none detected")
        )

        access_ok, detail = check_aptos_access(kaggle_exe)
        if not access_ok:
            print("[APTOS] Cannot access competition files yet.")
            print(f"[APTOS] Kaggle output:\n{detail}\n")
            print("Required manual steps for APTOS 2019:")
            print("  1. Authenticate Kaggle CLI via OAuth (`kaggle auth login`) or place an API token in")
            print(f"     `{Path.home() / '.kaggle' / 'access_token'}` (or legacy `kaggle.json`).")
            print("  2. Visit https://www.kaggle.com/c/aptos2019-blindness-detection/rules and accept")
            print("     the competition rules in your Kaggle account.")
            print("  3. Re-run: python acquire_data.py")
            return False

        print(f"[APTOS] Downloading {APTOS_COMPETITION} into {dest_dir}...")
        proc = subprocess.run(
            [kaggle_exe, "competitions", "download", "-c", APTOS_COMPETITION, "-p", str(dest_dir)],
            text=True,
        )
        if proc.returncode != 0:
            print("[APTOS] Download failed. Check competition rules acceptance and network access.")
            return False

    if archive_path.exists():
        print(f"[APTOS] Extracting {archive_path.name}...")
        extracted = extract_zip_safely(archive_path, dest_dir)
        print(f"[APTOS] Extracted {len(extracted)} new file(s) into {dest_dir}.")

    for nested_zip in dest_dir.glob("*.zip"):
        if nested_zip == archive_path:
            continue
        sub_target = dest_dir / nested_zip.stem
        if not sub_target.exists() or not any(sub_target.iterdir()):
            print(f"[APTOS] Extracting nested archive {nested_zip.name}...")
            extract_zip_safely(nested_zip, sub_target)

    if train_csv.exists() and train_images.exists() and any(train_images.iterdir()):
        print(f"[APTOS] Ready at {dest_dir}.")
        return True

    print(f"[APTOS] Expected files (`train.csv` and `train_images/`) not yet complete in {dest_dir}.")
    return False


def acquire_idrid(dest_dir: Path) -> bool:
    """Check for IDRiD Disease Grading files, extracting local ZIPs if provided."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    for zip_file in sorted(dest_dir.glob("*.zip")):
        print(f"[IDRiD] Found archive {zip_file.name}; extracting safely into {dest_dir}...")
        extracted = extract_zip_safely(zip_file, dest_dir)
        print(f"[IDRiD] Extracted {len(extracted)} new file(s).")

    csv_candidates = list(dest_dir.rglob("*Disease Grading*.csv"))
    image_candidates = list(dest_dir.rglob("IDRiD_*.jpg")) + list(dest_dir.rglob("IDRiD_*.png"))
    if csv_candidates and image_candidates:
        print(
            f"[IDRiD] Found {len(csv_candidates)} grading CSV(s) and "
            f"{len(image_candidates)} grading image(s) under {dest_dir}."
        )
        return True

    print("[IDRiD] Grading dataset not found locally.")
    print("Why automatic download is not possible:")
    print(f"  IDRiD is hosted as Open Access on IEEE DataPort ({IDRID_OFFICIAL_URL}),")
    print("  which requires signing in with an IEEE account via browser before downloading.")
    print("Required manual steps for IDRiD:")
    print(f"  1. Open {IDRID_OFFICIAL_URL} and sign in with a free IEEE account.")
    print("  2. Download the 'Disease Grading' archive (e.g., `B. Disease Grading.zip`).")
    print(f"  3. Place the ZIP (or extracted folder) inside: {dest_dir}")
    print("  4. Re-run: python acquire_data.py --idrid-only")
    return False


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset acquisition."""
    parser = argparse.ArgumentParser(
        description="Verify access, download (APTOS), and extract APTOS 2019 & IDRiD datasets."
    )
    parser.add_argument("--aptos-dir", type=Path, default=RAW_APTOS_DIR)
    parser.add_argument("--idrid-dir", type=Path, default=RAW_IDRID_DIR)
    parser.add_argument("--aptos-only", action="store_true")
    parser.add_argument("--idrid-only", action="store_true")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only extract existing local archives without calling Kaggle API.",
    )
    return parser.parse_args()


def main() -> int:
    """Run dataset acquisition checks and extraction."""
    args = parse_args()
    run_aptos = not args.idrid_only
    run_idrid = not args.aptos_only

    aptos_ok = acquire_aptos(args.aptos_dir, skip_download=args.skip_download) if run_aptos else True
    idrid_ok = acquire_idrid(args.idrid_dir) if run_idrid else True

    if aptos_ok and idrid_ok:
        print("\nAll requested datasets are ready for preparation.")
        return 0
    print("\nOne or more datasets still require manual action (see details above).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
