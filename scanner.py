#!/usr/bin/env python3
import argparse
import io
import logging
import sys
from datetime import datetime
from pathlib import Path

from parser import load_resumes
from scorer import score_all, print_rankings

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

OUTPUT_DIR = Path(__file__).parent / "output"


def load_job_description(job_arg: str) -> str:
    path = Path(job_arg)
    if path.exists() and path.is_file():
        return path.read_text(encoding="utf-8", errors="replace").strip()
    return job_arg.strip()


def job_label(job_arg: str) -> str:
    path = Path(job_arg)
    if path.exists() and path.is_file():
        return path.stem
    return "job"


def write_output(content: str, label: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUTPUT_DIR / f"{label}_{timestamp}.txt"
    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score and rank resumes against a job description using Claude AI."
    )
    parser.add_argument(
        "--job",
        required=True,
        help="Path to a job description file (jobs/*.txt), or inline text.",
    )
    parser.add_argument(
        "--resumes",
        default=str(Path(__file__).parent / "resumes"),
        help="Path to a folder containing resume files (default: ./resumes/).",
    )
    args = parser.parse_args()

    job_description = load_job_description(args.job)
    if not job_description:
        print("Error: job description is empty.", file=sys.stderr)
        sys.exit(1)

    resumes_dir = Path(args.resumes)
    if not resumes_dir.is_dir():
        print(f"Error: '{args.resumes}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    resumes = load_resumes(resumes_dir)
    if not resumes:
        print(f"No supported resume files found in '{args.resumes}'.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(resumes)} resume(s). Scoring against job description...\n")

    results = score_all(job_description, resumes)

    # Capture output so it goes to both stdout and the results file
    buffer = io.StringIO()
    _stdout = sys.stdout
    sys.stdout = buffer
    print_rankings(results)
    sys.stdout = _stdout

    output_text = buffer.getvalue()
    print(output_text, end="")

    out_path = write_output(output_text, job_label(args.job))
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
