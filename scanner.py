#!/usr/bin/env python3
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from model import TransformersBackend
from parser import load_resumes
from scorer import score_all, print_rankings, write_csv

OUTPUT_DIR = Path(__file__).parent / "output"


def configure_logging(label: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUTPUT_DIR / f"{label}_{timestamp}.log"

    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)

    return log_path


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score and rank resumes against a job description using a local AI model."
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
    parser.add_argument(
        "--model",
        default="microsoft/Phi-4-mini-instruct",
        help="HuggingFace model ID (default: microsoft/Phi-4-mini-instruct).",
    )
    args = parser.parse_args()

    label = job_label(args.job)
    log_path = configure_logging(label)

    job_description = load_job_description(args.job)
    if not job_description:
        logging.error("Job description is empty.")
        sys.exit(1)

    resumes_dir = Path(args.resumes)
    if not resumes_dir.is_dir():
        logging.error(f"'{args.resumes}' is not a directory.")
        sys.exit(1)

    resumes = load_resumes(resumes_dir)
    if not resumes:
        logging.error(f"No supported resume files found in '{args.resumes}'.")
        sys.exit(1)

    logging.info(f"Logging to: {log_path}")
    logging.info(f"Found {len(resumes)} resume(s). Scoring against job description...")

    backend = TransformersBackend(model=args.model)
    results = score_all(backend, job_description, resumes)

    print_rankings(results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"{label}_{timestamp}.csv"
    write_csv(results, csv_path)
    logging.info(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    main()
