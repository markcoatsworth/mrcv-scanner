import csv
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from model import ModelBackend

logger = logging.getLogger(__name__)

MAX_RESUME_CHARS = 12_000
MAX_SUMMARY_CHARS = 256


@dataclass
class ScoredResume:
    filename: str
    candidate_name: str = ""
    score: int = 0
    summary: str = ""
    error: str = ""


def _system_prompt(job_description: str) -> str:
    return (
        "You are an expert technical recruiter. Evaluate how well the candidate's resume "
        "matches the job description below. Respond with ONLY a JSON object — no explanation, "
        "no markdown, no code fences — containing exactly these fields:\n"
        '  "candidate_name": full name of the candidate as it appears on the resume\n'
        '  "score": integer 0-100\n'
        f'  "summary": max {MAX_SUMMARY_CHARS} character plain-text summary of how well they fit the role\n\n'
        "Scoring rubric:\n"
        "  90-100: Exceptional match — exceeds most requirements\n"
        "  75-89:  Strong match — meets core requirements with minor gaps\n"
        "  60-74:  Moderate match — meets some requirements but has notable gaps\n"
        "  40-59:  Weak match — meets few requirements\n"
        "  0-39:   Poor match — does not meet most requirements\n\n"
        f"JOB DESCRIPTION:\n{job_description}"
    )


def _user_message(filename: str, resume_text: str) -> str:
    return f"Evaluate this resume.\n\nRESUME ({filename}):\n{resume_text}"


def score_resume(
    backend: ModelBackend,
    job_description: str,
    filename: str,
    resume_text: str,
) -> ScoredResume:
    truncated = resume_text[:MAX_RESUME_CHARS]

    try:
        raw = backend.complete(
            _system_prompt(job_description),
            _user_message(filename, truncated),
        )
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(raw)
        return ScoredResume(
            filename=filename,
            candidate_name=data.get("candidate_name", ""),
            score=data["score"],
            summary=data["summary"][:MAX_SUMMARY_CHARS],
        )
    except Exception as e:
        logger.error(f"Error scoring {filename}: {e}")
        return ScoredResume(filename=filename, error=str(e))


def score_all(
    backend: ModelBackend,
    job_description: str,
    resumes: dict[str, str],
) -> list[ScoredResume]:
    results: list[ScoredResume] = []
    total = len(resumes)
    run_start = time.monotonic()

    for i, (filename, text) in enumerate(resumes.items(), 1):
        logger.info(f"Scoring {i}/{total}: {filename}")
        t0 = time.monotonic()
        result = score_resume(backend, job_description, filename, text)
        elapsed = time.monotonic() - t0
        logger.info(f"Finished {filename} in {elapsed:.1f}s")
        results.append(result)

    total_elapsed = time.monotonic() - run_start
    logger.info(f"All {total} resume(s) scored in {total_elapsed:.1f}s ({total_elapsed/total:.1f}s avg)")

    results.sort(key=lambda r: r.score, reverse=True)
    return results


def write_csv(results: list[ScoredResume], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "filename", "candidate_name", "score", "summary", "error"], quoting=csv.QUOTE_NONNUMERIC)
        writer.writeheader()
        scored = [r for r in results if not r.error]
        failed = [r for r in results if r.error]
        for rank, r in enumerate(scored, 1):
            writer.writerow({
                "rank": rank,
                "filename": r.filename,
                "candidate_name": r.candidate_name,
                "score": r.score,
                "summary": r.summary,
                "error": "",
            })
        for r in failed:
            writer.writerow({
                "rank": "",
                "filename": r.filename,
                "candidate_name": "",
                "score": "",
                "summary": "",
                "error": r.error,
            })


def print_rankings(results: list[ScoredResume]) -> None:
    scored = [r for r in results if not r.error]
    failed = [r for r in results if r.error]

    col_w = 30
    print(f"\n{'#':<4} {'Candidate':<{col_w}} {'File':<{col_w}} {'Score':>5}")
    print("-" * (col_w * 2 + 12))
    for rank, r in enumerate(scored, 1):
        name = (r.candidate_name or "Unknown")[:col_w]
        fname = r.filename[:col_w]
        print(f"{rank:<4} {name:<{col_w}} {fname:<{col_w}} {r.score:>4}/100")

    if failed:
        print("\nFailed to score:")
        for r in failed:
            print(f"  {r.filename}: {r.error}")
    print()
