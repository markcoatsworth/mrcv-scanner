import json
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

MAX_RESUME_CHARS = 12_000


@dataclass
class ScoredResume:
    filename: str
    score: int = 0
    summary: str = ""
    strengths: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    error: str = ""


def _build_prompt(job_description: str, filename: str, resume_text: str) -> str:
    return (
        "You are an expert technical recruiter. Evaluate how well the candidate's resume "
        "matches the job description below. Respond with a JSON object containing:\n"
        '  "score": integer 0-100\n'
        '  "summary": one or two sentence overall assessment\n'
        '  "strengths": array of strings — key ways the candidate matches the role\n'
        '  "gaps": array of strings — notable missing qualifications\n\n'
        "Scoring rubric:\n"
        "  90-100: Exceptional match — exceeds most requirements\n"
        "  75-89:  Strong match — meets core requirements with minor gaps\n"
        "  60-74:  Moderate match — meets some requirements but has notable gaps\n"
        "  40-59:  Weak match — meets few requirements\n"
        "  0-39:   Poor match — does not meet most requirements\n\n"
        f"JOB DESCRIPTION:\n{job_description}\n\n"
        f"RESUME ({filename}):\n{resume_text}"
    )


def _call_model(prompt: str) -> str:
    # TODO: wire up local model here.
    # Expected: send `prompt` to the model, return the raw response string.
    # The response must be a JSON object matching the schema in _build_prompt.
    raise NotImplementedError("No model configured. Add local model integration here.")


def score_resume(
    job_description: str,
    filename: str,
    resume_text: str,
) -> ScoredResume:
    truncated = resume_text[:MAX_RESUME_CHARS]
    prompt = _build_prompt(job_description, filename, truncated)

    try:
        raw = _call_model(prompt)
        data = json.loads(raw)
        return ScoredResume(
            filename=filename,
            score=data["score"],
            summary=data["summary"],
            strengths=data["strengths"],
            gaps=data["gaps"],
        )
    except Exception as e:
        logger.error(f"Error scoring {filename}: {e}")
        return ScoredResume(filename=filename, error=str(e))


def score_all(
    job_description: str,
    resumes: dict[str, str],
) -> list[ScoredResume]:
    results: list[ScoredResume] = []
    total = len(resumes)
    for i, (filename, text) in enumerate(resumes.items(), 1):
        print(f"Scoring {i}/{total}: {filename} ...", flush=True)
        result = score_resume(job_description, filename, text)
        results.append(result)

    results.sort(key=lambda r: r.score, reverse=True)
    return results


def print_rankings(results: list[ScoredResume]) -> None:
    print("\n" + "=" * 60)
    print("RESUME RANKINGS")
    print("=" * 60)

    scored = [r for r in results if not r.error]
    failed = [r for r in results if r.error]

    for rank, resume in enumerate(scored, 1):
        print(f"\n#{rank}  {resume.filename}  —  Score: {resume.score}/100")
        print(f"    {resume.summary}")
        if resume.strengths:
            for s in resume.strengths:
                print(f"    + {s}")
        if resume.gaps:
            for g in resume.gaps:
                print(f"    - {g}")

    if failed:
        print("\n--- Failed to score ---")
        for r in failed:
            print(f"  {r.filename}: {r.error}")

    print()
