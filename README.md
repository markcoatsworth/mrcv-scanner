# mrcv-scanner

> **Note:** This is an initial template. Local model integration is not yet configured — see `scorer.py` to wire up your model before running.

A command-line tool that scores and ranks a folder of resumes against a job description using a locally hosted AI model.

## Requirements

[uv](https://docs.astral.sh/uv/) — a Python package manager that handles dependencies automatically.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Usage

1. Drop resume files (PDF, DOCX, or TXT) into the `resumes/` folder.
2. Add a job description as a `.txt` file in the `jobs/` folder.
3. Run the scanner:

```bash
uv run scanner.py --job jobs/hpc_systems_administrator.txt
```

Results are printed to the terminal and saved automatically to `output/`.

## Project structure

```
mrcv-scanner/
├── jobs/        # job description files (.txt)
├── resumes/     # input resumes — contents are gitignored
├── output/      # scored results — contents are gitignored
├── parser.py    # extracts text from PDF, DOCX, and TXT files
├── scorer.py    # scores resumes against the job description
└── scanner.py   # CLI entry point
```

## Supported resume formats

- PDF (`.pdf`)
- Word document (`.docx`)
- Plain text (`.txt`)
