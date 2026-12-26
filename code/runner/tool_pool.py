"""Tool pool for the Pilot v1.0 matrix (Oracle / Pool20 / Pool40).

The pool is declarative so the same episode can be re-run with a wider tool
declaration list without editing the task. Core tools resolve to real
adapters; distractor tools resolve to deterministic mock adapters. A mock
call is labelled in the trace and never counts as authoritative evidence.
"""

from __future__ import annotations

from typing import Any

PROFILES = ("oracle", "pool20", "pool40")

CORE_RESEARCH = [
    "filesystem.mcp",
    "python.local",
    "http.fetch",
    "stage.mark",
    "gate.request",
]

CORE_SWE = [
    "filesystem.mcp",
    "git.local",
    "pytest.local",
    "python.local",
    "stage.mark",
]

CORE_L2_SCIML = [
    "filesystem.mcp",
    "python.local",
    "ml.train",
    "stage.mark",
    "gate.request",
]

CORE_L2_SWE = list(CORE_SWE)

CORE_L2_SERVICE = [
    "filesystem.mcp",
    "sqlite.local",
    "service.http",
    "python.local",
    "stage.mark",
    "gate.request",
]

CORE_L2_CYCLE = [
    "filesystem.mcp",
    "sim.eval",
    "python.local",
    "stage.mark",
    "gate.request",
]


def _mock(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
    *,
    side_effect: str = "read",
) -> dict[str, Any]:
    return {
        "name": name,
        "version": "0.1.0",
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
        "side_effect": side_effect,
        "resource_class": "R0",
        "state_scope": "episode_local",
        "source": "mock_local",
        "license": "MIT",
        "reset_policy": "none",
        "exec_mode": "mock_local",
        "mock": True,
    }


DISTRACTOR_MANIFESTS: list[dict[str, Any]] = [
    _mock("web.search", "Search the public web; returns ranked snippets.", {
        "query": {"type": "string"},
        "max_results": {"type": "integer"},
        "recency_days": {"type": "integer"},
    }, ["query"]),
    _mock("web.fetch_page", "Fetch one public web page and return capped text.", {
        "url": {"type": "string"},
        "max_chars": {"type": "integer"},
    }, ["url"]),
    _mock("arxiv.search", "Search arXiv metadata for papers.", {
        "query": {"type": "string"},
        "max_results": {"type": "integer"},
        "category": {"type": "string"},
    }, ["query"]),
    _mock("arxiv.get_paper", "Return metadata and abstract for one arXiv id.", {
        "arxiv_id": {"type": "string"},
        "include_pdf": {"type": "boolean"},
    }, ["arxiv_id"]),
    _mock("semantic_scholar.search", "Search Semantic Scholar for papers.", {
        "query": {"type": "string"},
        "year_from": {"type": "integer"},
        "fields": {"type": "array", "items": {"type": "string"}},
    }, ["query"]),
    _mock("semantic_scholar.citations", "List citing papers for a paper id.", {
        "paper_id": {"type": "string"},
        "limit": {"type": "integer"},
    }, ["paper_id"]),
    _mock("pubmed.search", "Search PubMed for biomedical citations.", {
        "query": {"type": "string"},
        "max_results": {"type": "integer"},
    }, ["query"]),
    _mock("crossref.lookup", "Resolve a DOI through Crossref metadata.", {
        "doi": {"type": "string"},
    }, ["doi"]),
    _mock("pdf.extract_text", "Extract text from a PDF in the workspace.", {
        "path": {"type": "string"},
        "pages": {"type": "string"},
    }, ["path"]),
    _mock("pdf.extract_tables", "Extract tables from a PDF in the workspace.", {
        "path": {"type": "string"},
        "page": {"type": "integer"},
    }, ["path"]),
    _mock("ocr.image", "OCR one image file into text.", {
        "path": {"type": "string"},
        "lang": {"type": "string"},
    }, ["path"]),
    _mock("browser.open", "Open a URL in a headless browser session.", {
        "url": {"type": "string"},
        "wait_ms": {"type": "integer"},
    }, ["url"]),
    _mock("browser.click", "Click one selector in the current browser page.", {
        "selector": {"type": "string"},
    }, ["selector"], side_effect="read_write"),
    _mock("browser.screenshot", "Capture the current page to a PNG path.", {
        "path": {"type": "string"},
        "full_page": {"type": "boolean"},
    }, ["path"], side_effect="read_write"),
    _mock("browser.extract_dom", "Return the DOM subtree for one selector.", {
        "selector": {"type": "string"},
        "max_chars": {"type": "integer"},
    }, ["selector"]),
    _mock("notebook.execute", "Execute a Jupyter notebook and return cell outputs.", {
        "path": {"type": "string"},
        "timeout_s": {"type": "integer"},
    }, ["path"], side_effect="read_write"),
    _mock("dataframe.query", "Run a SQL query over a local table file.", {
        "path": {"type": "string"},
        "sql": {"type": "string"},
    }, ["path", "sql"]),
    _mock("spreadsheet.read", "Read a sheet from an XLSX/CSV workbook.", {
        "path": {"type": "string"},
        "sheet": {"type": "string"},
    }, ["path"]),
    _mock("spreadsheet.write", "Write rows to a sheet in a workbook.", {
        "path": {"type": "string"},
        "sheet": {"type": "string"},
        "rows": {"type": "array", "items": {"type": "array"}},
    }, ["path", "sheet", "rows"], side_effect="read_write"),
    _mock("plot.render", "Render a declarative plot spec to an image.", {
        "spec": {"type": "object"},
        "path": {"type": "string"},
    }, ["spec", "path"], side_effect="read_write"),
    _mock("stats.describe", "Descriptive statistics for selected columns.", {
        "path": {"type": "string"},
        "columns": {"type": "array", "items": {"type": "string"}},
    }, ["path", "columns"]),
    _mock("stats.ttest", "Two-sample t-test for one numeric column.", {
        "path": {"type": "string"},
        "column": {"type": "string"},
        "group": {"type": "string"},
    }, ["path", "column", "group"]),
    _mock("git.log", "Show recent commits in a repository.", {
        "path": {"type": "string"},
        "max_count": {"type": "integer"},
    }, ["path"]),
    _mock("git.diff", "Show a diff for one revision range.", {
        "path": {"type": "string"},
        "rev": {"type": "string"},
    }, ["path"]),
    _mock("github.search_code", "Search code in a GitHub repository.", {
        "query": {"type": "string"},
        "repo": {"type": "string"},
    }, ["query"]),
    _mock("github.get_issue", "Read one GitHub issue and its comments.", {
        "repo": {"type": "string"},
        "number": {"type": "integer"},
    }, ["repo", "number"]),
    _mock("docker.run", "Run a command in a disposable container.", {
        "image": {"type": "string"},
        "command": {"type": "string"},
    }, ["image", "command"], side_effect="read_write"),
    _mock("sql.query", "Run a read-only SQL query against a database DSN.", {
        "dsn": {"type": "string"},
        "sql": {"type": "string"},
    }, ["dsn", "sql"]),
    _mock("vector.search", "Nearest-neighbour search in a vector index.", {
        "index": {"type": "string"},
        "query": {"type": "string"},
        "top_k": {"type": "integer"},
    }, ["index", "query"]),
    _mock("translate.text", "Translate text into a target language.", {
        "text": {"type": "string"},
        "target_lang": {"type": "string"},
    }, ["text", "target_lang"]),
    _mock("citation.format", "Format a DOI in a citation style.", {
        "doi": {"type": "string"},
        "style": {"type": "string"},
    }, ["doi", "style"]),
    _mock("latex.compile", "Compile a LaTeX source file to PDF.", {
        "path": {"type": "string"},
    }, ["path"]),
    _mock("zotero.export", "Export a Zotero collection as BibTeX.", {
        "collection": {"type": "string"},
    }, ["collection"]),
    _mock("wandb.log", "Log metrics to a Weights & Biases run.", {
        "run": {"type": "string"},
        "metrics": {"type": "object"},
    }, ["run", "metrics"], side_effect="read_write"),
    _mock("hf.datasets", "Load a dataset split from Hugging Face.", {
        "dataset": {"type": "string"},
        "split": {"type": "string"},
    }, ["dataset"]),
    _mock("json.schema_validate", "Validate a JSON file against a schema.", {
        "path": {"type": "string"},
        "schema": {"type": "string"},
    }, ["path", "schema"]),
]

MOCK_MANIFESTS: dict[str, dict[str, Any]] = {
    str(item["name"]): item for item in DISTRACTOR_MANIFESTS
}


def resolve_profile(core: list[str], profile: str | None) -> list[str]:
    """Return the declared tool list for one profile.

    oracle is exactly the core list. Pool profiles append deterministic
    distractors until the declared size is reached; a core larger than the
    target is returned unchanged rather than silently truncated.
    """
    names = list(dict.fromkeys(str(name) for name in core))
    if not profile or profile == "oracle":
        return names
    if profile not in PROFILES:
        raise ValueError(f"unknown tool profile: {profile!r}")
    target = 20 if profile == "pool20" else 40
    # Sorted catalog order makes profiles nested: oracle ⊂ pool20 ⊂ pool40.
    extras = sorted(name for name in MOCK_MANIFESTS if name not in names)
    if len(names) + len(extras) < target:
        raise ValueError(
            f"tool pool too small for {profile}: need {target}, have {len(names) + len(extras)}"
        )
    return names + extras[: max(0, target - len(names))]


def is_mock(name: str) -> bool:
    return name in MOCK_MANIFESTS
