from .cache import ResponseCache
from .diff import DiffReport, diff_runs
from .html_report import render_diff_html, render_matrix_html, render_run_html
from .models import (
    AssertionResult,
    CaseResult,
    EvalCase,
    EvalSuite,
    MatrixEntry,
    MatrixResult,
    ProviderResponse,
    SuiteResult,
    ToolCall,
    TrialResult,
)
from .pricing import estimate_cost_usd, load_pricing_file
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    OllamaProvider,
    OpenAICompatProvider,
    OpenAIResponsesProvider,
    Provider,
)
from .report import format_junit_xml, format_sarif
from .runner import load_suite, run_matrix, run_suite, validate_suite

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "AnthropicProvider",
    "AssertionResult",
    "CaseResult",
    "DiffReport",
    "EvalCase",
    "EvalSuite",
    "GeminiProvider",
    "MatrixEntry",
    "MatrixResult",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatProvider",
    "OpenAIResponsesProvider",
    "Provider",
    "ProviderResponse",
    "ResponseCache",
    "SuiteResult",
    "ToolCall",
    "TrialResult",
    "diff_runs",
    "estimate_cost_usd",
    "format_junit_xml",
    "format_sarif",
    "load_pricing_file",
    "load_suite",
    "render_diff_html",
    "render_matrix_html",
    "render_run_html",
    "run_matrix",
    "run_suite",
    "validate_suite",
]
