"""Typed exception hierarchy for DocFlow.

Each exception maps to an HTTP response via the (not yet implemented)
exception handlers registered in main.py. Defining the hierarchy here
keeps every phase raising the same small set of typed errors instead of
bare Exception/ValueError.
"""


class DocFlowError(Exception):
    """Base class for all DocFlow-specific errors."""


class UnsupportedFileTypeError(DocFlowError):
    """Raised when an uploaded file does not match a supported input type."""


class UnsupportedLanguageError(DocFlowError):
    """Raised when a document is written in a script DocFlow cannot process.

    V2 targets the six Latin-script languages Amazon Textract reads
    (en/es/fr/de/it/pt). A document that is predominantly Devanagari, CJK,
    Arabic, Cyrillic, Hebrew, Greek or Thai is rejected honestly rather than
    silently garbled into blanks or tofu (Section 8.1)."""


class FileTooLargeError(DocFlowError):
    """Raised when an uploaded file exceeds MAX_UPLOAD_MB."""


class JobNotFoundError(DocFlowError):
    """Raised when a job id does not exist."""


class BatchNotFoundError(DocFlowError):
    """Raised when a batch id does not exist."""


class JobNotCompleteError(DocFlowError):
    """Raised when a result is requested for a job that has not completed."""


class InvalidJobTransitionError(DocFlowError):
    """Raised when a job status transition violates the state machine (Section 3.3)."""


class PipelinePhaseError(DocFlowError):
    """Raised when a pipeline phase fails; carries the phase name for diagnosis."""

    def __init__(self, phase: str, message: str):
        self.phase = phase
        super().__init__(message)


class EditNotSupportedError(DocFlowError):
    """Raised when a job's result cannot be edited in place -- it was rendered
    on the V1 blank-canvas fallback (no source.pdf), or its on-disk artifacts
    (udm.json / result.pdf) are missing. Maps to 409."""


class EditConflictError(DocFlowError):
    """Raised when an edit is already being applied to the same job -- edits do
    not queue; the client retries when the in-flight one finishes. Maps to 409."""


class EditValidationError(DocFlowError):
    """Raised when an edit patch violates the rules: unknown block id, a locked
    (protected artwork) block, a degenerate or off-page bbox, a missing image
    asset, nothing to reset. Maps to 422."""


class EditRenderError(DocFlowError):
    """Raised when the re-render after an edit fails. The previous result.pdf
    and udm.json are left untouched (render-to-temp + atomic swap). Maps to 500."""


class UnauthorizedError(DocFlowError):
    """Raised when a request to a gated route carries no valid session (missing,
    unknown, or expired session cookie). Maps to 401 -- the client redirects to
    the login page."""


class InvalidCredentialsError(DocFlowError):
    """Raised when a login presents a username/password that does not match.
    Maps to 401. The message is deliberately GENERIC (does not say which of the
    two was wrong) so it cannot be used to enumerate valid usernames."""
