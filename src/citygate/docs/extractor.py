"""Extract structured fields from filing text with an LLM, validating and retrying.

Nothing here calls a model. The caller supplies a ``Completer`` (an Anthropic client wrapper, a
local bridge, or a fake in tests), and the optimiser never depends on this path: it reads the
supply terms deterministically (see ``supply_terms.py``).
"""

import json
from typing import Protocol

from pydantic import ValidationError

from citygate.docs.schema import FilingExtraction

MAX_ATTEMPTS = 3

SYSTEM_PROMPT = """You extract key fields from regulatory filings of a gas utility.
Answer with one JSON object and nothing else. It must match this JSON schema:
{schema}

Rules:
- Use the current period only, not prior-year comparison columns.
- Convert amounts to US dollars. A table headed "in millions" means multiply by 1,000,000.
- "page" is the number in the [page N] marker of the text you read the value from.
- Use null for a value the text does not state. Do not guess."""


class Completer(Protocol):
    """Anything that turns a system prompt and a user prompt into text."""

    def complete(self, system: str, user: str) -> str: ...


class ExtractionError(Exception):
    """The model never produced output that passes the schema."""


def extract_filing(
    completer: Completer, context: str, description: str = "", max_attempts: int = MAX_ATTEMPTS
) -> FilingExtraction:
    """Ask for the fields, and on invalid output show the model its error and ask again."""
    schema = json.dumps(FilingExtraction.model_json_schema())
    system = SYSTEM_PROMPT.format(schema=schema)
    header = f"Filing: {description}\n\n" if description else ""
    prompt = f"{header}Filing excerpts:\n\n{context}"
    user = prompt

    last_error = ""
    for _ in range(max_attempts):
        reply = completer.complete(system, user)
        try:
            return FilingExtraction.model_validate_json(_strip_code_fence(reply))
        except ValidationError as error:
            last_error = str(error)
            user = (
                f"{prompt}\n\n"
                f"Your previous answer was invalid:\n{last_error}\nReturn corrected JSON only."
            )
    raise ExtractionError(f"No valid output after {max_attempts} attempts: {last_error}")


def _strip_code_fence(reply: str) -> str:
    text = reply.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].removesuffix("```")
    return text.strip()
