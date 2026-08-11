import json
import re
from pydantic import ValidationError
from app.schemas.verdict import StructuredVerdict

class VerdictParsingError(ValueError):
    """Exception raised when structured verdict parsing fails."""
    pass

def parse_verdict(raw_text: str) -> StructuredVerdict:
    """
    Parses LLM raw text, extracts the JSON block (handling whitespace, fences,
    or embedding), validates it against StructuredVerdict schema, and returns it.
    """
    if not raw_text or not raw_text.strip():
        raise VerdictParsingError("Empty or blank raw text provided.")

    try:
        json_str = _extract_json_string(raw_text)
    except Exception as e:
        raise VerdictParsingError(f"Failed to locate JSON payload: {e}") from e

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise VerdictParsingError(f"Malformed JSON: {e}") from e

    if not isinstance(data, dict):
        raise VerdictParsingError("Parsed JSON is not a dictionary/object.")

    try:
        return StructuredVerdict(**data)
    except ValidationError as e:
        error_details = []
        for error in e.errors():
            loc = " -> ".join(str(x) for x in error['loc'])
            msg = error['msg']
            error_details.append(f"Field '{loc}': {msg}")
        raise VerdictParsingError("Validation failed:\n" + "\n".join(error_details)) from e

def _extract_json_string(text: str) -> str:
    # Try finding Markdown code block first
    code_block_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if code_block_match:
        content = code_block_match.group(1).strip()
        if content.startswith('{') and content.endswith('}'):
            return content

    # Find the outermost curly braces in the entire text
    start_idx = text.find('{')
    end_idx = text.rfind('}')
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return text[start_idx:end_idx+1].strip()

    raise ValueError("No JSON object block found.")
