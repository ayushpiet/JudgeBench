import json
from pathlib import Path
from typing import Any, Union
import yaml
from pydantic import ValidationError
from app.schemas.test_case import TestSuite

def load_suite(path: Union[str, Path]) -> TestSuite:
    """
    Loads a suite from a JSON or YAML file, detects format, validates the schema,
    and returns a validated TestSuite Pydantic model.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Suite file not found: {path_obj}")

    try:
        content = path_obj.read_text(encoding="utf-8")
    except Exception as e:
        raise ValueError(f"Failed to read file content: {e}") from e

    suffix = path_obj.suffix.lower()
    data: Any = None

    if suffix == '.json':
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON in suite file: {e}") from e
    elif suffix in ('.yaml', '.yml'):
        try:
            data = yaml.load(content, Loader=yaml.SafeLoader)
        except yaml.YAMLError as e:
            raise ValueError(f"Malformed YAML in suite file: {e}") from e
    else:
        # Auto-detection
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            try:
                data = yaml.load(content, Loader=yaml.SafeLoader)
            except yaml.YAMLError as e:
                raise ValueError(
                    f"File format could not be detected. Attempted parsing as JSON and YAML, "
                    f"both failed. YAML parsing error: {e}"
                ) from e

    if not isinstance(data, dict):
        raise ValueError("Suite file must contain a top-level dictionary/object.")

    try:
        # Construct and validate TestSuite
        suite = TestSuite(**data)
    except ValidationError as e:
        error_details = []
        for error in e.errors():
            loc = " -> ".join(str(x) for x in error['loc'])
            msg = error['msg']
            error_details.append(f"Field '{loc}': {msg}")
        raise ValueError("Schema validation failed:\n" + "\n".join(error_details)) from e

    return suite
