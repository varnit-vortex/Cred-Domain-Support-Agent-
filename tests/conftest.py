# ==============================================================================
# File: tests/conftest.py
# What this file does in plain English:
# Runs before any test. It points all saved files at a throwaway folder, and
# removes AI keys from the environment so no test can call a paid online service.
# ==============================================================================

import os
import tempfile

_TEMP_DATA = tempfile.TemporaryDirectory(prefix="cred-tests-")
os.environ["CRED_DATA_DIR"] = _TEMP_DATA.name

for _name in ("GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(_name, None)
