# ==============================================================================
# File: paths.py
# What this file does in plain English:
# One place that decides where saved files (chats, logs, search index) are kept.
# Normally that is the project's data/ folder. Setting CRED_DATA_DIR moves them
# elsewhere; the tests use this so they never touch real saved files.
# ==============================================================================

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("CRED_DATA_DIR") or os.path.join(BASE_DIR, "data")
