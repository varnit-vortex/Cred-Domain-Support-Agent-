# Checks that tests write to a throwaway folder, never to the project's data/ folder.

import os

import memory
import paths
import rag_core
import resilience_checkpoint
import server


def test_all_saved_files_use_the_temporary_folder():
    project_data = os.path.join(paths.BASE_DIR, "data")
    for location in (
        memory.CONVERSATIONS_DIR,
        rag_core.CHROMA_PERSIST_DIR,
        server.LOG_FILE,
        resilience_checkpoint.DB_PATH,
    ):
        assert location.startswith(os.environ["CRED_DATA_DIR"])
        assert not location.startswith(project_data)
