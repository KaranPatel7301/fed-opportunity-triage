import os
import pathlib
import sys
import tempfile

# Tests never touch the network or the developer's real cache, whatever .env says.
# Must run before triage.config is imported (it reads the environment once).
os.environ["TRIAGE_MODE"] = "offline"
os.environ["TRIAGE_CACHE_DIR"] = tempfile.mkdtemp(prefix="triage-test-cache-")
os.environ["TRIAGE_LLM_CACHE"] = "0"
os.environ.setdefault("ANTHROPIC_API_KEY", "test-not-used")

sys.path.insert(0, str(pathlib.Path(__file__).parent))
