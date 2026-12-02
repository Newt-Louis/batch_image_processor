"""1-click entry point: `python app.py` opens the local Gradio UI in the browser."""

import os
import sys
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

# Works both with `uv sync` (editable install) and a plain `pip install -r requirements.txt`.
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if __name__ == "__main__":  # required: worker processes use the 'spawn' start method
    from ui.app import main

    main()
