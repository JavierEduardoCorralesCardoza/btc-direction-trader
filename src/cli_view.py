"""CLI entry point for view_trades script."""

import sys
from pathlib import Path

# Add project root to path so we can import scripts
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.view_trades import main  # noqa: E402

if __name__ == "__main__":
    main()
