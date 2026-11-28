#!/usr/bin/env python3
"""Entry point for AssetList GUI application."""
import sys
from pathlib import Path

# Add project root to path so 'src' becomes a proper package
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# Now run the GUI module
if __name__ == "__main__":
    from src.gui.main_window import main
    main()