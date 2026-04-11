import sys

if __name__ == '__main__':
    # If --tui flag is passed (or no args), launch the TUI
    if '--tui' in sys.argv or len(sys.argv) == 1:
        from .tui.app import run_tui
        run_tui()
    else:
        from .main import cli_entry
        cli_entry()
