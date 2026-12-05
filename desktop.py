"""Lance Hangar Robotique depuis les sources ou le bundle macOS."""
import sys

if __name__ == "__main__":
    if sys.argv[1:] == ["--interpret"]:
        from application_mac.language import main
    else:
        from application_mac.desktop import main
    sys.exit(main())
