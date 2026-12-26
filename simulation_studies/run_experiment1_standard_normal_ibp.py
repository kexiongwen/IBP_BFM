"""Section 6.1, scenario 1 with standard normal initialization."""

if __name__ == "__main__":
    if not __package__ and "__file__" in globals():
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from simulation_studies._runner import main

    main(1, "standard_normal")
