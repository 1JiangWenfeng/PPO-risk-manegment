"""Reuse the frozen sweep engine with five predeclared lower-stock mappings."""
import argparse
from pathlib import Path
from datetime import datetime

import run_hmm_mapping_sweep as sweep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    sweep.CONFIG = sweep.REPO/"configs/hmm-cvar-lower-mapping.json"
    identity = {str(Path(__file__).resolve()): sweep.digest(Path(__file__)),
                str(sweep.CONFIG): sweep.digest(sweep.CONFIG)}
    sweep.save_json(output/"launcher.json", identity)
    try:
        sweep.run(output)
    except Exception as exc:
        sweep.save_json(output/"failed.json", dict(reason=repr(exc), local_time=datetime.now().isoformat()))
        raise
    finally:
        for path, expected in identity.items():
            assert sweep.digest(Path(path)) == expected, path
