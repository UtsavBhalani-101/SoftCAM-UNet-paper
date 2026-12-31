"""Export the four signed Chen decoder scale contributions."""
import argparse
from pathlib import Path
from explain_bagnet_softcam_global_context import explain

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","image","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    explain(args.checkpoint,args.image,args.output)
