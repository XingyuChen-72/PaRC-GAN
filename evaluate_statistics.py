"""Evaluate supplied paired predictions; reads no images and trains no model."""
import argparse
import json
from pathlib import Path
import numpy as np
from parcgan.statistics import crossed_paired_bootstrap, holm_adjust


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="NPZ containing labels, test_groups, predictions_a, predictions_b")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--family-pvalues", type=float, nargs="+", help="Complete declared comparison family for Holm correction")
    args = parser.parse_args()
    with np.load(args.predictions, allow_pickle=False) as data:
        result = crossed_paired_bootstrap(data["labels"], data["predictions_a"], data["predictions_b"],
                                         data["test_groups"], args.replicates, args.seed, args.num_classes)
    output = {"ci95": result["ci95"], "bootstrap_two_sided_tail_p": result["p_two_sided"],
              "replicates": args.replicates, "seed": args.seed}
    if args.family_pvalues is not None:
        output["holm_adjusted_family_p"] = holm_adjust(args.family_pvalues).tolist()
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
