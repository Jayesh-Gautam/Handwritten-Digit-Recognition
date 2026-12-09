"""Predict a digit from a JSON file containing one raw 8 x 8 matrix."""

import argparse
import json
import sys

from digits_model import DEFAULT_MODEL, load_model, predict_pixels, validate_pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON file containing an 8 x 8 pixel matrix")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Trusted joblib pipeline")
    args = parser.parse_args()
    try:
        with open(args.input, encoding="utf-8") as handle:
            pixels = json.load(handle)
        validate_pixels(pixels)
        result = predict_pixels(load_model(args.model), pixels)
    except (OSError, ValueError, TypeError, EOFError) as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
