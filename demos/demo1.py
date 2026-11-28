"""NSFA on CSP demo 1: five overlapping sparse blocks, equal noise."""

import argparse

from demos.data import make_demo1
from demos.evaluate import add_common_arguments, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, default_max_factors=64)
    evaluate(make_demo1(), parser.parse_args())
