"""NSFA on CSP demo 2: sparse random loadings, heterogeneous noise."""

import argparse

from demos.data import make_demo2
from demos.evaluate import add_common_arguments, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    evaluate(make_demo2(), parser.parse_args())
