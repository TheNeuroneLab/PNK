#!/bin/sh
# Same flags as for the stored results. Without -ffast-math the likelihoods agree to about 1e-10, and the optimiser can stop
# at a slightly different point where the likelihood is flat (see "Reproducibility" in the README).
# The Python loaders look for the .dylib names on every system, Linux included.
cd "$(dirname "$0")" && cc -O3 -ffast-math -shared -fPIC -o lik.dylib lik.c -lm && cc -O3 -ffast-math -shared -fPIC -o lik2.dylib lik2.c -lm && echo "compiled lik.dylib and lik2.dylib"
