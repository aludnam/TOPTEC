#!/bin/bash

SCRIPT="psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo_spatial_weights.py"

for i in {1..20}; do
    echo ""
    echo "=================================="
    echo "Starting run $i of 10"
    echo "=================================="

    python3 -u "$SCRIPT"

    if [ $? -ne 0 ]; then
        echo "Run $i failed. Stopping."
        exit 1
    fi
done

echo ""
echo "All 10 runs completed successfully."