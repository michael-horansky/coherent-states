#!/bin/bash

# This script downloads the outputs from Aire to local (temp)
#   -only downloads outputs with base dist
#   -ignores molecule and self analysis
#   -recurses through all subdirectories
#   -does not overwrite files which haven't been updated
#   -does not delete any files
#   -shows progress for each file
rsync -avh \
    --exclude='/*11_dist=1.0/molecule/' \
    --exclude='/*11_dist=1.0/self_analysis/' \
    --include='/*11_dist=1.0/' \
    --exclude='/*/' \
    --progress \
    aire:/users/vzwt2244/coherent-states/mol_el_struct/outputs/ \
    /home/michal/Documents/APtemp/
