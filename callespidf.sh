#!/bin/bash

TMPDIR="/mnt/dss_lsc_europe/NinaExperiments/MemoryGenerator/tmp"
EXAMPLE="espressif/esp-dl=3.3.14:how_to_run_model"
echo "Arg1: $1"
echo "Arg2: $2"
PROJECT_DIR="$TMPDIR/how_to_run_model${1}"
mkdir -p ${PROJECT_DIR}
PROGRAM_PATH="$TMPDIR/how_to_run_model${1}/main/models/s3"

cp -r /home/go43gey/tmp/how_to_run_model/* ${PROJECT_DIR}

for variant in mixed int8; do
    echo "Forloop"
    for f in ${2}/espdl/model${1}_*_${variant}.espdl; do
        echo "${f} :Inside loop ${2}/espdl/model${1}_*_${variant}.espdl"

        [ -e "$f" ] || continue
        re="model([0-9]+)_([0-9]+)_${variant}\.espdl$"
        if [[ $f =~ $re ]]; then
            idx="${BASH_REMATCH[1]}"
            seed="${BASH_REMATCH[2]}"
        else
            echo "No numeric suffix found in $f"
            continue   # otherwise idx/seed keep the values from the previous file
        fi
        espmodelpath="$f"
        echo "Processing: ${espmodelpath}"
        echo "espdl model path ${espmodelpath}"
	
	dest="${PROGRAM_PATH}/model.espdl"
        echo "dest: ${dest}"
	cp -f "$espmodelpath" "$dest" || { echo "$idx $seed $variant" >> failed.txt; exit 1; }

        cd "$PROJECT_DIR"
        idf.py clean
        idf.py set-target esp32s3
        idf.py build || { echo "$idx $seed $variant" >> failed.txt; exit 1; }
        /home/go43gey/.espressif/tools/python/v6.1/venv/bin/python "/home/go43gey/.espressif/v6.1/esp-idf/tools/idf_size.py" "./build/model_in_flash_rodata.map" --format "csv" > output.csv
        cd ~/MemoryGenerator
        python3 convert_to_csv.py "${PROJECT_DIR}/output.csv" --output "/home/go43gey/memorygenerator/results/memory_results.csv" --idx "${idx}" --seed "${seed}" --dataset "imagenet" --variant "${variant}"
    done
done

rm -rf "$TMPDIR/how_to_run_model${1}"
