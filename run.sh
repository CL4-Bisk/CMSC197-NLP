#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s <file-or-folder>\n' "$0" >&2
    exit 2
fi

input_path=$1
if [[ ! -e "$input_path" ]]; then
    printf 'Input path not found: %s\n' "$input_path" >&2
    exit 2
fi

if [[ -d "$input_path" ]]; then
    source_path=$(cd -- "$input_path" && pwd -P)
    is_directory=true
else
    source_dir=$(cd -- "$(dirname -- "$input_path")" && pwd -P)
    source_path="$source_dir/$(basename -- "$input_path")"
    is_directory=false
fi

novel_extensions=(txt md html htm xhtml epub)
pipeline=

if [[ "$is_directory" == true ]]; then
    has_rpy=false
    has_novel=false

    if find "$source_path" -type f -iname '*.rpy' -print -quit | grep -q .; then
        has_rpy=true
    fi
    if find "$source_path" -maxdepth 1 -type f \
        \( -iname '*.txt' -o -iname '*.md' -o -iname '*.html' \
        -o -iname '*.htm' -o -iname '*.xhtml' -o -iname '*.epub' \) \
        -print -quit | grep -q .; then
        has_novel=true
    fi

    if [[ "$has_rpy" == true && "$has_novel" == true ]]; then
        printf 'Folder contains both .rpy and novel files; pass a folder with only one input type.\n' >&2
        exit 2
    elif [[ "$has_rpy" == true ]]; then
        pipeline=2
    elif [[ "$has_novel" == true ]]; then
        pipeline=1
    else
        printf 'No supported files found. Pipeline 1 accepts .txt, .md, .html, .htm, .xhtml, or .epub; Pipeline 2 accepts .rpy.\n' >&2
        exit 2
    fi

    story_name=${source_path##*/}
    output_name="$story_name.json"
else
    filename=${source_path##*/}
    extension=${filename##*.}
    extension=${extension,,}

    if [[ "$extension" == rpy ]]; then
        pipeline=2
    else
        supported_novel=false
        for novel_extension in "${novel_extensions[@]}"; do
            if [[ "$extension" == "$novel_extension" ]]; then
                supported_novel=true
                break
            fi
        done

        if [[ "$supported_novel" != true ]]; then
            printf "Unsupported input extension '.%s'. Use .rpy, .txt, .md, .html, .htm, .xhtml, or .epub.\n" "$extension" >&2
            exit 2
        fi
        pipeline=1
    fi

    story_name=$(basename -- "$(dirname -- "$source_path")")
    output_name="${filename%.*}.json"
fi

if [[ "$pipeline" == 2 ]]; then
    pipeline_folder=pipeline2_vn
else
    pipeline_folder=pipeline1_wn
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
output_path="$script_dir/data/output/$pipeline_folder/$story_name/$output_name"
main_path="$script_dir/main.py"

if [[ -x "$script_dir/.venv/bin/python" ]]; then
    python_bin="$script_dir/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    python_bin=$(command -v python3)
elif command -v python >/dev/null 2>&1; then
    python_bin=$(command -v python)
else
    printf 'Python was not found. Create the project .venv or add Python to PATH.\n' >&2
    exit 1
fi

printf 'Detected Pipeline %s.\nOutput: %s\n' "$pipeline" "$output_path"
if [[ "$is_directory" == true && "$pipeline" == 2 ]]; then
    source_prefix=${source_path%/}
    while IFS= read -r -d '' rpy_file; do
        relative_source_path=${rpy_file#"$source_prefix"/}
        relative_output_path=${relative_source_path%.*}.json
        output_path="$script_dir/data/output/pipeline2_vn/$story_name/$relative_output_path"
        printf 'Extracting: %s\nOutput: %s\n' "$relative_source_path" "$output_path"
        "$python_bin" "$main_path" --pipeline 2 "$rpy_file" -o "$output_path"
    done < <(find "$source_path" -type f -iname '*.rpy' -print0)
else
    "$python_bin" "$main_path" --pipeline "$pipeline" "$source_path" -o "$output_path"
fi
