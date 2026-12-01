#!/usr/bin/env bash
# Copyright 2026, Yutong Wan.
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail

readonly DEFAULT_BASE_URL="https://syncandshare.lrz.de/dl/fiDG43mJKsVSvcb7efxdEn"
readonly BASE_URL="${PHANESIM_HDRI_BASE_URL:-${DEFAULT_BASE_URL}}"

for command in wget sha256sum; do
    if ! command -v "${command}" >/dev/null 2>&1; then
        printf '%s is required to download the HDRIs.\n' "${command}" >&2
        exit 127
    fi
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_dir}/.." && pwd)"
metadata_file="${project_root}/data/hdri/metadata.csv"
output_dir="${PHANESIM_HDRI_DIR:-${project_root}/data/hdri}"

if [[ ! -r "${metadata_file}" ]]; then
    printf 'HDRI metadata not found: %s\n' "${metadata_file}" >&2
    exit 1
fi

all_files=()
declare -A checksums=()

{
    read -r header
    if [[ "${header}" != "filename,provider,author,source_url,license,sha256" ]]; then
        printf 'Unexpected HDRI metadata header: %s\n' "${header}" >&2
        exit 1
    fi

    while IFS=, read -r filename _provider _author _source_url _license checksum; do
        filename="${filename#\"}"
        filename="${filename%\"}"
        checksum="${checksum%$'\r'}"
        checksum="${checksum#\"}"
        checksum="${checksum%\"}"

        if [[ ! "${filename}" =~ ^[a-z0-9_]+_2k\.exr$ || ! "${checksum}" =~ ^[0-9a-f]{64}$ ]]; then
            printf 'Invalid HDRI metadata row for %s.\n' "${filename}" >&2
            exit 1
        fi

        all_files+=("${filename}")
        checksums["${filename}"]="${checksum}"
    done
} < "${metadata_file}"

if (( ${#all_files[@]} == 0 )); then
    printf 'No HDRIs listed in %s.\n' "${metadata_file}" >&2
    exit 1
fi

if (( $# > 0 )); then
    files=("$@")
else
    files=("${all_files[@]}")
fi

mkdir -p -- "${output_dir}"

for filename in "${files[@]}"; do
    if [[ -z "${checksums[${filename}]+known}" ]]; then
        printf 'Unknown HDRI: %s\n' "${filename}" >&2
        exit 2
    fi

    target="${output_dir}/${filename}"
    partial="${target}.part"
    expected="${checksums[${filename}]}"

    if [[ -s "${target}" ]]; then
        read -r actual _ < <(sha256sum -- "${target}")
        if [[ "${actual}" == "${expected}" ]]; then
            printf 'Already present: %s\n' "${filename}"
            continue
        fi
        printf 'Checksum mismatch for existing file: %s\n' "${target}" >&2
        printf 'Remove it and run this command again.\n' >&2
        exit 1
    fi

    printf 'Downloading: %s\n' "${filename}"
    wget --continue --output-document="${partial}" "${BASE_URL}/${filename}"

    read -r actual _ < <(sha256sum -- "${partial}")
    if [[ "${actual}" != "${expected}" ]]; then
        printf 'Checksum mismatch after downloading: %s\n' "${filename}" >&2
        rm -f -- "${partial}"
        exit 1
    fi

    mv -- "${partial}" "${target}"
done

printf 'HDRIs are ready in %s\n' "${output_dir}"
