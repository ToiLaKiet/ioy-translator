#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd
fleurs_url="https://huggingface.co/datasets/google/fleurs/resolve/$revision/parquet-data"
flores_url=https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz

fetch() {
    local url=$1 destination=$2 expected_bytes=$3
    mkdir -p "$(dirname "$destination")"
    if [[ -f "$destination" && $(wc -c < "$destination") -eq $expected_bytes ]]; then
        return
    fi
    local partial="$destination.part"
    if [[ ! -f "$partial" || $(wc -c < "$partial") -ne $expected_bytes ]]; then
        curl --fail --silent --show-error --location --retry 3 --connect-timeout 20 \
            --continue-at - --output "$partial" "$url"
    fi
    if [[ $(wc -c < "$partial") -ne $expected_bytes ]]; then
        printf 'Unexpected file size for %s\n' "$destination" >&2
        return 1
    fi
    mv "$partial" "$destination"
}

while read -r subset split size; do
    fetch "$fleurs_url/$subset/$split-00000-of-00001.parquet" \
        "data/raw/fleurs/$subset/$split.parquet" "$size"
done <<'FILES'
ja_jp train 1686320112
ja_jp validation 215814170
ja_jp test 541651710
vi_vn train 2073226755
vi_vn validation 274630187
vi_vn test 691128728
FILES

flores_dir=data/raw/flores200
flores_archive="$flores_dir/flores200_dataset.tar.gz"
fetch "$flores_url" "$flores_archive" 25585843

if [[ ! -d "$flores_dir/flores200_dataset" ]]; then
    (
        staging=$(mktemp -d "$flores_dir/.extract.XXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        tar --extract --gzip --file "$flores_archive" --directory "$staging" \
            --no-same-owner --no-same-permissions
        mv -T -- "$staging/flores200_dataset" "$flores_dir/flores200_dataset"
    )
fi
