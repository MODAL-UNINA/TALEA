#!/bin/bash
# Unpacks the archives of a data set: the downloaded ones into <folder>/extracted, the nested ones
# (one level) into a folder next to them with the same name without extension.
# Before extracting, it checks that no path is absolute or contains "..".
B=${ARCHIVES_BIN:-$(dirname "$(command -v bsdtar)")}   # bsdtar and 7z (conda environment "archives")
list_paths() { case "$1" in *.7z) $B/7z l -slt "$1" | sed -n 's/^Path = //p' | tail -n +2;; *) $B/bsdtar -tf "$1";; esac; }
extract() { mkdir -p "$2"; case "$1" in *.7z) $B/7z x -y -bd -o"$2" "$1" >/dev/null;; *) $B/bsdtar -xf "$1" -C "$2";; esac; }
one() {
  if list_paths "$1" | grep -q -E '(^/|(^|/)\.\.(/|$))'; then echo "REFUSED (unsafe paths): $1"; return; fi
  extract "$1" "$2" && echo "ok $1" || echo "ERROR $1"
}
d="$1"
find "$d" -maxdepth 1 -type f \( -name '*.zip' -o -name '*.rar' -o -name '*.7z' \) -print0 |
  while IFS= read -r -d '' a; do one "$a" "$d/extracted"; done
find "$d/extracted" -type f \( -iname '*.zip' -o -iname '*.rar' -o -iname '*.7z' \) -print0 |
  while IFS= read -r -d '' a; do one "$a" "${a%.*}"; done
echo "images: $(find "$d/extracted" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.tif*' \) | wc -l)"
