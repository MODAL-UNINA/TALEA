#!/bin/bash
# Downloads the Mendeley data sets used by AGRIFOLD (full zip per data set), each into its own folder.
BASE=${AGRIFOLD_DATA:-agrifold_data}
mkdir -p "$BASE"
LOG="$BASE/download.log"
while read name id ver; do
  d="$BASE/$name"; mkdir -p "$d"
  echo "$(date '+%F %T') start $name ($id v$ver)" >> "$LOG"
  curl -s -L --retry 5 --retry-delay 10 -o "$d/$id-$ver.zip" "https://data.mendeley.com/public-api/zip/$id/download/$ver"
  echo "$(date '+%F %T') end $name exit $? $(du -h "$d/$id-$ver.zip" | cut -f1)" >> "$LOG"
done <<LIST
sugarcane_leaf_disease 9424skmnrk 1
rice_leaf_disease fwcj7stb8r 2
indigenous_apple 9m2dcb5mmr 3
sugarcane_leaf_image 9twjtv92vk 1
tomato_leaves ngdgg79rzb 1
plantvillage tywbtsjrjv 1
jmuben3 jjn4ht687d 4
LIST
echo "$(date '+%F %T') ALL DONE" >> "$LOG"
