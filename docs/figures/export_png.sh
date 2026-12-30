#!/bin/sh
# SVG -> PNG with rsvg-convert (exact aspect ratio). Output: docs/figures/png/
cd "$(dirname "$0")" && mkdir -p png
for f in c1_architecture c3_scene c4_children c5_spawn_calls c6_credential; do
  [ -f "$f.svg" ] && rsvg-convert -w 1800 "$f.svg" -o "png/$f.png"
done
ls png | wc -l
