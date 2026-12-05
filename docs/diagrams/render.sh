#!/usr/bin/env bash
# Render the diagram sources to the WebP images the README shows (docs/images/).
#   docs/diagrams/render.sh                # every diagram
#   docs/diagrams/render.sh api_layers     # only these
# Needs Google Chrome (or set CHROME), ImageMagick (convert) and cwebp.
#
# Each diagram is plain HTML/CSS styled by base.css, in the station colors of the project's web
# app; open one in a browser to preview it. The style and agent_loop.html / rag_pipeline.html come
# from the project write-up's diagrams in the portfolio repo (design/diagrams/medical-rag-agent):
# keep the numbers in step with this README (76 pages, 565 passages, the -3.0 threshold, 16/16).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/../images"
CHROME=${CHROME:-google-chrome}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

names=("$@")
if [ ${#names[@]} -eq 0 ]; then
	for f in "$HERE"/*.html; do names+=("$(basename "$f" .html)"); done
fi

mkdir -p "$OUT"
for name in "${names[@]}"; do
	# 2x device scale for sharp text; render big, then trim to the content plus a margin.
	"$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
		--window-size=1800,1400 --screenshot="$TMP/$name.png" "file://$HERE/$name.html" 2>/dev/null
	convert "$TMP/$name.png" -fuzz 2% -trim +repage -bordercolor '#0d1117' -border 72 "$TMP/$name.png"
	cwebp -quiet -q 90 "$TMP/$name.png" -o "$OUT/$name.webp"
	echo "docs/images/$name.webp"
done
