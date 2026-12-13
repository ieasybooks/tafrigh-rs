#!/bin/sh
if [ "$1" = "--flat-playlist" ]; then
  printf '%s\n' '{"entries":[{"id":"item1","title":"One","webpage_url":"https://example.com/item1"},{"id":"item2","title":"Two","webpage_url":"https://example.com/item2"}]}'
  exit 0
fi
template=
log=
previous=
for arg in "$@"; do
  case "$previous" in
    -o) template=$arg ;;
    --event-log) log=$arg ;;
  esac
  previous=$arg
done
case "$arg" in
  *item1*) id=item1 ;;
  *item2*) id=item2 ;;
  *) exit 1 ;;
esac
path=$(printf '%s' "$template" | sed 's/%(id)s/'"$id"'/g; s/%(ext)s/wav/g')
mkdir -p "$(dirname "$path")"
printf 'download start %s\n' "$id" >> "$log"
printf 'audio' > "$path"
printf '%s\n' "$path"
