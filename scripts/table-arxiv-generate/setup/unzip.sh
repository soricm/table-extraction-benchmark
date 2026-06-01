
#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: $0 <folder>"
    exit 1
fi

for gzfile in $1*.gz; do
    [ -e "$gzfile" ] || continue
    base="${gzfile%.gz}"
    mkdir -p "$base"
    if file "$gzfile" | grep -q 'compressed data'; then
        if tar -tzf "$gzfile" &> /dev/null; then
            tar -xzf "$gzfile" -C "$base"
        fi
    fi
done
