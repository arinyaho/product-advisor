#!/usr/bin/env bash
set -euo pipefail

sql() { psql -X -U postgres -v ON_ERROR_STOP=1 -qAt "$@"; }
admin() { sql -d postgres "$@"; }

run=$(od -An -N12 -tx1 /dev/urandom | tr -d '[:space:]')
[[ $run =~ ^[0-9a-f]{24}$ ]] || exit 1
source_db=bench_${run}_src
owned_source=
owned_copy=

cleanup() {
  local status=$?
  if [[ -n $owned_copy ]]; then
    admin -c "DROP DATABASE $owned_copy" || status=1
  fi
  if [[ -n $owned_source ]]; then
    admin -c "DROP DATABASE $owned_source" || status=1
  fi
  exit "$status"
}
trap cleanup EXIT

measure() {
  local label=$1 size method i target start end elapsed
  size=$(admin -c "SELECT pg_size_pretty(pg_database_size('$source_db'))")
  [[ -n $size ]] || exit 1
  echo "$label size $size"
  for method in clone copy; do
    for i in 1 2; do
      target=bench_${run}_${label}_${method}_$i
      start=$(date +%s.%N)
      admin -c "SET file_copy_method = $method" -c "CREATE DATABASE $target TEMPLATE $source_db STRATEGY FILE_COPY"
      owned_copy=$target
      end=$(date +%s.%N)
      elapsed=$(awk -v start="$start" -v end="$end" 'BEGIN {
        if (start !~ /^[0-9]+[.][0-9]+$/ || end !~ /^[0-9]+[.][0-9]+$/ || end + 0 <= start + 0) exit 1
        print end - start
      }')
      admin -c "DROP DATABASE $target"
      owned_copy=
      echo "$label $method run$i $elapsed s"
    done
  done
}

admin -c "CREATE DATABASE $source_db"
owned_source=$source_db
sql -d "$source_db" -c "CREATE TABLE t AS SELECT g, repeat(md5(g::text), 30) AS body FROM generate_series(1, 5000000) g"
admin -c CHECKPOINT
measure 5M
sql -d "$source_db" -c "INSERT INTO t SELECT g, repeat(md5(g::text), 30) FROM generate_series(5000001, 20000000) g"
admin -c CHECKPOINT
measure 20M
admin -c "DROP DATABASE $source_db"
owned_source=
echo finished
