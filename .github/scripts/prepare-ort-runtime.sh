#!/usr/bin/env bash

set -euo pipefail

mkdir -p "${ORT_ROOT}"

archive_path="${ORT_ROOT}/${ORT_ARCHIVE}"
library_path="${ORT_DIR}/lib/libonnxruntime.so"

if [ ! -f "${archive_path}" ]; then
	curl -L --fail --retry 3 -o "${archive_path}" "${ORT_URL}"
fi

echo "${ORT_SHA256}  ${archive_path}" | sha256sum -c -

if [ ! -e "${library_path}" ]; then
	rm -rf "${ORT_DIR}"
	mkdir -p "${ORT_DIR}/include" "${ORT_DIR}/lib"
	unzip -qj "${archive_path}" 'build/native/include/*' -d "${ORT_DIR}/include"
	unzip -qj "${archive_path}" 'runtimes/linux-x64/native/*' -d "${ORT_DIR}/lib"
	ln -s libonnxruntime.so "${ORT_DIR}/lib/libonnxruntime.so.1"
fi

tar -czf "${ORT_ASSET_ARCHIVE}" -C "${ORT_ROOT}" onnxruntime
