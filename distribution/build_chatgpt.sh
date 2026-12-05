#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
kit="$build/devkit"
git clone -q https://github.com/openai/sign-in-with-chatgpt-devkit "$kit"
git -C "$kit" checkout -q 0a36fefeb913055c8c7a1a29b63d82b96b2e841a
cd "$kit"
npm ci --ignore-scripts --no-audit --no-fund
npm run build -w @siwc/local
cp "$src/application_mac/natif/chatgpt-plan.mjs" ./bridge.mjs
./node_modules/.bin/esbuild bridge.mjs --bundle --platform=node --format=esm --banner:js='import {createRequire} from "node:module";const require=createRequire(import.meta.url);' --outfile="$src/plan-bundle.mjs"
xcrun swiftc -O "$src/application_mac/natif/PlanKey.swift" -o "$src/PlanKey"
node_bin=$(node -p 'process.execPath')
cp "$node_bin" "$src/plan-node"
mkdir -p "$src/plan-notices"
cp LICENSE THIRD_PARTY_NOTICES.md "$src/plan-notices/"
cp "$(dirname "$node_bin")/../LICENSE" "$src/plan-notices/Node-LICENSE"
