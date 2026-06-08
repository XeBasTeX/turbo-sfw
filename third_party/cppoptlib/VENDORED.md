# Vendored copy of cppoptlib (CppNumericalSolvers)

- **Upstream:** https://github.com/PatWie/CppNumericalSolvers
- **Pinned commit:** `b69f4b3ea3bc5c5da3505f32b40711ddcd2dd15e`
- **License:** MIT (see `LICENSE`)

Only `include/`, `LICENSE`, `README.md`, and `CITATION.cff` are vendored;
the upstream's bazel/CMake scaffolding, examples, and tests are not needed
by this project (we link the headers directly from our own `CMakeLists.txt`).

## Re-syncing

```bash
TMP=$(mktemp -d)
git clone --depth 1 https://github.com/PatWie/CppNumericalSolvers "$TMP"
# Optional: check out a different pinned commit before copying.
rm -rf third_party/cppoptlib/include
cp -R "$TMP/include" third_party/cppoptlib/include
cp "$TMP/LICENSE" "$TMP/README.md" "$TMP/CITATION.cff" third_party/cppoptlib/
# Update the pinned commit above.
```
