# Dev-ergonomics aliases. The C++ build is driven by CMakeLists.txt via
# scikit-build-core; `make build` performs an editable install that compiles
# both extensions in place. Run `make help` to list targets.

CLANG_TIDY ?= $(shell if command -v clang-tidy >/dev/null 2>&1; then command -v clang-tidy; elif command -v brew >/dev/null 2>&1 && test -x "$$(brew --prefix llvm)/bin/clang-tidy"; then echo "$$(brew --prefix llvm)/bin/clang-tidy"; else echo clang-tidy; fi)
# Pinned via uv rather than resolved from PATH/brew: distro clang-format
# packages float (e.g. Ubuntu's apt build is a pre-18.1.0 snapshot) and can
# disagree with the stable release on Unicode column-width handling, flagging
# already-correctly-formatted lines as violations. Pinning one exact release
# keeps `make format`/`make format-cpp-check` identical on every machine and CI.
CLANG_FORMAT_VERSION := 18.1.8
CLANG_FORMAT ?= uv run --no-project --with clang-format==$(CLANG_FORMAT_VERSION) clang-format
CLANG_TIDY_EXTRA_ARGS ?= $(shell if test "$$(uname -s)" = Darwin && command -v xcrun >/dev/null 2>&1; then printf '%s %s' --extra-arg=-isysroot "--extra-arg=$$(xcrun --show-sdk-path)"; fi)
CMAKE ?= cmake
CLANG_TOOLS_BUILD_DIR ?= build/clang-tools
UV_CACHE_DIR ?= .uv-cache
XDG_CACHE_HOME ?= $(CURDIR)/.cache
# Keep tool caches inside the checkout. This also gives napari a writable cache
# when tests run with a read-only home directory.
export UV_CACHE_DIR
export XDG_CACHE_HOME
# clang-tidy needs pybind11's CMake package.  Add only that direct tooling
# dependency so `make tidy` works after a plain checkout without pulling the
# entire (Napari-heavy) dev extra into the project environment.
SFW_PYTHON ?= $(shell UV_CACHE_DIR=$(UV_CACHE_DIR) uv run python -c 'import sys; print(sys.executable)')
PYBIND11_CMAKE_DIR ?= $(shell UV_CACHE_DIR=$(UV_CACHE_DIR) uv run --with pybind11 python -m pybind11 --cmakedir)

CPP_DIR       := src/sfw/_cpp
CPP_NON_CERES := $(CPP_DIR)/cpp_sfw.cpp
CPP_CERES     := $(CPP_DIR)/cpp_sfw_ceres.cpp
# wildcard: experiments/ is left out of the public repo, whose CI runs this too.
CPP_FORMAT_SOURCES := $(CPP_NON_CERES) $(CPP_CERES) $(wildcard $(CPP_DIR)/*.hpp) \
                      $(wildcard experiments/benchmark/bench_fft_vs_eigen.cpp)

.PHONY: help format format-cpp format-cpp-check lint tidy tidy-ceres tidy-all \
        tidy-fix tidy-fix-ceres tidy-fix-all clang-tools-configure test test-all \
        napari build clean copy copy-dry-run

help:
	@echo "Targets:"
	@echo "  format    — format Python and project-owned C++ sources"
	@echo "  format-cpp — apply clang-format to project-owned C++ sources"
	@echo "  format-cpp-check — verify C++ formatting without editing"
	@echo "  lint      — ruff check + ty check (no edits)"
	@echo "  tidy      — clang-tidy on the core cppoptlib backend (report only)"
	@echo "  tidy-ceres — clang-tidy on the optional Ceres backend"
	@echo "  tidy-all  — clang-tidy on both C++ backends"
	@echo "  tidy-fix  — apply clang-tidy fixes to the core backend (CAREFUL)"
	@echo "  tidy-fix-all — apply clang-tidy fixes to both backends (CAREFUL)"
	@echo "  test      — fast pytest suite (excludes GUI and slow integration tests)"
	@echo "  test-all  — complete pytest suite, including GUI and slow integration tests"
	@echo "  napari    — open the EPFL stack and SFW Reconstruction widget"
	@echo "  build     — rebuild both C++ extensions (editable install)"
	@echo "  clean     — remove built .so files and CMake build dir"
	@echo "  copy-dry-run — preview the public repo sync, including deletions"
	@echo "  copy      — sync source tree to the public og-smlm repo"
	@echo "              (override PUBLIC_DIR= / PUBLIC_REPO=)"

napari:
	uv run --extra napari python examples/napari_real_data.py

format:
	uv run --with ruff ruff format .
	uv run --with ruff ruff check . --fix
	$(MAKE) format-cpp

format-cpp:
	$(CLANG_FORMAT) -i $(CPP_FORMAT_SOURCES)

format-cpp-check:
	$(CLANG_FORMAT) --dry-run --Werror $(CPP_FORMAT_SOURCES)

lint:
	uv run --with ruff ruff check .
	uv run --extra dev --extra astro ty check

clang-tools-configure:
	$(CMAKE) -S . -B $(CLANG_TOOLS_BUILD_DIR) -DCMAKE_BUILD_TYPE=Debug \
		-DPython_EXECUTABLE="$(SFW_PYTHON)" \
		-Dpybind11_DIR="$(PYBIND11_CMAKE_DIR)"

tidy: clang-tools-configure
	$(CLANG_TIDY) --quiet $(CLANG_TIDY_EXTRA_ARGS) -p $(CLANG_TOOLS_BUILD_DIR) $(CPP_NON_CERES)

tidy-ceres: clang-tools-configure
	@if rg -Fq 'cpp_sfw_ceres.cpp' $(CLANG_TOOLS_BUILD_DIR)/compile_commands.json; then \
		$(CLANG_TIDY) --quiet $(CLANG_TIDY_EXTRA_ARGS) -p $(CLANG_TOOLS_BUILD_DIR) $(CPP_CERES); \
	else \
		echo "Ceres backend is not configured; skipping $(CPP_CERES)"; \
	fi

tidy-all: tidy tidy-ceres

tidy-fix: clang-tools-configure
	$(CLANG_TIDY) --fix --quiet $(CLANG_TIDY_EXTRA_ARGS) -p $(CLANG_TOOLS_BUILD_DIR) $(CPP_NON_CERES)

tidy-fix-ceres: clang-tools-configure
	@if rg -Fq 'cpp_sfw_ceres.cpp' $(CLANG_TOOLS_BUILD_DIR)/compile_commands.json; then \
		$(CLANG_TIDY) --fix --quiet $(CLANG_TIDY_EXTRA_ARGS) -p $(CLANG_TOOLS_BUILD_DIR) $(CPP_CERES); \
	else \
		echo "Ceres backend is not configured; skipping $(CPP_CERES)"; \
	fi

tidy-fix-all: tidy-fix tidy-fix-ceres

test:
	KMP_DUPLICATE_LIB_OK=TRUE uv run --with pytest --with matplotlib --with astropy --with pydantic pytest tests/ -q -p no:napari -m "not gui and not slow"

test-all:
	KMP_DUPLICATE_LIB_OK=TRUE uv run --extra dev --extra astro pytest tests/ -q

build:
	uv sync --extra all --extra dev --reinstall-package og-smlm

clean:
	rm -f src/sfw/_cpp_sfw*.so
	rm -rf build/

# ---------------------------------------------------------------------------
# Public release sync.
#
# The private working tree (this repo) is the dev source of truth — full git
# history, experimental commits, large datasets. The public `og-smlm` repo
# only sees the cleaned tree plus one tagged commit per version, and is what
# PyPI + napari hub build from.
#
# `make copy-dry-run` previews the rsync delta, including deletions.
# `make copy` syncs the tree into PUBLIC_DIR and rewrites the GitHub URLs in
# pyproject.toml from the private slug to the public one. Commit + tag are
# left manual so you can inspect the delta before pushing:
#
#     make copy-dry-run
#     make copy
#     cd ../og-smlm
#     git add .
#     git commit -m "Release v0.2.0"
#     git tag v0.2.0
#     git push origin main --tags        # triggers wheels.yml → PyPI publish
#
# Setuptools-scm reads the tag in the public repo to derive the version, so
# tag BEFORE pushing (otherwise the build falls back to fallback_version).
#
# Override paths via:
#     make copy PUBLIC_DIR=../somewhere PUBLIC_REPO=org/turbo-sfw
# ---------------------------------------------------------------------------

PUBLIC_DIR   ?= ../og-smlm
PUBLIC_REPO  ?= XeBasTeX/turbo-sfw
PRIVATE_REPO := XeBasTeX/og-smlm-private
COPY_EXCLUDES := \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='.uv-cache/' \
  --exclude='.cache/' \
  --exclude='.codegraph/' \
  --exclude='build/' \
  --exclude='dist/' \
  --exclude='wheelhouse/' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --exclude='.ruff_cache/' \
  --exclude='.coverage' \
  --exclude='.DS_Store' \
  --exclude='.vscode/' \
  --exclude='.claude/' \
  --exclude='CLAUDE.md' \
  --exclude='datasets/' \
  --exclude='data_smlm/' \
  --exclude='experiments/' \
  --exclude='reconstructions/' \
  --exclude='checkpoints/' \
  --exclude='*.so'

copy-dry-run:
	@test -d "$(PUBLIC_DIR)" || { echo "Destination does not exist: $(PUBLIC_DIR)"; exit 1; }
	rsync -ani --delete $(COPY_EXCLUDES) ./ "$(PUBLIC_DIR)/"

copy:
	@test -d "$(PUBLIC_DIR)" || mkdir -p "$(PUBLIC_DIR)"
	rsync -a --delete $(COPY_EXCLUDES) ./ "$(PUBLIC_DIR)/"
	@# Rewrite project URLs so PyPI metadata + napari hub link to the public
	@# repo instead of the private one. -i.bak + rm for BSD/GNU sed portability.
	sed -i.bak 's|github.com/$(PRIVATE_REPO)|github.com/$(PUBLIC_REPO)|g' \
	  "$(PUBLIC_DIR)/pyproject.toml"
	@rm "$(PUBLIC_DIR)/pyproject.toml.bak"
	@# Lint the mirror exactly as its CI does (locked ruff), so a red public
	@# repo is caught here rather than after the push.
	cd "$(PUBLIC_DIR)" && uv sync --frozen --extra dev --no-install-project \
	  && uv run --frozen ruff format --check . && uv run --frozen ruff check .
	@echo
	@echo "Synced to $(PUBLIC_DIR)."
	@echo "URLs rewritten: $(PRIVATE_REPO) → $(PUBLIC_REPO)"
	@echo
	@echo "Next:"
	@echo "  cd $(PUBLIC_DIR) && git init                    # first time only"
	@echo "  cd $(PUBLIC_DIR) && git add . && git commit -m 'Release v0.X.Y'"
	@echo "  cd $(PUBLIC_DIR) && git tag v0.X.Y && git push --tags"
