# Dev-ergonomics aliases. The C++ build is driven by CMakeLists.txt via
# scikit-build-core; `make build` performs an editable install that compiles
# both extensions in place. Run `make help` to list targets.

CLANG_TIDY ?= /opt/homebrew/opt/llvm/bin/clang-tidy

# Mirror the include paths from CMakeLists.txt / .clangd so clang-tidy
# parses the sources the same way the compiler does. `:=` evaluates once.
PYTHON_INC := $(shell uv run python -c "import sysconfig; print(sysconfig.get_path('include'))")
PB11_INC   := $(shell uv run python -c "import pybind11; print(pybind11.get_include())")
EIGEN_INC  := $(shell brew --prefix eigen 2>/dev/null || echo /usr/local)/include/eigen3
CERES_INC  := $(shell brew --prefix ceres-solver 2>/dev/null || echo /usr/local)/include
GLOG_INC   := $(shell brew --prefix glog 2>/dev/null || echo /usr/local)/include
FFTW_INC   := $(shell brew --prefix fftw 2>/dev/null || echo /usr/local)/include

CPPOPTLIB_INC := third_party/cppoptlib/include
CPP_DIR       := src/sfw/_cpp

TIDY_FLAGS := -std=c++20 \
              -I$(PYTHON_INC) -I$(PB11_INC) -I$(EIGEN_INC) \
              -I$(FFTW_INC) -I$(CPPOPTLIB_INC) -DSFW_HAVE_FFTW3 \
              -Wno-overloaded-virtual -Wno-unused-parameter

TIDY_FLAGS_CERES := $(TIDY_FLAGS) -I$(CERES_INC) -I$(GLOG_INC) -DGLOG_USE_GLOG_EXPORT -I$(CPP_DIR)

CPP_NON_CERES := $(CPP_DIR)/cpp_sfw.cpp
CPP_CERES     := $(CPP_DIR)/cpp_sfw_ceres.cpp

.PHONY: help format lint tidy tidy-fix test build clean copy

help:
	@echo "Targets:"
	@echo "  format    — ruff format + ruff check --fix"
	@echo "  lint      — ruff check + ty check (no edits)"
	@echo "  tidy      — clang-tidy on C++ sources (report only)"
	@echo "  tidy-fix  — clang-tidy --fix (CAREFUL: rewrites files)"
	@echo "  test      — pytest"
	@echo "  build     — rebuild both C++ extensions (editable install)"
	@echo "  clean     — remove built .so files and CMake build dir"
	@echo "  copy      — sync source tree to the public og-smlm repo"
	@echo "              (override PUBLIC_DIR= / PUBLIC_REPO=)"

format:
	uv run ruff format .
	uv run ruff check . --fix

lint:
	uv run ruff check .
	uv run ty check

tidy:
	$(CLANG_TIDY) $(CPP_NON_CERES) -- $(TIDY_FLAGS) -I$(CPP_DIR)
	$(CLANG_TIDY) $(CPP_CERES) -- $(TIDY_FLAGS_CERES)

tidy-fix:
	$(CLANG_TIDY) --fix $(CPP_NON_CERES) -- $(TIDY_FLAGS) -I$(CPP_DIR)
	$(CLANG_TIDY) --fix $(CPP_CERES) -- $(TIDY_FLAGS_CERES)

test:
	KMP_DUPLICATE_LIB_OK=TRUE uv run pytest tests/ -q

build:
	uv pip install --reinstall -e .

clean:
	rm -f src/sfw/_cpp_sfw*.so
	rm -rf build/

# ---------------------------------------------------------------------------
# Public release sync.
#
# The private working tree (this repo) is the dev source of truth — full git
# history, experimental commits, Claude co-authorship, large datasets. The
# public `og-smlm` repo only sees the cleaned tree plus one tagged commit per
# version, and is what PyPI + napari hub build from.
#
# `make copy` rsyncs the tree into PUBLIC_DIR and rewrites the GitHub URLs in
# pyproject.toml from the private slug to the public one. Commit + tag are
# left manual so you can inspect the delta before pushing:
#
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

copy:
	@test -d "$(PUBLIC_DIR)" || mkdir -p "$(PUBLIC_DIR)"
	rsync -a --delete \
	  --exclude='.git/' \
	  --exclude='.venv/' \
	  --exclude='build/' \
	  --exclude='dist/' \
	  --exclude='wheelhouse/' \
	  --exclude='__pycache__' \
	  --exclude='*.pyc' \
	  --exclude='.pytest_cache/' \
	  --exclude='.ruff_cache/' \
	  --exclude='.DS_Store' \
	  --exclude='.vscode/' \
	  --exclude='.claude/' \
	  --exclude='CLAUDE.md' \
	  --exclude='datasets/' \
	  --exclude='data_smlm/' \
	  --exclude='fig/' \
	  --exclude='experiments/' \
	  --exclude='reconstructions/' \
	  --exclude='checkpoints/' \
	  --exclude='*.so' \
	  ./ "$(PUBLIC_DIR)/"
	@# Rewrite project URLs so PyPI metadata + napari hub link to the public
	@# repo instead of the private one. -i.bak + rm for BSD/GNU sed portability.
	sed -i.bak 's|github.com/$(PRIVATE_REPO)|github.com/$(PUBLIC_REPO)|g' \
	  "$(PUBLIC_DIR)/pyproject.toml"
	@rm "$(PUBLIC_DIR)/pyproject.toml.bak"
	@echo
	@echo "Synced to $(PUBLIC_DIR)."
	@echo "URLs rewritten: $(PRIVATE_REPO) → $(PUBLIC_REPO)"
	@echo
	@echo "Next:"
	@echo "  cd $(PUBLIC_DIR) && git init                    # first time only"
	@echo "  cd $(PUBLIC_DIR) && git add . && git commit -m 'Release v0.X.Y'"
	@echo "  cd $(PUBLIC_DIR) && git tag v0.X.Y && git push --tags"
