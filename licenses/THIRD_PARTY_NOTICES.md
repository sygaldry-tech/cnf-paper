# Third-Party Notices

This software depends on the packages listed below. The license of each
is reproduced in full in this directory, verbatim and unmodified. Nothing
here is a link standing in for a license text.

This repository is MIT; see [`../LICENSE`](../LICENSE). It contains no
third-party source code and redistributes no third-party binaries; these
are the terms of the dependencies it installs from PyPI.

## GPU path: NVIDIA CUDA

A local install (`uv sync`) is CPU-only and pulls no NVIDIA package. The
Modal images under `modal/` additionally install the Linux GPU build of
JAX (`jax[cuda12]`), which resolves `jax-cuda12-plugin` and
`jax-cuda12-pjrt` (Apache-2.0) and 13 `nvidia-*` packages under the
NVIDIA CUDA Toolkit EULA and related NVIDIA license agreements
(<https://docs.nvidia.com/cuda/eula/>). Those are proprietary terms
between the user and NVIDIA. This repository neither redistributes those
packages nor grants any license to them, and no notice here covers them.

## Copyleft components

`scipy` ships these shared libraries inside its wheel, used by dynamic
linking and unmodified:

| Library | License |
|---|---|
| `libgfortran` | GPL-3.0-or-later WITH GCC-exception-3.1 |
| `libgcc_s` | GPL-3.0-or-later WITH GCC-exception-3.1 |
| `libquadmath` | LGPL-2.1-or-later |

The GCC Runtime Library Exception permits linking into non-GPL software,
so the GPL components impose no copyleft obligation on this code.
libquadmath is LGPL-2.1-or-later, used by dynamic linking against an
unmodified library. The GPLv3 and the GCC Runtime Library Exception are
inside [`scipy-LICENSE.txt`](scipy-LICENSE.txt); the LGPL-2.1 body is in
[`LGPL-2.1.txt`](LGPL-2.1.txt).

MPL-2.0 applies to `certifi`, to `tqdm` (MPL-2.0 AND MIT), to libxc
and XCFun, which `pyscf` bundles as shared libraries, and to Eigen, which
is compiled into `jaxlib` and `ml-dtypes`. MPL-2.0 is file-level: it
covers those files only, which this repository neither modifies nor
redistributes. The license body is in [`MPL-2.0.txt`](MPL-2.0.txt), and
also in [`jaxlib-LICENSE.txt`](jaxlib-LICENSE.txt) and
[`ml-dtypes-LICENSE.eigen`](ml-dtypes-LICENSE.eigen).

## Scope and platform

License texts can only be read from installed wheels, so these notices
describe the platform they were generated on (macOS, arm64).
A Linux install resolves different wheels and may bundle different
components. numpy's license file lists OpenBLAS, LAPACK and the GCC
runtime libraries, which its Linux wheels bundle; the macOS wheel
bundles no shared libraries and links Apple Accelerate.

Each package's own license is reproduced, with its NOTICE file where it
ships one. Licenses for components bundled inside a dependency are
reproduced only where the dependency's own files do not already carry
them (LGPL-2.1 and MPL-2.0 above).

## Packages

Copyright notices are in each package's license and NOTICE files.

| Package | Version | License | Text |
|---|---|---|---|
| absl-py | 2.4.0 | Apache-2.0 | [`absl-py-LICENSE`](absl-py-LICENSE) |
| aiohappyeyeballs | 2.6.1 | PSF-2.0 | [`aiohappyeyeballs-LICENSE`](aiohappyeyeballs-LICENSE) |
| aiohttp | 3.13.5 | Apache-2.0 AND MIT | [`aiohttp-LICENSE.txt`](aiohttp-LICENSE.txt) |
| aiosignal | 1.4.0 | Apache-2.0 | [`aiosignal-LICENSE`](aiosignal-LICENSE) |
| annotated-doc | 0.0.4 | MIT | [`annotated-doc-LICENSE`](annotated-doc-LICENSE) |
| anyio | 4.12.1 | MIT | [`anyio-LICENSE`](anyio-LICENSE) |
| apsw | 3.51.3.0 | Zlib-style OR any OSI license | [`apsw-LICENSE`](apsw-LICENSE) |
| apswutils | 0.1.2 | Apache-2.0 | [`apswutils-LICENSE`](apswutils-LICENSE) |
| asttokens | 3.0.2 | Apache-2.0 | [`asttokens-LICENSE`](asttokens-LICENSE) |
| attrs | 26.1.0 | MIT | [`attrs-LICENSE`](attrs-LICENSE) |
| beautifulsoup4 | 4.14.3 | MIT | [`beautifulsoup4-LICENSE`](beautifulsoup4-LICENSE) |
| blackjax | 1.3 | Apache-2.0 | [`blackjax-LICENSE`](blackjax-LICENSE) |
| cbor2 | 5.9.0 | MIT | [`cbor2-LICENSE.txt`](cbor2-LICENSE.txt) |
| certifi | 2026.2.25 | MPL-2.0 | [`certifi-LICENSE`](certifi-LICENSE) |
| click | 8.3.1 | BSD-3-Clause | [`click-LICENSE.txt`](click-LICENSE.txt) |
| colorama | 0.4.6 | BSD-3-Clause | [`colorama-LICENSE.txt`](colorama-LICENSE.txt) |
| contourpy | 1.3.3 | BSD-3-Clause | [`contourpy-LICENSE`](contourpy-LICENSE) |
| cycler | 0.12.1 | BSD-3-Clause | [`cycler-LICENSE`](cycler-LICENSE) |
| decorator | 5.3.1 | BSD-2-Clause | [`decorator-LICENSE.txt`](decorator-LICENSE.txt) |
| diffrax | 0.7.2 | Apache-2.0 | [`diffrax-LICENSE`](diffrax-LICENSE) |
| equinox | 0.13.5 | Apache-2.0 | [`equinox-LICENSE`](equinox-LICENSE) |
| executing | 2.2.1 | MIT | [`executing-LICENSE.txt`](executing-LICENSE.txt) |
| fastcore | 1.12.27 | Apache-2.0 | [`fastcore-LICENSE`](fastcore-LICENSE) |
| fastlite | 0.2.4 | Apache-2.0 | [`fastlite-LICENSE`](fastlite-LICENSE) |
| fastprogress | 1.1.5 | Apache-2.0 | [`fastprogress-LICENSE`](fastprogress-LICENSE) |
| folx | 0.2.19 | MIT | [`folx-LICENSE`](folx-LICENSE) |
| fonttools | 4.61.1 | MIT | [`fonttools-LICENSE`](fonttools-LICENSE), [`fonttools-LICENSE.external`](fonttools-LICENSE.external) |
| frozenlist | 1.8.0 | Apache-2.0 | [`frozenlist-LICENSE`](frozenlist-LICENSE) |
| grpclib | 0.4.9 | BSD-3-Clause | [`grpclib-LICENSE.txt`](grpclib-LICENSE.txt) |
| h11 | 0.16.0 | MIT | [`h11-LICENSE.txt`](h11-LICENSE.txt) |
| h2 | 4.3.0 | MIT | [`h2-LICENSE`](h2-LICENSE) |
| h5py | 3.16.0 | BSD-3-Clause | [`h5py-LICENSE`](h5py-LICENSE) |
| hpack | 4.1.0 | MIT | [`hpack-LICENSE`](hpack-LICENSE) |
| httpcore | 1.0.9 | BSD-3-Clause | [`httpcore-LICENSE.md`](httpcore-LICENSE.md) |
| httptools | 0.7.1 | MIT | [`httptools-LICENSE`](httptools-LICENSE) |
| httpx | 0.28.1 | BSD-3-Clause | [`httpx-LICENSE.md`](httpx-LICENSE.md) |
| hyperframe | 6.1.0 | MIT | [`hyperframe-LICENSE`](hyperframe-LICENSE) |
| idna | 3.11 | BSD-3-Clause | [`idna-LICENSE.md`](idna-LICENSE.md) |
| iniconfig | 2.3.0 | MIT | [`iniconfig-LICENSE`](iniconfig-LICENSE) |
| ipython | 9.15.0 | BSD-3-Clause | [`ipython-LICENSE`](ipython-LICENSE), [`ipython-COPYING.rst`](ipython-COPYING.rst) |
| ipython-pygments-lexers | 1.1.1 | BSD-3-Clause | [`ipython-pygments-lexers-LICENSE`](ipython-pygments-lexers-LICENSE) |
| itsdangerous | 2.2.0 | BSD-3-Clause | [`itsdangerous-LICENSE.txt`](itsdangerous-LICENSE.txt) |
| jax | 0.9.1 | Apache-2.0 | [`jax-LICENSE`](jax-LICENSE) |
| jaxlib | 0.9.1 | Apache-2.0 | [`jaxlib-LICENSE.txt`](jaxlib-LICENSE.txt) |
| jaxopt | 0.8.3 | Apache-2.0 | [`jaxopt-LICENSE`](jaxopt-LICENSE) |
| jaxtyping | 0.3.9 | MIT | [`jaxtyping-LICENSE`](jaxtyping-LICENSE) |
| jedi | 0.20.0 | MIT | [`jedi-LICENSE.txt`](jedi-LICENSE.txt) |
| kiwisolver | 1.4.9 | BSD-3-Clause | [`kiwisolver-LICENSE`](kiwisolver-LICENSE) |
| lineax | 0.1.0 | Apache-2.0 | [`lineax-LICENSE`](lineax-LICENSE) |
| markdown-it-py | 4.0.0 | MIT | [`markdown-it-py-LICENSE`](markdown-it-py-LICENSE), [`markdown-it-py-LICENSE.markdown-it`](markdown-it-py-LICENSE.markdown-it) |
| matplotlib | 3.10.8 | PSF-2.0 (matplotlib license, PSF-derived) | [`matplotlib-LICENSE`](matplotlib-LICENSE) |
| matplotlib-inline | 0.2.2 | BSD-3-Clause | [`matplotlib-inline-LICENSE`](matplotlib-inline-LICENSE) |
| mdurl | 0.1.2 | MIT | [`mdurl-LICENSE`](mdurl-LICENSE) |
| ml-dtypes | 0.5.4 | Apache-2.0 | [`ml-dtypes-LICENSE`](ml-dtypes-LICENSE), [`ml-dtypes-LICENSE.eigen`](ml-dtypes-LICENSE.eigen) |
| modal | 1.4.2 | Apache-2.0 | [`modal-LICENSE`](modal-LICENSE) |
| multidict | 6.7.1 | Apache-2.0 | [`multidict-LICENSE`](multidict-LICENSE) |
| numpy | 2.4.2 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | [`numpy-LICENSE.txt`](numpy-LICENSE.txt) |
| oauthlib | 3.3.1 | BSD-3-Clause | [`oauthlib-LICENSE`](oauthlib-LICENSE) |
| opt-einsum | 3.4.0 | MIT | [`opt-einsum-LICENSE`](opt-einsum-LICENSE) |
| optax | 0.2.7 | Apache-2.0 | [`optax-LICENSE`](optax-LICENSE) |
| optimistix | 0.1.0 | Apache-2.0 | [`optimistix-LICENSE`](optimistix-LICENSE) |
| packaging | 26.0 | Apache-2.0 OR BSD-2-Clause | [`packaging-LICENSE`](packaging-LICENSE), [`packaging-LICENSE.BSD`](packaging-LICENSE.BSD), [`packaging-LICENSE.APACHE`](packaging-LICENSE.APACHE) |
| parso | 0.8.7 | MIT | [`parso-LICENSE.txt`](parso-LICENSE.txt) |
| pexpect | 4.9.0 | ISC | [`pexpect-LICENSE`](pexpect-LICENSE) |
| pillow | 12.1.1 | MIT-CMU | [`pillow-LICENSE`](pillow-LICENSE) |
| pluggy | 1.6.0 | MIT | [`pluggy-LICENSE`](pluggy-LICENSE) |
| prompt-toolkit | 3.0.52 | BSD-3-Clause | [`prompt-toolkit-LICENSE`](prompt-toolkit-LICENSE) |
| propcache | 0.4.1 | Apache-2.0 | [`propcache-LICENSE`](propcache-LICENSE), [`propcache-NOTICE`](propcache-NOTICE) |
| protobuf | 6.33.6 | BSD-3-Clause | [`protobuf-LICENSE`](protobuf-LICENSE) |
| psutil | 7.2.2 | BSD-3-Clause | [`psutil-LICENSE`](psutil-LICENSE) |
| ptyprocess | 0.7.0 | ISC | [`ptyprocess-LICENSE`](ptyprocess-LICENSE) |
| pure-eval | 0.2.3 | MIT | [`pure-eval-LICENSE.txt`](pure-eval-LICENSE.txt) |
| pygments | 2.19.2 | BSD-2-Clause | [`pygments-LICENSE`](pygments-LICENSE) |
| pyparsing | 3.3.2 | MIT | [`pyparsing-LICENSE`](pyparsing-LICENSE) |
| pyscf | 2.13.0 | Apache-2.0 | [`pyscf-LICENSE`](pyscf-LICENSE), [`pyscf-NOTICE`](pyscf-NOTICE) |
| pytest | 9.0.2 | MIT | [`pytest-LICENSE`](pytest-LICENSE) |
| python-dateutil | 2.9.0.post0 | Apache-2.0 OR BSD-3-Clause | [`python-dateutil-LICENSE`](python-dateutil-LICENSE) |
| python-dotenv | 1.2.2 | BSD-3-Clause | [`python-dotenv-LICENSE`](python-dotenv-LICENSE) |
| python-fasthtml | 0.12.50 | Apache-2.0 | [`python-fasthtml-LICENSE`](python-fasthtml-LICENSE) |
| python-multipart | 0.0.22 | Apache-2.0 | [`python-multipart-LICENSE.txt`](python-multipart-LICENSE.txt) |
| pyyaml | 6.0.3 | MIT | [`pyyaml-LICENSE`](pyyaml-LICENSE) |
| rich | 15.0.0 | MIT | [`rich-LICENSE`](rich-LICENSE) |
| scipy | 1.17.1 | BSD-3-Clause (bundles copyleft components, see note) | [`scipy-LICENSE.txt`](scipy-LICENSE.txt) |
| setuptools | 82.0.1 | MIT | [`setuptools-LICENSE`](setuptools-LICENSE) |
| shellingham | 1.5.4 | ISC | [`shellingham-LICENSE`](shellingham-LICENSE) |
| six | 1.17.0 | MIT | [`six-LICENSE`](six-LICENSE) |
| soupsieve | 2.8.3 | MIT | [`soupsieve-LICENSE.md`](soupsieve-LICENSE.md) |
| stack-data | 0.6.3 | MIT | [`stack-data-LICENSE.txt`](stack-data-LICENSE.txt) |
| starlette | 0.52.1 | BSD-3-Clause | [`starlette-LICENSE.md`](starlette-LICENSE.md) |
| synchronicity | 0.12.2 | Apache-2.0 | [`synchronicity-LICENSE`](synchronicity-LICENSE) |
| toml | 0.10.2 | MIT | [`toml-LICENSE`](toml-LICENSE) |
| tqdm | 4.67.3 | MPL-2.0 AND MIT | [`tqdm-LICENCE`](tqdm-LICENCE) |
| traitlets | 5.15.1 | BSD-3-Clause | [`traitlets-LICENSE`](traitlets-LICENSE) |
| typer | 0.25.0 | MIT | [`typer-LICENSE`](typer-LICENSE) |
| types-certifi | 2021.10.8.3 | Apache-2.0 | [`types-certifi-LICENSE`](types-certifi-LICENSE) |
| types-toml | 0.10.8.20260408 | Apache-2.0 | [`types-toml-LICENSE`](types-toml-LICENSE) |
| typing-extensions | 4.15.0 | PSF-2.0 | [`typing-extensions-LICENSE`](typing-extensions-LICENSE) |
| uvicorn | 0.42.0 | BSD-3-Clause | [`uvicorn-LICENSE.md`](uvicorn-LICENSE.md) |
| uvloop | 0.22.1 | MIT OR Apache-2.0 | [`uvloop-LICENSE-MIT`](uvloop-LICENSE-MIT), [`uvloop-LICENSE-APACHE`](uvloop-LICENSE-APACHE) |
| wadler-lindig | 0.1.7 | Apache-2.0 | [`wadler-lindig-LICENSE`](wadler-lindig-LICENSE) |
| watchfiles | 1.1.1 | MIT | [`watchfiles-LICENSE`](watchfiles-LICENSE) |
| wcwidth | 0.8.2 | MIT | [`wcwidth-LICENSE`](wcwidth-LICENSE) |
| websockets | 16.0 | BSD-3-Clause | [`websockets-LICENSE`](websockets-LICENSE) |
| yarl | 1.23.0 | Apache-2.0 | [`yarl-LICENSE`](yarl-LICENSE), [`yarl-NOTICE`](yarl-NOTICE) |

104 packages, every third-party entry in `uv.lock`.

## Supporting license texts

Terms of components bundled inside a dependency, not dependencies
themselves, so not counted above.

- [`LGPL-2.1.txt`](LGPL-2.1.txt): LGPL-2.1, for libquadmath bundled in scipy
- [`MPL-2.0.txt`](MPL-2.0.txt): MPL-2.0, for certifi, tqdm, and libxc and XCFun bundled in pyscf
