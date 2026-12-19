# LangChain and LangGraph: the companion code

The code of the book *LangChain and LangGraph: Building Reliable LLM Applications and Agents in Python*
by Chong Lip Phang (first edition, 2026). Every listing of the book that names a file is a file here, and
the outputs the book prints were printed by these files.

## What is where

| Folder or file | What it holds |
|---|---|
| `larch/` | The companion package: the shop "Larch & Lantern" (database, handbook, services), the stand-in models, the local endpoint, the virtual clock, prices and gold sets |
| `ch01/` to `ch67/` | The listings of each chapter. `chNN/sM_name.py` belongs to section N.M; files without the `s` prefix are modules that later chapters import |
| `ts/` | The Node project of the TypeScript chapters (58, 66, 67): `package.json` and the lock file with exact pins |
| `answers/` | Worked answers to all four exercises of every chapter, with the code that ran and its output |
| `add_to_path.py` | Puts this folder on the import path of your environment (run it once) |
| `requirements.txt` | The fourteen pinned packages of section 3.1.3 |
| `requirements-all.txt` | Every package the listings need, pinned: the whole book in one install |
| `requirements-freeze.txt` | The complete environment the listings ran in (Windows), for reference |

## Install

Python 3.11 or later (the book used 3.14.3). From this folder:

```
python -m venv .venv
.venv\Scripts\activate            (Windows; on Linux and macOS: source .venv/bin/activate)
python -m pip install -r requirements-all.txt
python add_to_path.py
python -m ch03.s6_smoke
```

`add_to_path.py` writes a one-line path file into the environment, so that `larch` and the chapter folders
can be imported from anywhere, also by the child processes and local servers that some listings start.
Three lines that begin `1 OK`, `2 OK` and `3 OK` then mean that the libraries, the shop and the local
endpoint work. `requirements.txt` holds only the fourteen packages of section 3.1.3; other chapters need
more (Chapter 2 already inspects two legacy packages), and `requirements-all.txt` pins all of them.

## Run

Run a listing inside its chapter folder, as the book did:

```
cd ch05
python s3_agent.py
```

No listing needs an API key, an account or a graphics card: a scripted model, a simulated assistant with
documented error rates and a local endpoint that speaks a hosted provider's wire format stand in for a
hosted model. The numbers they produce show how to measure; they are no benchmark of any real model. To
use a real model, set the environment variable `LARCH_MODEL` as section 3.4 describes; the numbers are
then your own. The few listings that need an account, a database server, Docker or a browser say so in
the book.

Listings that start a server listen on 127.0.0.1 only and stop the server themselves. Listings leave
tracing off, so nothing is sent to a tracing service.

## Tests

```
cd larch/tests
python -m pytest
```

The projects of Part IX carry their own tests: `python run_tests.py` inside `ch62`, `ch63`, `ch64` and
`ch65`. The TypeScript chapters (58, 66, 67) use the Node project in `ts` (Node 24 or later), set up as
section 66.2 shows:

```
cd ts
npm ci --ignore-scripts
cmd /c mklink /J ..\node_modules node_modules      (Windows; macOS, Linux: ln -s ts/node_modules ../node_modules)
npm run check
npm test
```

## Systems

The listings ran on Windows 11 with Python 3.14.3 while the book was written. This download was then run
again, every listing, in a fresh environment installed from `requirements-all.txt`: on Windows, and on
Linux (Ubuntu 26.04, Python 3.14.4). On Linux five outputs differ slightly from the printed ones; the
book says how in sections 19.4, 36.9, 50.4, 54.6 and 57.5. macOS was not tested.

## Versions

The listings last ran in December 2026 with LangChain 1.7.0, LangGraph 1.3.3 and Deep Agents 0.7.53.
These libraries move fast: with newer versions some outputs will differ and some imports may have moved.
Appendix B of the book maps old names to new ones, and Chapter 61 shows how to upgrade behind tests.

## Terms

The program listings may be used freely in your own projects. They are examples for learning, provided
without warranty of any kind. The programs give language models tools that can read files, query databases
and run code: run them in a development environment, and never give an agent credentials or permissions it
does not need.
