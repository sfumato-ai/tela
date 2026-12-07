# Contributing to Tela

Thank you for your interest in contributing to **Tela**!

## Contributor License Agreement (CLA)

Because Tela is dual-licensed under the **Business Source License 1.1** (`LICENSE`) and paid Commercial Licenses, all external contributors must sign the [Sfumato AI (ScrapeGraphAI Inc.) Contributor License Agreement](CLA.md) before their pull request can be merged.

When you open a pull request, the CLA Assistant bot will comment automatically. To sign, simply reply on the PR with:

```text
I have read the CLA Document and I hereby sign the CLA
```

You only need to sign once; the CLA covers present and future contributions across `sfumato-ai` repositories, and signing on one PR automatically rechecks any other open PRs you have in this repository.

## Before Opening a Pull Request

1. **Run static linters:**
   ```bash
   python3 scripts/perf_lint.py --strict
   python3 scripts/style_scan.py . --strict
   ```
2. **Build and run CPU unit tests:**
   ```bash
   cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=ON
   cmake --build build --parallel
   ctest --test-dir build -L cpu --output-on-failure
   ```
3. **Keep third-party dependencies clean:** Do not statically link GPL/LGPL code or vendor non-commercial code. Any new third-party dependency must be permissively licensed (MIT, BSD, Apache-2.0) and documented in `THIRD_PARTY_NOTICES.txt`.
4. **Follow project guidelines:** Review [AGENTS.md](AGENTS.md) before modifying core kernels or engine pipelines.
