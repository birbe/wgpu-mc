@ECHO OFF

:: Execute this script to check your repository using cargo check,
:: fmt and clippy. Also runs tests. This is also done in the Github
:: Actions CI. We recommend that you run this before contributing.
:: Make sure you have rustfmt and clippy (nightly version) installed:
:: rustup +nightly-2026-08-15 component add rustfmt clippy

ECHO Checking with cargo check
cargo +nightly-2026-08-15 check --manifest-path rust/Cargo.toml
ECHO Testing with cargo test
cargo +nightly-2026-08-15 test --manifest-path rust/Cargo.toml
ECHO Checking with cargo fmt
cargo +nightly-2026-08-15 fmt --manifest-path rust/Cargo.toml --all --check
ECHO Checking with cargo clippy
cargo +nightly-2026-08-15 clippy --manifest-path rust/Cargo.toml -- -D warnings
