#!/bin/sh
# Compila o motor Rust e a interface Swing de teste da Psyche-chan.
# Caminho completo: Rust com Candle serve a inferencia, Swing mostra.
# PSYCHE_MOTOR=python usa a ponte Python de referencia, sem compilar Rust.
set -e
cd "$(dirname "$0")"
if [ "$PSYCHE_MOTOR" != "python" ]; then
  (cd psyche-rust && cargo build --release)
fi
mkdir -p out
javac -d out src/PsycheSwingTeste.java
exec java -Dpsyche.dir="$PWD" -cp out PsycheSwingTeste
