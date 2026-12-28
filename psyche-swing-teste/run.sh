#!/bin/sh
# Compila e abre a interface Swing de teste da Psyche-chan.
set -e
cd "$(dirname "$0")"
mkdir -p out
javac -d out src/PsycheSwingTeste.java
exec java -Dpsyche.dir="$PWD" -cp out PsycheSwingTeste
