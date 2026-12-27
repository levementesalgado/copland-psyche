# Rodadas 4 e 5 da Psyche-chan

Resumo curto dos testes locais de precisao e desempenho. Dataset bruto e
checkpoint ficam fora do repositorio. Voz fica na maquina do usuario.
Recorte: sistema comandado por voz, nao explicar, fazer. Corpus especifico de
sistema, portugues de adulto medio, saida em opcode executavel.

## Rodada 4

- Corpus de 36000 exemplos, 40 opcodes, modelo de 741780 parametros,
  checkpoint de 2,99 MB, treino de 380 s.
- Manual de 68 frases escritas a mao: exact 0,809, valida 1,000,
  destrutivo fora do gabarito 0,000, latencia mediana perto de 2 ms
  na maquina de teste, nao no T490.

## Rodada 5

- Corpus de 360000 exemplos gerados, 231579 unicos, 68 opcodes do glossario
  Cyberia, seed 53, gerador reproduzivel. Modelo de 809628 parametros,
  checkpoint de 3,27 MB, treino total perto de 2200 s com uma epoca extra
  apos correcao do extrator.
- Manual de 68 frases: exact 0,735, valida 1,000, destrutivo fora do
  gabarito 0,000, latencia mediana de 1,6 ms na maquina de teste.
- Dev de 2000 exemplos da mesma distribuicao: exact 0,845, valida 1,000.

## Leitura

Corpus dez vezes maior e cobertura completa do glossario nao melhoraram o
manual de gerenciamento. Diluir o recorte, treinar menos epocas por exemplo e
deixar META.CONFIRM frequente demais custaram precisao. Validade de schema e
seguranca do guardiao se mantiveram. Proximo passo e rebalancear para
gerenciamento sem perder os 68 opcodes, treinar parada e contrastar abrir,
focar, minimizar e fechar janela, depois medir com frases reais ditadas.
