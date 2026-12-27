# Rodada 6, rebalanceamento para gerenciamento

Teste local em 2026-12-27. Recorte: não explicar, fazer. Corpus específico de sistema, português de adulto médio, saída em opcode executável. O modelo de voz fica na máquina do usuário.

## Desenho

Fine-tune do checkpoint da rodada 5, modelo de 809.628 parâmetros e checkpoint de 3,27 MB. Corpus novo de 120.000 exemplos, 70.822 únicos, seed 67, com os 68 opcodes do glossário. Peso maior no núcleo de gerenciamento, peso menor em edição de vídeo e áudio, e `META.CONFIRM` reduzido de 5.540 para 79 exemplos. Contraste de pares mínimos abrir, focar, minimizar, maximizar e fechar, treino de parada e decodificação guardada com gatilho lexical. Nenhuma frase do conjunto manual entrou no treino.

## Números

| conjunto | n | exact guardado | exact cru | válida | destrutivo fora do gabarito |
| --- | ---: | ---: | ---: | ---: | ---: |
| manual à mão | 68 | 0,941 | 0,897 | 1,000 | 0,000 |
| dev da rodada 6 | 2.000 | 0,854 | 0,846 | 1,000 | 0,001 |
| dev da rodada 5 | 2.000 | 0,859 | 0,843 | 1,000 | 0,001 |
| visto da rodada 1 | 1.000 | 0,708 | não medido | 1,000 | 0,002 |
| held-out da rodada 1 | 1.000 | 0,611 | não medido | 1,000 | 0,000 |

Comparação no manual: rodada 4 com 40 opcodes fez 0,809, rodada 5 com 68 opcodes fez 0,735 e rodada 6 com 68 opcodes fez 0,941 guardado e 0,897 cru. Gerenciamento ficou em 0,967. Latência mediana de 1,7 a 2,5 ms na máquina de teste, não no T490. Treino de 650 s em 3 épocas.

Recall de janela no dev da rodada 5: `WIN.MINIMIZE` de 0,39 para 0,86 guardado, `WIN.FOCUS` de 0,49 para 0,61 guardado e `WIN.CLOSE` de 0,71 para 0,74 guardado.

## Limites

O guardião lexical faz a maior parte do ganho em minimizar e fechar. O modelo cru ainda confunde abrir com minimizar e fechar. Pronome em dois comandos segue fraco e erro de transcrição no nome do aplicativo ainda derruba. O manual tem 68 frases e os templates foram escritos sabendo das categorias dele, sem copiar frase, então o número não prova fala livre de usuário novo. Destrutivo fora do gabarito foi 0 no manual e no held-out, mas 0,001 a 0,002 em outros conjuntos. Confirmação e dry-run do Achilles continuam obrigatórios.

Próximo passo: pronome em dois comandos, nome de aplicativo com erro de transcrição e frases reais ditadas com o modelo de voz do usuário.
