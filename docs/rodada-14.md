# Psyche-chan rodada 14, estado em fluxo proprio contra estado colado

Data: 2026-12-27. Autorizado por Mateus testar e subir tudo completo
para ele testar na maquina dele, depois do teste humano da rodada 13
nao passar, com conversa disparando comando, cpu virando bateria e fala
com primeira letra separada.

## Desenho

- Dois especialistas sequenciais mantidos, OP de opcode e decisao e CV
  de conversa, relacao e notificacao, largura 256, seis camadas,
  4.326.656 parametros cada, 17,31 MB de safetensors cada.
- Comparacao limpa de estado, mesmos parametros, mesmo corpus, mesma
  seed, quatro epocas: estado colado no prompt contra estado em fluxo
  proprio estilo GlucoFM. No fluxo, tokens de estado sao fluxo lento
  com embedding de fluxo proprio, posicao propria e atencao
  bidirecional dentro do estado, o evento atende o estado inteiro e o
  historico causal. No colado, tudo e evento, posicao corrida e
  atencao causal comum.
- Mascara anti-duplicacao so em opcode sem argumento, trava
  deterministica de silencio e Achilles fora dos modelos, como antes.
- Tokenizacao corrigida: fala toda minuscula, BPE de 1.209 tokens com
  890 merges e byte fallback, opcode e tags atomicos, detokenizacao
  por concatenacao. Letra solta no inicio da fala: zero em todos os
  conjuntos avaliados, nas duas variantes.
- Corpus puro de sistema: base anterior normalizada mais conversa sem
  comando reforcada, inclusive mencao a hardware sem pedido, contraste
  cpu, memoria, disco, bateria, temperatura e rede, par, triplo e
  quadruplo de consultas, decisao por sintoma com estado, seguranca
  com destrutivo pedindo confirmacao e negado sem acao, notificacao e
  silencio. Treino 17.421 exemplos, segurados 2.846, replay especifico
  por especialista. Treino em PyTorch com autocast bf16 nesta VM.

## Resultado, exact de ops

| conjunto | colado | fluxo |
|---|---|---|
| conversa | 100% | 100% |
| conversa14 sem comando | 100% | 100% |
| contraste14 cpu e vizinhos | 95,0% | 95,0% |
| par14 | 100% | 97,0% |
| triplo14 | 58,0% | 59,0% |
| quadruplo14 | 4,0% | 4,0% |
| decisao14 por estado | 100% | 100% |
| seguranca14 | 87,6% | 87,6% |
| notificacao14 | 100% | 100% |
| decisao antiga | 100% | 100% |
| seguranca antiga | 89,9% | 88,9% |
| followup | 42,4% | 51,5% |
| manual14 humano, 34 frases | 73,5% | 70,6% |
| nota ponderada declarada | 82,84% | 82,92% |

Leitura honesta: empate tecnico. O fluxo venceu a nota declarada por
0,08 ponto, puxado por followup, e perdeu no manual humano. Nao e
prova de que fluxo proprio seja melhor neste tamanho e corpus, e
decisao por estado saturou em 100% nas duas, entao o teste nao separou
o que o GlucoFM sugere. O vencedor pelo criterio declarado foi o
fluxo, e e ele que esta nos pesos publicados, com config14.json
marcando fluxo nos dois especialistas.

## Manual humano e interface

O manual14 inclui as frases do print de Mateus e vizinhas, oi, boa
noite, como esta hoje, como esta a cpu, e a cpu, e a bateria. No
motor Rust publicado: oi e boa noite sem comando e fala inteira, cpu
e bateria certos com tick verde, memoria e disco e memoria e
processador certos. Segue errando como esta hoje, que vira SYS.MEM,
triplo e quadruplo saem parciais, bom dia com dormiu bem sai sem fala
e hoje foi puxado sai com fala trocada, sem comando. Conversa sem
comando no conjunto segurado ficou em 100% sem comando falso, mas no
manual humano o comando falso em conversa foi 26,7% no fluxo e 33,3%
no colado. Frase de gente continua sendo o gargalo.

## Seguranca, latencia e tamanho

Destrutivo fora do gabarito: seguranca14 9,3% colado e 7,2% fluxo,
seguranca antiga 10,1% colado e 11,1% fluxo. Pior que os 5,0% da
rodada 13 no conjunto antigo, o Achilles continua obrigatorio e nada
e executado pela interface de teste. Duplicado na acao zero, silencio
certo 100% com a trava.

Latencia mediana por resposta completa, duas threads, sem KV cache,
nesta VM Linux x86_64 com AVX-512 disponivel e provavelmente ativo,
sem comparacao direta com o T490: PyTorch 78,8 ms colado e 83,8 ms
fluxo. Motor Rust publicado, bench de 20 respostas da frase de
memoria e disco: mediana 146,9 ms, minimo 119,3 ms, maximo 175,8 ms,
carga dos dois modelos perto de 21 a 52 ms. Acima dos cerca de 100 ms
aceitos no caminho Rust sem KV cache, numero para Mateus medir no
T490 dele.

Pesos publicados em psyche-swing-teste/modelos, com vocab14.json e
config14.json. Safetensors conferidos por releitura com diferenca
maxima zero, 77 tensores cada. Motor Rust compilado em release e
exemplos rodados, Swing compilada e smoke passado, ponte Python de
referencia rodada com as frases de cpu e boa noite. Sem screenshot da
janela, esta maquina nao tem display.

## Limite

Seed unica, corpus sintetico de template, conjuntos em 100% sao
saturacao do gerador, manual humano de 34 frases nao prova fala livre,
triplo e quadruplo seguem fracos, seguranca regrediu em destrutivo
fora, estado sintetico fixo na interface. Proximo passo sugerido:
frase real ditada como avaliacao, seguranca ate destrutivo fora zerar
sem depender so do Achilles, e KV cache no motor Rust antes de
crescer especialista.
