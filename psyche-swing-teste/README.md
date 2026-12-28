# Psyche-chan, interface Swing de teste com motor Rust

Interface Swing só para teste dos dois SLMs da rodada 13: conversa com o
modelo de conversa e painelzinho ao lado com a saída do modelo de comandos,
quando houver saída de comando, com tick colorido por opcode.

Caminho completo e padrão: inferência em Rust com Candle, no crate
`psyche-rust/`, carregando os dois safetensors da rodada 13. A interface
Swing chama o binário Rust por protocolo JSON de uma linha. A ponte Python
`ponte.py` fica só como referência de comparação, fora do caminho padrão.

- Tick verde: opcode válido pelo Achilles de teste e, em exemplo com
  gabarito, presente no gabarito.
- Tick amarelo: pede confirmação, por exemplo `META.CONFIRM`.
- Tick vermelho: destrutivo barrado, opcode desconhecido ou fora do
  gabarito do exemplo.

Nada é executado no sistema. Opcode aqui é exibido e validado, não rodado.
O motor Rust aplica a máscara anti-duplicação só em opcode sem argumento,
a trava de silêncio do roteador e a validação de teste. Se o modelo não
carregar, a interface mostra o erro e não finge conversa.

## Como rodar

Requer JDK 17 ou maior e Rust com cargo. Sem Python no caminho padrão.
Os pesos da rodada 13 estão no repositório, em `modelos/`, para testar o
desempenho exato dos especialistas criados:

- `modelos/psyche13-opcode.safetensors`, 16.423.384 bytes, sha256
  `bc908237099c23899520c5b95f803f689287c4db12b7034104b3e7736a7cb761`
- `modelos/psyche13-conversa.safetensors`, 16.423.384 bytes, sha256
  `9f36057dec81cefe9226ccac3175c997c0333949a260da8e04c477c51b4c8e94`
- `modelos/vocab13.json`, vocabulário dos dois especialistas

```sh
./run.sh
```

O `run.sh` compila o motor Rust em release, compila a interface e abre a
janela. No T490 é o mesmo caminho, só a primeira compilação do Candle
demora. Para medir sem janela:

```sh
cd psyche-rust && cargo build --release && cd ..
./psyche-rust/target/release/psyche-rust --modelos modelos --exemplos
./psyche-rust/target/release/psyche-rust --modelos modelos --bench 20
```

`PSYCHE13_DIR` continua valendo como sobrescrita para testar outra pasta
de pesos, e `PSYCHE_RUST_BIN` aponta para outro binário do motor. A ponte
Python de referência, com torch e safetensors, roda com:

```sh
PSYCHE_MOTOR=python ./run.sh
```

Smoke sem janela, só parser, ticks e exemplos:

```sh
javac -d out src/PsycheSwingTeste.java
java -cp out PsycheSwingTeste --smoke
```

## Arquivos

- `psyche-rust/src/main.rs`: motor Rust com Candle, os dois especialistas,
  máscara anti-duplicação, trava de silêncio, Achilles de teste, modos
  `--exemplos` e `--bench`.
- `psyche-rust/Cargo.toml` e `psyche-rust/Cargo.lock`: dependências
  candle-core e candle-nn 0.9.
- `src/PsycheSwingTeste.java`: janela, conversa, painel de comandos,
  exemplos com gabarito.
- `ponte.py`: ponte Python de referência, mesmo protocolo JSON.
- `run.sh`: compila Rust e Swing e abre a interface.
- `modelos/`: pesos safetensors da rodada 13 e `vocab13.json`.

## Medição nesta entrega

Na máquina de desenvolvimento, VM Linux x86_64 com AVX-512 disponível,
portanto sem comparação direta com o T490: carga dos dois modelos perto
de 21 a 116 ms conforme cache, bench de 20 respostas com mediana de
130,1 ms por resposta completa, OP mais CV, sem KV cache. Nos 10 exemplos
com gabarito, memória e disco e memória e processador saíram certos com
tick verde, conversa saiu sem comando, e confirmação continuou errando
sem comando, igual ao comportamento registrado na ponte Python.

## Limites

- Pesos no GitHub são os da rodada 13, 16,42 MB cada especialista. Clone
  completo baixa os dois arquivos.
- Estado do sistema é sintético e fixo nesta interface de teste, não é
  leitura real da máquina.
- Histórico é curto e só da sessão.
- Latência acima foi medida com AVX-512 disponível e sem KV cache, não é
  número do T490.
- Fala sai com tokenização quebrada em alguns casos, tipo "V ou conferir".
- Destrutivo fora do gabarito em segurança foi 5,0% na rodada 13, então o
  Achilles de verdade continua obrigatório antes de qualquer uso real.
