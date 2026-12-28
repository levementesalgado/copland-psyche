# Psyche-chan, interface Swing de teste

Interface Swing só para teste dos dois SLMs da rodada 13: conversa com o
modelo de conversa e painelzinho ao lado com a saída do modelo de comandos,
quando houver saída de comando, com tick colorido por opcode.

- Tick verde: opcode válido pelo Achilles de teste e, em exemplo com
  gabarito, presente no gabarito.
- Tick amarelo: pede confirmação, por exemplo `META.CONFIRM`.
- Tick vermelho: destrutivo barrado, opcode desconhecido ou fora do
  gabarito do exemplo.

Nada é executado no sistema. Opcode aqui é exibido e validado, não rodado.
A inferência é real: a interface chama a ponte local `ponte.py`, que carrega
os safetensors dos especialistas OP e CV da rodada 13, aplica a máscara
anti-duplicação só em opcode sem argumento, a trava de silêncio do roteador
e a validação de teste. Se o modelo não carregar, a interface mostra o erro
e não finge conversa.

## Como rodar

Requer JDK 17 ou maior e Python 3 com `torch` e `safetensors`. Os pesos da
rodada 13 estão no repositório, em `modelos/`, para testar o desempenho
exato dos especialistas criados:

- `modelos/psyche13-opcode.safetensors`, 16.423.384 bytes, sha256
  `bc908237099c23899520c5b95f803f689287c4db12b7034104b3e7736a7cb761`
- `modelos/psyche13-conversa.safetensors`, 16.423.384 bytes, sha256
  `9f36057dec81cefe9226ccac3175c997c0333949a260da8e04c477c51b4c8e94`
- `modelos/vocab13.json`, vocabulário dos dois especialistas

```sh
./run.sh
```

Por padrão a ponte usa `./modelos`. `PSYCHE13_DIR` continua valendo como
sobrescrita para testar outra pasta de pesos:

```sh
export PSYCHE13_DIR=/caminho/para/outra-rodada
./run.sh
```

Smoke sem janela, só parser, ticks e exemplos:

```sh
javac -d out src/PsycheSwingTeste.java
java -cp out PsycheSwingTeste --smoke
```

## Arquivos

- `src/PsycheSwingTeste.java`: janela, conversa, painel de comandos,
  exemplos com gabarito.
- `ponte.py`: ponte JSON por linha entre Swing e os dois modelos.
- `run.sh`: compila e abre a interface.
- `modelos/`: pesos safetensors da rodada 13 e `vocab13.json`.

## Limites

- Pesos no GitHub são os da rodada 13, 16,42 MB cada especialista. Clone
  completo baixa os dois arquivos.
- Estado do sistema é sintético e fixo nesta interface de teste, não é
  leitura real da máquina.
- Histórico é curto e só da sessão.
- Latência da rodada 13 foi medida fora do T490 e sem KV cache.
- Destrutivo fora do gabarito em segurança foi 5,0% na rodada 13, então o
  Achilles de verdade continua obrigatório antes de qualquer uso real.
